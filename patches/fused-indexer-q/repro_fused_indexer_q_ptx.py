#!/usr/bin/env python3
"""Repro (desk): PTX e2m1x2 in generic MXFP4 indexer paths, no ROCm guard.

Reads the UNPATCHED pinned vLLM clone (VLLM_CLONE, default
/tmp/vllm-check) and shows, by executing the real dispatcher/warmup/
launcher code against stub torch/platform:

1. `fused_indexer_q_rope_quant(use_fp4=True)` on a ROCm stub takes the
   `else` branch and calls the Triton MXFP4 kernel -- whose
   `_fp32x2_to_fp4x2` helper is PTX `cvt.rn.satfinite.e2m1x2.f32`.
2. `FusedIndexerQRopeMxFp4TritonKernel.get_warmup_keys` returns keys on
   ROCm -- warmup would trace the PTX kernel (no ROCm exclusion,
   unlike the sibling FusedKVCompress... class).
3. `FusedKVCompressNormRopeInsertIndexerTritonKernel.__call__` on a
   ROCm stub with use_fp4_cache=True returns a LaunchSpec for the
   MXFP4 kernel -- warmup-only guard, no runtime guard.
4. `indexer_k_norm_rope_store` on a ROCm stub with use_fp4_cache=True
   and block_size == 1 launches the kernel -- the SHUFFLE guard only
   fires when block_size > 1.
5. Draft-5 correction (static): v41 query_quant.py:66 is PTX mul/fma,
   NOT e2m1x2, and `can_fuse_query_quant` already returns False
   off-CUDA, so that site is dispatch-gated.
6. `rope_quant_insert` on a ROCm stub with a 288-wide uint8 cache
   selects the NVFP4 kernel -- whose `_fp32x2_to_fp4x2` call is PTX
   e2m1x2 -- with no guard (Astra P2, id576). The v1 README's
   'only caller passes 584' argument cited the wrong function
   (fused_save_compress_norm asserts 584; the 288 path runs through
   insert_cache -> rope_quant_insert); the latent verdict itself
   still holds via the kv_mxfp8/SM100 gate in attention.py.
7. (v3, Sol P2) `fused_indexer_q_rope_quant(use_fp4=True)` on a ROCm
   stub with cutlass installed (has_cutedsl True) takes the NVIDIA
   CuTeDSL backend -- has_cutedsl() only checks the package is
   installed, not CUDA. Pre-existing backend selection, not a
   Triton fallthrough.

Exit 0 = defect reproduced at desk level. NOT a stand run.
"""
import ast
import copy
import os
import pathlib
import sys
import types
from types import SimpleNamespace

CLONE = pathlib.Path(os.environ.get("VLLM_CLONE", "/tmp/vllm-check"))
F_IQ = (CLONE / "vllm/models/deepseek_v4/common/ops/fused_indexer_q.py")
F_V4C = (CLONE / "vllm/models/deepseek_v4/common/ops/"
         "fused_compress_quant_cache.py")
F_V41K = (CLONE / "vllm/models/deepseek_v41/common/ops/indexer_k_store.py")
F_V41C = (CLONE / "vllm/models/deepseek_v41/common/ops/"
          "fused_compress_quant_cache.py")
F_QQ = (CLONE / "vllm/models/deepseek_v41/common/ops/query_quant.py")


class T:
    """Fake tensor: shape/dtype/device + the methods the dispatchers use."""
    def __init__(self, shape, dtype="float32"):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = "cuda"

    def stride(self, i=None):
        return 1 if i is None else 1

    def numel(self):
        n = 1
        for s in self.shape:
            n *= s
        return n

    def view(self, *a, **k):
        return self

    def squeeze(self, *a, **k):
        return self

    def to(self, *a, **k):
        return self

    def is_contiguous(self):
        return True


class TorchStub:
    float32 = "float32"
    float16 = "float16"
    bfloat16 = "bfloat16"
    float8_e4m3fn = "float8_e4m3fn"
    float8_e4m3fnuz = "float8_e4m3fnuz"
    uint8 = "uint8"
    int32 = "int32"
    int64 = "int64"
    Tensor = T
    dtype = "dtype"

    def empty(self, shape, dtype="float32", device="cuda"):
        return T(shape, dtype)

    def empty_like(self, t, dtype=None):
        return T(t.shape, dtype or t.dtype)


class PlatformStub:
    def __init__(self, rocm=False, cuda=True):
        self._rocm = rocm
        self._cuda = cuda

    def is_rocm(self):
        return self._rocm

    def is_cuda(self):
        return self._cuda

    def is_xpu(self):
        return False

    def is_cpu(self):
        return False

    def fp8_dtype(self):
        return "float8_e4m3fn"


class KernelMock:
    def __init__(self, name):
        self.name = name
        self.calls = []

    def __call__(self, *a, **k):
        self.calls.append((a, k))

    def __getitem__(self, key):
        return self


def load_func(path, name, namespace, class_name=None):
    """Exec one real function (or method) from a file with stub globals."""
    tree = ast.parse(pathlib.Path(path).read_text())
    target = None
    if class_name:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef) and sub.name == name:
                        target = sub
    else:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                target = node
    assert target is not None, f"{name} not found in {path}"
    target = copy.deepcopy(target)
    target.decorator_list = []  # drop @kernel_launcher / @staticmethod etc.
    mod = ast.Module(body=[target], type_ignores=[])
    ns = dict(namespace)
    exec(compile(mod, str(path), "exec"), ns)  # noqa: S102
    return ns[name]


def vllm_config_stub():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            dtype="float32",
            hf_config=SimpleNamespace(
                index_n_heads=2, index_head_dim=128, qk_rope_head_dim=64
            ),
        )
    )


checks = []


def check(name, ok, detail=""):
    checks.append(ok)
    print(("PASS " if ok else "FAIL ") + name + (f" -- {detail}" if detail else ""))


# --- 0. static: the PTX helper exists, generic file -------------------------
src_iq = F_IQ.read_text()
check("PTX e2m1x2 in _fp32x2_to_fp4x2 (fused_indexer_q.py:45)",
      "cvt.rn.satfinite.e2m1x2.f32" in src_iq)
check("no is_rocm guard in dispatcher use_fp4 branch",
      "elif current_platform.is_rocm():" not in src_iq)

# --- 1. dispatcher routes ROCm+fp4 to the Triton PTX kernel -----------------
torch_stub = TorchStub()
mxfp4_mock = KernelMock("MXFP4-TRITON")
fp8_mock = KernelMock("FP8-TRITON")
ns = {
    "torch": torch_stub,
    "has_cutedsl": lambda: False,
    "current_platform": PlatformStub(rocm=True, cuda=False),
    "MXFP4_BLOCK_SIZE": 32,
    "_FUSED_INDEXER_Q_ROPE_MXFP4_TRITON_KERNEL": mxfp4_mock,
    "_FUSED_INDEXER_Q_ROPE_QUANT_TRITON_KERNEL": fp8_mock,
}
dispatch = load_func(F_IQ, "fused_indexer_q_rope_quant", ns)
pos = T((2,), "int64")
q = T((2, 4, 128), "bfloat16")
cos_sin = T((100, 64), "float32")
w = T((2, 4), "bfloat16")
try:
    dispatch(pos, q, cos_sin, w, 1.0, 0.25, use_fp4=True)
    routed = len(mxfp4_mock.calls) == 1
except RuntimeError as e:
    routed = False
    print("  dispatcher raised (guarded?):", e)
check("dispatcher ROCm+fp4 -> Triton MXFP4 kernel (PTX)",
      routed, f"mxfp4 calls={len(mxfp4_mock.calls)}")

# --- 1b. CuTeDSL precedence (Sol P2): ROCm+fp4+cutedsl -> NVIDIA backend -----
cutedsl_mock = KernelMock("CUTEDSL")
_leaf = types.ModuleType(
    "vllm.models.deepseek_v4.nvidia.ops.fused_indexer_q_cutedsl")
_leaf._INDEXER_Q_MXFP4_KERNEL = cutedsl_mock
for _name in ["vllm", "vllm.models", "vllm.models.deepseek_v4",
              "vllm.models.deepseek_v4.nvidia",
              "vllm.models.deepseek_v4.nvidia.ops"]:
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["vllm.models.deepseek_v4.nvidia.ops.fused_indexer_q_cutedsl"] = _leaf
_mxfp4_b = KernelMock("MXFP4-TRITON")
_ns_b = {
    "torch": torch_stub,
    "has_cutedsl": lambda: True,
    "current_platform": PlatformStub(rocm=True, cuda=False),
    "MXFP4_BLOCK_SIZE": 32,
    "_FUSED_INDEXER_Q_ROPE_MXFP4_TRITON_KERNEL": _mxfp4_b,
    "_FUSED_INDEXER_Q_ROPE_QUANT_TRITON_KERNEL": fp8_mock,
}
_dispatch_b = load_func(F_IQ, "fused_indexer_q_rope_quant", _ns_b)
try:
    _dispatch_b(pos, q, cos_sin, w, 1.0, 0.25, use_fp4=True)
    _cutedsl_routed = len(cutedsl_mock.calls) == 1
except RuntimeError as e:
    _cutedsl_routed = False
    print("  dispatcher raised (guarded?):", e)
check("dispatcher ROCm+fp4+cutedsl -> NVIDIA CuTeDSL backend (Sol P2)",
      _cutedsl_routed, f"cutedsl calls={len(cutedsl_mock.calls)}, "
      f"triton calls={len(_mxfp4_b.calls)}")

# --- 2. warmup returns keys on ROCm (would trace the PTX kernel) ------------
ns2 = {
    "torch": torch_stub,
    "current_platform": PlatformStub(rocm=True, cuda=False),
    "_indexer_weights_out_dtypes": lambda cfg: ("float32",),
    "Any": object,
    "CompileKey": object,
}
warmup = load_func(F_IQ, "get_warmup_keys", ns2,
                   class_name="FusedIndexerQRopeMxFp4TritonKernel")
self_stub = SimpleNamespace(
    _trace_dispatch=lambda fn: (lambda **kw: ["KEY"]),
    dispatch=lambda **kw: None,
)
keys = warmup(self_stub, vllm_config_stub())
check("warmup ROCm returns keys (PTX kernel would be traced)",
      keys == ["KEY"], f"keys={keys}")

# --- 3. v4 compress __call__: no runtime ROCm+fp4 guard ---------------------
class TritonStub:
    @staticmethod
    def next_power_of_2(x):
        return x

ns3 = {
    "torch": torch_stub,
    "current_platform": PlatformStub(rocm=True, cuda=False),
    "_fused_kv_compress_norm_rope_insert_indexer_mxfp4_attn": "MXFP4-KERNEL",
    "_fused_kv_compress_norm_rope_insert_indexer_attn": "FP8-KERNEL",
    "triton": TritonStub(),
    "mqa_logits_use_mx_scales": lambda: False,
    "Any": object,
    "LaunchSpec": object,
}
call = load_func(F_V4C, "__call__", ns3,
                 class_name="FusedKVCompressNormRopeInsertIndexerTritonKernel")
meta = SimpleNamespace(slot_mapping=T((2,), "int32"))
try:
    grid, spec = call(
        None,
        state_cache=T((2, 512), "float32"), num_actual=2,
        token_to_req_indices=T((2,), "int32"), positions=T((2,), "int64"),
        slot_mapping=T((2,), "int32"), block_table=T((2, 4), "int32"),
        block_size=16, state_width=512, cos_sin_cache=T((100, 64), "float32"),
        kv_cache=T((2, 576, 1), "uint8"), k_cache_metadata=meta,
        pdl_kwargs={}, head_dim=128, rope_head_dim=64, compress_ratio=4,
        overlap=False, use_fp4_cache=True,
        rms_norm_weight=T((128,), "bfloat16"), rms_norm_eps=1e-6,
        quant_block=32, token_stride=64, scale_dim=4,
    )
    picked = spec.get("kernel") == "MXFP4-KERNEL"
except RuntimeError as e:
    picked = False
    print("  __call__ raised (guarded?):", e)
check("v4 compress __call__ ROCm+fp4 -> MXFP4 kernel (PTX)",
      picked, f"kernel={spec.get('kernel') if picked else 'n/a'}")

# --- 4. v41 indexer_k_store: block_size == 1 hole ----------------------------
store_mock = KernelMock("K-STORE")
ns4 = {
    "torch": torch_stub,
    "current_platform": PlatformStub(rocm=True, cuda=False),
    "mqa_logits_use_mx_scales": lambda: False,
    "_BLOCK_TILE_SIZE": 16,
    "_HEAD_TILE_SIZE": 16,
    "MXFP4_BLOCK_SIZE": 32,
    "_indexer_k_norm_rope_quant_store_kernel": store_mock,
}
store = load_func(F_V41K, "indexer_k_norm_rope_store", ns4)
try:
    store(
        T((2, 128), "bfloat16"), T((2,), "int64"), T((100, 64), "float32"),
        T((128,), "bfloat16"), 1e-6, T((2, 1, 288), "uint8"),
        T((2,), "int64"), 1, True,
    )
    launched = len(store_mock.calls) == 1
except (RuntimeError, NotImplementedError) as e:
    launched = False
    print("  store raised (guarded?):", type(e).__name__, e)
check("v41 k-store ROCm+fp4+block_size==1 -> kernel launched (PTX)",
      launched, f"calls={len(store_mock.calls)}")

# --- 6. v41 rope_quant_insert: 288-wide NVFP4 kernel unguarded --------------
src_v41c = F_V41C.read_text()
check("no is_rocm guard in rope_quant_insert uint8 branch",
      "shape[-1] == 288 and current_platform.is_rocm()" not in src_v41c)
check("288 kernel calls _fp32x2_to_fp4x2 (PTX e2m1x2)",
      "_fp32x2_to_fp4x2(lo, hi)" in src_v41c)
k584 = KernelMock("K-584")
k528 = KernelMock("K-528")
k288 = KernelMock("K-288")
kplain = KernelMock("K-PLAIN")
ns6 = {
    "torch": torch_stub,
    "current_platform": PlatformStub(rocm=True, cuda=False),
    "_rope_quant_insert_kernel": k584,
    "_rope_quant_insert_mxfp8_kernel": k528,
    "_rope_quant_insert_nvfp4_kernel": k288,
    "_rope_plain_insert_kernel": kplain,
    "_ON_GFX950": False,
}
rope = load_func(F_V41C, "rope_quant_insert", ns6)
try:
    rope(
        T((2, 512), "bfloat16"), T((2,), "int64"),
        T((100, 64), "float32"), T((2, 4, 288), "uint8"),
        T((2,), "int64"), 1,
    )
    launched288 = len(k288.calls) == 1
except RuntimeError as e:
    launched288 = False
    print("  rope_quant_insert raised (guarded?):", e)
check("rope_quant_insert ROCm+288 -> NVFP4 kernel (PTX)",
      launched288, f"nvfp4 calls={len(k288.calls)}")

# --- 5. draft-5 correction (static): query_quant:66 --------------------------
src_qq = F_QQ.read_text()
check("query_quant.py has NO e2m1x2 (draft-5 citation was wrong)",
      "e2m1x2" not in src_qq)
check("can_fuse_query_quant already False off-CUDA (site gated)",
      "if not current_platform.is_cuda():\n        return False" in src_qq)

failed = checks.count(False)
print()
if failed == 0:
    print("DEFECT REPRODUCED (desk): generic MXFP4 indexer paths route "
          "ROCm to PTX e2m1x2 with no guard, including the 288-wide NVFP4 "
          "launcher and the CuTeDSL precedence gap; whether they are "
          "selected on RDNA is a "
          "config/backend question (see README).")
sys.exit(1 if failed else 0)
