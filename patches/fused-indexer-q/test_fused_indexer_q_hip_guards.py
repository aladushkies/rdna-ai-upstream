#!/usr/bin/env python3
"""Desk test for fused-indexer-q-hip-guards.patch (NOT VERIFIED on stand).

- git apply --check against pinned vLLM clone; apply to temp copies
- py_compile the 4 patched files; patch scope = 4 files, no new imports,
  PTX helper untouched, query_quant.py untouched
- v2 adds Guard E (rope_quant_insert 288-wide NVFP4 launcher guard,
  Astra P2 id576 / Vitalya id579): 5 new checks in section 7
- v3 moves Guard A before backend selection (Sol P2): ROCm+fp4 raises
  even when cutlass/CuTeDSL is installed; 3 new checks in section 3
  (total 36). Sol P3 wording fixes (SM100/Ampere record, generic
  shuffled-cache readers) are comment/error-text only.
- executes the REAL patched dispatcher/warmup/launcher code against stub
  torch/platform and checks every guard fires on ROCm and no CUDA/FP8
  path changes:
  * fused_indexer_q_rope_quant: ROCm+fp4 raises RuntimeError naming
    e2m1x2; CUDA+fp4 still calls the Triton MXFP4 kernel; FP8 path
    (both platforms) still calls the FP8 kernel
  * MXFP4 get_warmup_keys: ROCm -> [] (dispatch not called);
    CUDA -> keys (dispatch called)
  * v4 compress __call__: ROCm+fp4 raises; CUDA+fp4 -> MXFP4 kernel;
    ROCm+fp4=False -> FP8 kernel
  * v41 indexer_k_store: ROCm+fp4+block_size==1 raises
    NotImplementedError, kernel not launched; CUDA+fp4 -> launched with
    USE_FP4=True; ROCm+fp4=False -> launched with USE_FP4=False
"""
import ast
import copy
import os
import pathlib
import py_compile
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

HERE = pathlib.Path(__file__).resolve().parent
PATCH = HERE / "fused-indexer-q-hip-guards.patch"
CLONE = pathlib.Path(os.environ.get("VLLM_CLONE", "/tmp/vllm-check"))
FILES = [
    "vllm/models/deepseek_v4/common/ops/fused_indexer_q.py",
    "vllm/models/deepseek_v4/common/ops/fused_compress_quant_cache.py",
    "vllm/models/deepseek_v41/common/ops/indexer_k_store.py",
    "vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py",
]

passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    print(("PASS " if ok else "FAIL ") + name + (f" -- {detail}" if detail else ""))
    if ok:
        passed += 1
    else:
        failed += 1


# --- stubs (same shape as the repro) ----------------------------------------
class T:
    def __init__(self, shape, dtype="float32"):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = "cuda"

    def stride(self, i=None):
        return 1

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


class TritonStub:
    @staticmethod
    def next_power_of_2(x):
        return x


def load_func(path, name, namespace, class_name=None):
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
    target.decorator_list = []
    ns = dict(namespace)
    exec(compile(ast.Module(body=[target], type_ignores=[]), str(path), "exec"),
         ns)  # noqa: S102
    return ns[name]


def func_src(path, name, class_name=None):
    tree = ast.parse(pathlib.Path(path).read_text())
    if class_name:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef) and sub.name == name:
                        return ast.unparse(sub)
    else:
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return ast.unparse(node)
    raise AssertionError(f"{name} not found in {path}")


def vllm_config_stub():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            dtype="float32",
            hf_config=SimpleNamespace(
                index_n_heads=2, index_head_dim=128, qk_rope_head_dim=64
            ),
        )
    )


# --- 1. patch applies --------------------------------------------------------
check("patch file exists", PATCH.exists())
check("pinned clone exists", (CLONE / ".git").exists())
head = subprocess.run(["git", "-C", str(CLONE), "rev-parse", "HEAD"],
                      capture_output=True, text=True).stdout.strip()
print("clone HEAD", head)
check("clone HEAD is pinned 6ddf0953", head.startswith("6ddf0953"))
r = subprocess.run(["git", "-C", str(CLONE), "apply", "--check", str(PATCH)],
                   capture_output=True, text=True)
check("git apply --check on pinned clone", r.returncode == 0,
      r.stderr.strip()[:200])

patch_text = PATCH.read_text()
check("patch mentions all four files",
      all(f"a/{f}" in patch_text for f in FILES))
check("patch does NOT touch query_quant.py (already gated)",
      "query_quant" not in patch_text)
check("patch adds no new imports",
      not any(l.startswith("+import ") or l.startswith("+from ")
              for l in patch_text.splitlines()))

tmp = tempfile.mkdtemp()
try:
    for rel in FILES:
        dst = pathlib.Path(tmp) / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(CLONE / rel, dst)
    r = subprocess.run(["git", "apply", "-p1", str(PATCH)], cwd=tmp,
                       capture_output=True, text=True)
    check("patch applies to temp copies", r.returncode == 0,
          r.stderr.strip()[:200])
    ok = True
    for rel in FILES:
        try:
            py_compile.compile(str(pathlib.Path(tmp) / rel), doraise=True)
        except py_compile.PyCompileError as e:
            ok = False
            print("  py_compile failed:", e)
    check("py_compile 4/4 patched files", ok)

    P_IQ = pathlib.Path(tmp) / FILES[0]
    P_V4C = pathlib.Path(tmp) / FILES[1]
    P_V41K = pathlib.Path(tmp) / FILES[2]
    P_V41C = pathlib.Path(tmp) / FILES[3]
    O_IQ = CLONE / FILES[0]
    O_V41C = CLONE / FILES[3]

    # --- 2. PTX helper + FP8 warmup untouched --------------------------------
    check("PTX helper _fp32x2_to_fp4x2 untouched",
          func_src(O_IQ, "_fp32x2_to_fp4x2")
          == func_src(P_IQ, "_fp32x2_to_fp4x2"))
    check("PTX asm line still exactly once (helper only, guards cite the "
          "mnemonic without the asm operands)",
          P_IQ.read_text().count(
              "cvt.rn.satfinite.e2m1x2.f32 tmp, $1, $2;") == 1)
    check("NVFP4 kernel _rope_quant_insert_nvfp4_kernel untouched",
          func_src(O_V41C, "_rope_quant_insert_nvfp4_kernel")
          == func_src(P_V41C, "_rope_quant_insert_nvfp4_kernel"))
    check("patch adds Guard E (288 + is_rocm in rope_quant_insert)",
          "kv_cache.shape[-1] == 288 and current_platform.is_rocm()"
          in patch_text)
    check("FP8 kernel get_warmup_keys untouched",
          func_src(O_IQ, "get_warmup_keys",
                   class_name="FusedIndexerQRopeQuantTritonKernel")
          == func_src(P_IQ, "get_warmup_keys",
                      class_name="FusedIndexerQRopeQuantTritonKernel"))

    torch_stub = TorchStub()

    # --- 3. dispatcher guards -------------------------------------------------
    def run_dispatch(rocm, use_fp4, cutedsl=False):
        mxfp4_mock = KernelMock("MXFP4-TRITON")
        fp8_mock = KernelMock("FP8-TRITON")
        ns = {
            "torch": torch_stub,
            "has_cutedsl": lambda: cutedsl,
            "current_platform": PlatformStub(rocm=rocm, cuda=not rocm),
            "MXFP4_BLOCK_SIZE": 32,
            "_FUSED_INDEXER_Q_ROPE_MXFP4_TRITON_KERNEL": mxfp4_mock,
            "_FUSED_INDEXER_Q_ROPE_QUANT_TRITON_KERNEL": fp8_mock,
        }
        fn = load_func(P_IQ, "fused_indexer_q_rope_quant", ns)
        pos = T((2,), "int64")
        q = T((2, 4, 128), "bfloat16")
        cos_sin = T((100, 64), "float32")
        w = T((2, 4), "bfloat16")
        err = None
        try:
            fn(pos, q, cos_sin, w, 1.0, 0.25, use_fp4=use_fp4)
        except RuntimeError as e:
            err = str(e)
        return err, mxfp4_mock, fp8_mock

    err, m, f = run_dispatch(True, True)
    check("dispatcher ROCm+fp4 raises RuntimeError naming e2m1x2",
          err is not None and "e2m1x2" in err and "ROCm" in err,
          (err or "")[:80])
    check("dispatcher ROCm+fp4 does NOT call Triton kernel", len(m.calls) == 0)
    err, m, f = run_dispatch(False, True)
    check("dispatcher CUDA+fp4 still calls Triton MXFP4 kernel",
          err is None and len(m.calls) == 1)
    err, m, f = run_dispatch(True, False)
    check("dispatcher ROCm+fp4=False still calls FP8 kernel",
          err is None and len(f.calls) == 1)
    err, m, f = run_dispatch(False, False)
    check("dispatcher CUDA+fp4=False still calls FP8 kernel",
          err is None and len(f.calls) == 1)
    # v3 (Sol P2): ROCm+fp4 must raise even with cutlass installed.
    # If the guard did not precede backend selection, the lazy CuTeDSL
    # import below would raise ModuleNotFoundError here instead.
    try:
        err, m, f = run_dispatch(True, True, cutedsl=True)
    except Exception as e:  # noqa: BLE001 - import must never be reached
        err, m, f = None, KernelMock("MXFP4-TRITON"), KernelMock("FP8-TRITON")
        print("  CuTeDSL backend reached on ROCm:", type(e).__name__, e)
    check("dispatcher ROCm+fp4+cutedsl raises RuntimeError naming e2m1x2",
          err is not None and "e2m1x2" in err and "ROCm" in err,
          (err or "")[:80])
    check("dispatcher ROCm+fp4+cutedsl does NOT call Triton kernel",
          len(m.calls) == 0)
    src_disp = func_src(P_IQ, "fused_indexer_q_rope_quant")
    check("dispatcher ROCm rejection precedes has_cutedsl() (Sol P2)",
          src_disp.index("current_platform.is_rocm()")
          < src_disp.index("has_cutedsl()"))

    # --- 4. warmup exclusion --------------------------------------------------
    def run_warmup(rocm):
        called = []
        ns = {
            "torch": torch_stub,
            "current_platform": PlatformStub(rocm=rocm, cuda=not rocm),
            "_indexer_weights_out_dtypes": lambda cfg: ("float32",),
            "Any": object,
            "CompileKey": object,
        }
        fn = load_func(P_IQ, "get_warmup_keys", ns,
                       class_name="FusedIndexerQRopeMxFp4TritonKernel")
        self_stub = SimpleNamespace(
            _trace_dispatch=lambda d: (lambda **kw: (called.append(kw), ["KEY"])[1]),
            dispatch=lambda **kw: None,
        )
        return fn(self_stub, vllm_config_stub()), called

    keys, called = run_warmup(True)
    check("warmup ROCm returns [] (dispatch not called)",
          keys == [] and called == [])
    keys, called = run_warmup(False)
    check("warmup CUDA returns keys (dispatch called)",
          keys == ["KEY"] and len(called) == 1)

    # --- 5. v4 compress __call__ guard -----------------------------------------
    def run_compress(rocm, use_fp4):
        ns = {
            "torch": torch_stub,
            "current_platform": PlatformStub(rocm=rocm, cuda=not rocm),
            "_fused_kv_compress_norm_rope_insert_indexer_mxfp4_attn":
                "MXFP4-KERNEL",
            "_fused_kv_compress_norm_rope_insert_indexer_attn": "FP8-KERNEL",
            "triton": TritonStub(),
            "mqa_logits_use_mx_scales": lambda: False,
            "Any": object,
            "LaunchSpec": object,
        }
        fn = load_func(P_V4C, "__call__", ns,
                       class_name="FusedKVCompressNormRopeInsertIndexerTritonKernel")
        meta = SimpleNamespace(slot_mapping=T((2,), "int32"))
        err = None
        spec = None
        try:
            _, spec = fn(
                None,
                state_cache=T((2, 512), "float32"), num_actual=2,
                token_to_req_indices=T((2,), "int32"),
                positions=T((2,), "int64"),
                slot_mapping=T((2,), "int32"),
                block_table=T((2, 4), "int32"),
                block_size=16, state_width=512,
                cos_sin_cache=T((100, 64), "float32"),
                kv_cache=T((2, 576, 1), "uint8"), k_cache_metadata=meta,
                pdl_kwargs={}, head_dim=128, rope_head_dim=64,
                compress_ratio=4, overlap=False, use_fp4_cache=use_fp4,
                rms_norm_weight=T((128,), "bfloat16"), rms_norm_eps=1e-6,
                quant_block=32, token_stride=64, scale_dim=4,
            )
        except RuntimeError as e:
            err = str(e)
        return err, (spec or {}).get("kernel")

    err, kernel = run_compress(True, True)
    check("v4 compress ROCm+fp4 raises RuntimeError naming e2m1x2",
          err is not None and "e2m1x2" in err, (err or "")[:80])
    err, kernel = run_compress(False, True)
    check("v4 compress CUDA+fp4 -> MXFP4 kernel",
          err is None and kernel == "MXFP4-KERNEL")
    err, kernel = run_compress(True, False)
    check("v4 compress ROCm+fp4=False -> FP8 kernel",
          err is None and kernel == "FP8-KERNEL")

    # --- 6. v41 indexer_k_store guard ------------------------------------------
    def run_store(rocm, use_fp4, block_size):
        mock = KernelMock("K-STORE")
        ns = {
            "torch": torch_stub,
            "current_platform": PlatformStub(rocm=rocm, cuda=not rocm),
            "mqa_logits_use_mx_scales": lambda: False,
            "_BLOCK_TILE_SIZE": 16,
            "_HEAD_TILE_SIZE": 16,
            "MXFP4_BLOCK_SIZE": 32,
            "_indexer_k_norm_rope_quant_store_kernel": mock,
        }
        fn = load_func(P_V41K, "indexer_k_norm_rope_store", ns)
        err = None
        try:
            fn(
                T((2, 128), "bfloat16"), T((2,), "int64"),
                T((100, 64), "float32"), T((128,), "bfloat16"), 1e-6,
                T((2, block_size, 288), "uint8"), T((2,), "int64"),
                1, use_fp4,
            )
        except (RuntimeError, NotImplementedError) as e:
            err = (type(e).__name__, str(e))
        use_fp4_seen = None
        if mock.calls:
            use_fp4_seen = mock.calls[0][1].get("USE_FP4")
        return err, mock, use_fp4_seen

    err, mock, seen = run_store(True, True, 1)
    check("v41 k-store ROCm+fp4+block_size==1 raises NotImplementedError",
          err is not None and err[0] == "NotImplementedError"
          and "e2m1x2" in err[1], (err or ("", ""))[1][:80])
    check("v41 k-store ROCm+fp4+block_size==1 kernel NOT launched",
          len(mock.calls) == 0)
    err, mock, seen = run_store(False, True, 16)
    check("v41 k-store CUDA+fp4 launched with USE_FP4=True",
          err is None and len(mock.calls) == 1 and seen is True)
    err, mock, seen = run_store(True, False, 16)
    check("v41 k-store ROCm+fp4=False launched with USE_FP4=False",
          err is None and len(mock.calls) == 1 and seen is False)

    # --- 7. v41 rope_quant_insert 288-wide NVFP4 guard (Guard E) ----------
    def run_rope(rocm, width):
        k584 = KernelMock("K-584")
        k528 = KernelMock("K-528")
        k288 = KernelMock("K-288")
        kplain = KernelMock("K-PLAIN")
        ns = {
            "torch": torch_stub,
            "current_platform": PlatformStub(rocm=rocm, cuda=not rocm),
            "_rope_quant_insert_kernel": k584,
            "_rope_quant_insert_mxfp8_kernel": k528,
            "_rope_quant_insert_nvfp4_kernel": k288,
            "_rope_plain_insert_kernel": kplain,
            "_ON_GFX950": False,
        }
        fn = load_func(P_V41C, "rope_quant_insert", ns)
        err = None
        try:
            fn(
                T((2, 512), "bfloat16"), T((2,), "int64"),
                T((100, 64), "float32"), T((2, 4, width), "uint8"),
                T((2,), "int64"), 1,
            )
        except RuntimeError as e:
            err = str(e)
        return err, k584, k528, k288, kplain

    err, a, b, c, d = run_rope(True, 288)
    check("rope_quant_insert ROCm+288 raises RuntimeError naming e2m1x2",
          err is not None and "e2m1x2" in err and "ROCm" in err,
          (err or "")[:80])
    check("rope_quant_insert ROCm+288 launches NO kernel",
          len(a.calls) == len(b.calls) == len(c.calls) == len(d.calls) == 0)
    err, a, b, c, d = run_rope(False, 288)
    check("rope_quant_insert CUDA+288 launches NVFP4 kernel",
          err is None and len(c.calls) == 1
          and len(a.calls) == len(b.calls) == len(d.calls) == 0)
    err, a, b, c, d = run_rope(True, 584)
    check("rope_quant_insert ROCm+584 launches 584 kernel (unchanged)",
          err is None and len(a.calls) == 1)
    err, a, b, c, d = run_rope(True, 528)
    check("rope_quant_insert ROCm+528 launches MXFP8 kernel (unchanged)",
          err is None and len(b.calls) == 1)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
