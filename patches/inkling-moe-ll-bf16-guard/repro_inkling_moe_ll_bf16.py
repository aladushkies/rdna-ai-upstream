#!/usr/bin/env python3
"""Repro for D-LATENT #69 (NOT VERIFIED on stand, desk only).

vllm/models/inkling/amd/moe.py:64-74 (pinned vLLM 6ddf0953):
`_linear_with_fp32_out` — InklingGate.compute_logits (:240-242) calls it on
every forward pass. All conjuncts are true in normal ROCm serving of Inkling
(tokens <= 64, bf16, flat.is_cuda True under HIP, contiguous, K % 8 == 0,
has(90) True on gfx1201) except ll_bf16.is_available(), which is import-only
(cutlass import, no toolchain check, _ll_router_common.py:17-32). With
cutlass-dsl installed the ll_bf16 branch is taken and ll_bf16_gemm ->
cute_context() does `from cuda.bindings.driver import CUstream`
(_ll_router_common.py:40) -> ImportError, crashing serving; or cute.compile
fails for want of ptxas. The correct torch.mm fallback (:77) never runs.

This script executes the REAL unpatched function against stubs with a
ll_bf16_gemm that raises ImportError('cuda.bindings') exactly as
cute_context() would, shows the crash, then shows the patched function
taking the torch.mm fallback instead.
"""
import ast
import copy
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
PATCH = HERE / "inkling-moe-ll-bf16-guard.patch"
CLONE = pathlib.Path(os.environ.get("VLLM_CLONE", "/tmp/vllm-check"))
REL = "vllm/models/inkling/amd/moe.py"

passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    print(("PASS " if ok else "FAIL ") + name + (f" -- {detail}" if detail else ""))
    if ok:
        passed += 1
    else:
        failed += 1


class PlatformStub:
    def __init__(self, rocm=False, has90=True):
        self._rocm = rocm
        self._has90 = has90

    def is_rocm(self):
        return self._rocm

    def is_cuda(self):
        return not self._rocm

    def has_device_capability(self, cap):
        return self._has90


class FakeTensor:
    """HIP/CUDA tensor stub: is_cuda is True on ROCm too (torch under HIP)."""

    def __init__(self, shape, dtype="bfloat16"):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.is_cuda = True

    def flatten(self, *a):
        return FakeTensor(self.shape, self.dtype)

    def is_contiguous(self):
        return True

    @property
    def T(self):
        return self

    def view(self, *a):
        return self


class TorchStub:
    bfloat16 = "bfloat16"
    float32 = "float32"
    Tensor = FakeTensor

    def __init__(self):
        self.mm_calls = []

    def mm(self, a, b, out_dtype=None):
        self.mm_calls.append((a, b, out_dtype))
        return FakeTensor((a.shape[0], b.shape[0]), "float32")


class CrashingLLBF16:
    """ll_bf16 stub with cutlass-dsl 'installed': is_available True, but the
    kernel itself dies exactly where the real one dies — cute_context()'s
    `from cuda.bindings.driver import CUstream`."""

    def __init__(self):
        self.gemm_calls = []

    def is_available(self):
        return True

    def ll_bf16_gemm(self, a, b):
        self.gemm_calls.append((a, b))
        raise ImportError("No module named 'cuda.bindings'")


class WorkingLLBF16:
    """ll_bf16 stub for the CUDA control: the kernel runs fine on CUDA."""

    def __init__(self):
        self.gemm_calls = []

    def is_available(self):
        return True

    def ll_bf16_gemm(self, a, b):
        self.gemm_calls.append((a, b))
        return FakeTensor((a.shape[0], b.shape[0]), "float32")


def load_func(path, name, namespace):
    tree = ast.parse(pathlib.Path(path).read_text())
    target = None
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


check("pinned clone exists", (CLONE / ".git").exists())
head = subprocess.run(["git", "-C", str(CLONE), "rev-parse", "HEAD"],
                      capture_output=True, text=True).stdout.strip()
print("clone HEAD", head)
check("clone HEAD is pinned 6ddf0953", head.startswith("6ddf0953"))
check("patch file exists", PATCH.exists())

ORIG = CLONE / REL

# --- static evidence: the condition has no platform check --------------------
tree = ast.parse(ORIG.read_text())
cond = None
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name == "_linear_with_fp32_out":
        cond = ast.unparse(node.body[2].test)
print("original condition:", cond.replace("\n", " "))
check("original condition has NO platform check",
      "current_platform.is_cuda" not in cond
      and "current_platform.is_rocm" not in cond)


def run(path, rocm, ll=None):
    torch_stub = TorchStub()
    if ll is None:
        ll = CrashingLLBF16()
    fn = load_func(path, "_linear_with_fp32_out", {
        "torch": torch_stub,
        "current_platform": PlatformStub(rocm=rocm, has90=True),
        "ll_bf16": ll,
        "_INKLING_LL_BF16_MAX_TOKENS": 64,
    })
    x = FakeTensor((32, 4096), "bfloat16")
    w = FakeTensor((256, 4096), "bfloat16")
    try:
        fn(x, w)
        err = None
    except ImportError as e:
        err = e
    return torch_stub, ll, err


# --- the unpatched function crashes serving on ROCm ---------------------------
t, ll, err = run(ORIG, rocm=True)
check("ORIGINAL ROCm + cutlass installed -> ImportError('cuda.bindings') "
      "propagates (serving crash)",
      err is not None and "cuda.bindings" in str(err)
      and len(ll.gemm_calls) == 1 and len(t.mm_calls) == 0)

# --- the patched function falls back to torch.mm ------------------------------
tmp = tempfile.mkdtemp()
try:
    dst = pathlib.Path(tmp) / REL
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ORIG, dst)
    r = subprocess.run(["git", "apply", "-p1", str(PATCH)], cwd=tmp,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    t, ll, err = run(dst, rocm=True)
    check("PATCHED ROCm + cutlass installed -> torch.mm fallback, no crash",
          err is None and len(t.mm_calls) == 1 and len(ll.gemm_calls) == 0)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

# --- CUDA path still uses ll_bf16 ---------------------------------------------
t, ll, err = run(ORIG, rocm=False, ll=WorkingLLBF16())
check("ORIGINAL CUDA + cutlass installed -> ll_bf16_gemm called (CUDA works)",
      err is None and len(ll.gemm_calls) == 1 and len(t.mm_calls) == 0)

print(f"\n{passed} passed, {failed} failed")
if failed == 0:
    print("\nDEFECT REPRODUCED (desk): the unguarded _linear_with_fp32_out "
          "routes ROCm (Inkling on gfx1201, all conjuncts true) into the "
          "CUDA-only ll_bf16 kernel whenever cutlass-dsl is installed, "
          "crashing serving at cute_context()'s cuda.bindings import. The "
          "patch closes it with a one-line is_cuda() conjunct; the torch.mm "
          "fallback is already correct and CUDA behaviour is unchanged.")
sys.exit(0 if failed == 0 else 1)
