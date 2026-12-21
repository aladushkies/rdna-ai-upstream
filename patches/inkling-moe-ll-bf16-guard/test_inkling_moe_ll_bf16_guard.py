#!/usr/bin/env python3
"""Desk test for inkling-moe-ll-bf16-guard.patch (NOT VERIFIED on stand).

Caller-audit D-LATENT #69: vllm/models/inkling/amd/moe.py:64-74
`_linear_with_fp32_out` — the ROCm-specific Inkling sink-expert linear, called
from InklingGate.compute_logits (:240-242) on every forward pass. All condition
conjuncts are provably true in normal ROCm serving (tokens <= 64, bf16,
flat.is_cuda True under HIP, contiguous, K % 8 == 0, has(90) True on gfx1201)
except ll_bf16.is_available(), which is import-only (cutlass import, no
toolchain check). With cutlass-dsl installed the ll_bf16 branch is taken and
ll_bf16_gemm -> cute_context() imports cuda.bindings -> loud crash of serving.

The patch adds `and current_platform.is_cuda()` to the condition, so ROCm
always takes the existing torch.mm fallback. No new imports
(current_platform already imported at :42). CUDA behaviour unchanged.

Checks:
- git apply --check against pinned vLLM clone; apply to temp copies
- py_compile the patched file; patch scope = 1 file, no new imports
- AST: guard present, fallback + token cap + ll_bf16 call untouched
- executes the REAL _linear_with_fp32_out against stub torch/platform and
  checks every combination: CUDA takes ll_bf16, ROCm takes torch.mm.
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

    def __init__(self, shape, dtype="bfloat16", contiguous=True):
        self.shape = tuple(shape)
        self.dtype = dtype
        self._contiguous = contiguous
        self.is_cuda = True

    def flatten(self, *a):
        return FakeTensor(self.shape, self.dtype, self._contiguous)

    def is_contiguous(self):
        return self._contiguous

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


class LLBF16Stub:
    def __init__(self, available=True):
        self._available = available
        self.gemm_calls = []

    def is_available(self):
        return self._available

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


def func_src(path, name):
    tree = ast.parse(pathlib.Path(path).read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.unparse(node)
    raise AssertionError(f"{name} not found in {path}")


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
check("patch touches only amd/moe.py",
      patch_text.count("--- a/") == 1
      and "--- a/vllm/models/inkling/amd/moe.py" in patch_text)
check("patch adds no new imports",
      not any(l.startswith("+import ") or l.startswith("+from ")
              for l in patch_text.splitlines()))

tmp = tempfile.mkdtemp()
try:
    dst = pathlib.Path(tmp) / REL
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(CLONE / REL, dst)
    r = subprocess.run(["git", "apply", "-p1", str(PATCH)], cwd=tmp,
                       capture_output=True, text=True)
    check("patch applies to temp copies", r.returncode == 0,
          r.stderr.strip()[:200])
    try:
        py_compile.compile(str(dst), doraise=True)
        ok = True
    except py_compile.PyCompileError as e:
        ok = False
        print("  py_compile failed:", e)
    check("py_compile patched file", ok)

    ORIG = CLONE / REL
    P = dst

    # --- 2. AST: guard present, fallback untouched ---------------------------
    patched_src = P.read_text()
    check("patched condition has current_platform.is_cuda()",
          "and current_platform.is_cuda()" in patched_src)
    check("torch.mm fallback line untouched",
          "out = torch.mm(flat, weight.T, out_dtype=torch.float32)"
          in patched_src)
    check("token cap _INKLING_LL_BF16_MAX_TOKENS = 64 unchanged",
          "_INKLING_LL_BF16_MAX_TOKENS = 64" in patched_src)
    check("ll_bf16 call line untouched",
          "out = ll_bf16.ll_bf16_gemm(flat, weight)" in patched_src)
    check("only the guard conjunct + comment added to the function",
          func_src(P, "_linear_with_fp32_out").count("current_platform")
          == func_src(ORIG, "_linear_with_fp32_out").count("current_platform") + 1)

    # --- 3. behaviour: the REAL _linear_with_fp32_out, patched file ---------
    def run(path, rocm, tokens=32, k=4096, dtype="bfloat16",
            available=True, has90=True, contiguous=True):
        torch_stub = TorchStub()
        ll = LLBF16Stub(available=available)
        fn = load_func(path, "_linear_with_fp32_out", {
            "torch": torch_stub,
            "current_platform": PlatformStub(rocm=rocm, has90=has90),
            "ll_bf16": ll,
            "_INKLING_LL_BF16_MAX_TOKENS": 64,
        })
        x = FakeTensor((tokens, k), dtype, contiguous)
        w = FakeTensor((256, k), dtype, contiguous)
        fn(x, w)
        return torch_stub, ll

    t, ll = run(P, rocm=False)
    check("patched CUDA all-true -> ll_bf16_gemm called, mm not called",
          len(ll.gemm_calls) == 1 and len(t.mm_calls) == 0)
    t, ll = run(P, rocm=True)
    check("patched ROCm all-true -> torch.mm called, ll_bf16 NOT called (guard)",
          len(t.mm_calls) == 1 and len(ll.gemm_calls) == 0)
    t, ll = run(P, rocm=True, available=False)
    check("patched ROCm is_available=False -> torch.mm called",
          len(t.mm_calls) == 1 and len(ll.gemm_calls) == 0)
    t, ll = run(P, rocm=False, tokens=65)
    check("patched CUDA tokens=65 (>64) -> torch.mm called (shape gate unchanged)",
          len(t.mm_calls) == 1 and len(ll.gemm_calls) == 0)
    t, ll = run(P, rocm=False, dtype="float32")
    check("patched CUDA fp32 -> torch.mm called (dtype gate unchanged)",
          len(t.mm_calls) == 1 and len(ll.gemm_calls) == 0)
    t, ll = run(P, rocm=False, k=4095)
    check("patched CUDA K%8!=0 -> torch.mm called (alignment gate unchanged)",
          len(t.mm_calls) == 1 and len(ll.gemm_calls) == 0)
    t, ll = run(P, rocm=False, has90=False)
    check("patched CUDA has(90)=False -> torch.mm called (capability gate unchanged)",
          len(t.mm_calls) == 1 and len(ll.gemm_calls) == 0)

    # --- 4. behaviour: the REAL function, ORIGINAL file ----------------------
    t, ll = run(ORIG, rocm=True)
    check("ORIGINAL ROCm all-true -> ll_bf16_gemm called (defect in original)",
          len(ll.gemm_calls) == 1 and len(t.mm_calls) == 0)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{passed} passed, {failed} failed")
sys.exit(0 if failed == 0 else 1)
