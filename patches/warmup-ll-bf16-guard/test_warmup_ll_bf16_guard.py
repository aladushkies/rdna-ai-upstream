#!/usr/bin/env python3
"""Desk test for warmup-ll-bf16-guard.patch (NOT VERIFIED on stand).

Caller-audit D-LATENT #61: vllm/model_executor/warmup/kernel_warmup.py:356
`if current_platform.has_device_capability(90): _warmup_ll_bf16_router_gemm(...)`
is entered at startup on ROCm (gfx1201 -> capability (12, 0), to_int 120 >= 90).
The only remaining gate is ll_bf16.is_available() = import cutlass + import
cutlass.cute (single-layer, no toolchain check). With cutlass-dsl installed
the warmup reaches ll_bf16_gemm_kernel.warmup() -> cute.compile, which fails
loudly at startup (cuda.bindings import / ptxas missing).

The patch adds `current_platform.is_cuda() and` to the :356 condition, so the
warmup is skipped entirely on ROCm. No new imports (current_platform already
imported at :58). CUDA behaviour unchanged.

Checks:
- git apply --check against pinned vLLM clone; apply to temp copies
- py_compile the patched file; patch scope = 1 file, no new imports
- AST: guard present, helper + shape-scan functions untouched
- executes the REAL patched call-site `if` statement and the REAL
  _warmup_ll_bf16_router_gemm helper against stub platform/torch and
  checks every combination: CUDA+has(90) warms up, ROCm+has(90) skips,
  helper reaches kernel.warmup only when is_available() is True.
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
import types
from types import SimpleNamespace

HERE = pathlib.Path(__file__).resolve().parent
PATCH = HERE / "warmup-ll-bf16-guard.patch"
CLONE = pathlib.Path(os.environ.get("VLLM_CLONE", "/tmp/vllm-check"))
REL = "vllm/model_executor/warmup/kernel_warmup.py"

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


class WorkerStub:
    def __init__(self):
        self.model = object()

    def get_model(self):
        return self.model


class FuncMock:
    def __init__(self, name):
        self.name = name
        self.calls = []

    def __call__(self, *a, **k):
        self.calls.append((a, k))


def func_src(path, name):
    tree = ast.parse(pathlib.Path(path).read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.unparse(node)
    raise AssertionError(f"{name} not found in {path}")


def find_if_node(path, needle):
    tree = ast.parse(pathlib.Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and needle in ast.unparse(node.test):
            return node
    raise AssertionError(f"if with {needle!r} not found in {path}")


def exec_if(path, needle, namespace):
    node = find_if_node(path, needle)
    ns = dict(namespace)
    exec(compile(ast.Module(body=[copy.deepcopy(node)], type_ignores=[]),
                 str(path), "exec"), ns)  # noqa: S102
    return ns


def install_stub_module(dotted, **attrs):
    parts = dotted.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            mod = types.ModuleType(parent)
            mod.__path__ = []
            sys.modules[parent] = mod
    mod = types.ModuleType(dotted)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[dotted] = mod
    return mod


class LoggerStub:
    def debug_once(self, *a, **k):
        pass

    def info_once(self, *a, **k):
        pass


class TorchStub:
    bfloat16 = "bfloat16"

    class Tensor:
        pass

    class nn:
        class Module:
            pass


class FakeTensor(TorchStub.Tensor):
    def __init__(self, shape, dtype):
        self.shape = tuple(shape)
        self.dtype = dtype

    def dim(self):
        return len(self.shape)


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
check("patch touches only kernel_warmup.py",
      patch_text.count("--- a/") == 1
      and "--- a/vllm/model_executor/warmup/kernel_warmup.py" in patch_text)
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

    # --- 2. AST: guard present, helper untouched -----------------------------
    patched_src = P.read_text()
    check("patched :356 condition has is_cuda() and has_device_capability(90)",
          "current_platform.is_cuda() and current_platform.has_device_capability(90)"
          in patched_src)
    check("_warmup_ll_bf16_router_gemm untouched",
          func_src(ORIG, "_warmup_ll_bf16_router_gemm")
          == func_src(P, "_warmup_ll_bf16_router_gemm"))
    check("_ll_bf16_router_shapes_from_model untouched",
          func_src(ORIG, "_ll_bf16_router_shapes_from_model")
          == func_src(P, "_ll_bf16_router_shapes_from_model"))
    check("call site still calls _warmup_ll_bf16_router_gemm",
          "_warmup_ll_bf16_router_gemm(worker.get_model())" in patched_src)

    # --- 3. behaviour: the REAL call-site `if`, patched file -----------------
    def run_if(path, rocm, has90):
        warmup = FuncMock("warmup")
        exec_if(path, "has_device_capability(90)", {
            "current_platform": PlatformStub(rocm=rocm, has90=has90),
            "worker": WorkerStub(),
            "_warmup_ll_bf16_router_gemm": warmup,
        })
        return warmup

    check("patched CUDA+has(90) -> warmup called",
          len(run_if(P, rocm=False, has90=True).calls) == 1)
    check("patched CUDA+no has(90) -> warmup not called",
          len(run_if(P, rocm=False, has90=False).calls) == 0)
    check("patched ROCm+has(90) -> warmup NOT called (guard)",
          len(run_if(P, rocm=True, has90=True).calls) == 0)
    check("patched ROCm+no has(90) -> warmup not called",
          len(run_if(P, rocm=True, has90=False).calls) == 0)

    # --- 4. behaviour: the REAL call-site `if`, ORIGINAL file ----------------
    check("ORIGINAL ROCm+has(90) -> warmup called (defect in original)",
          len(run_if(ORIG, rocm=True, has90=True).calls) == 1)

    # --- 5. behaviour: the REAL helper, patched temp copy --------------------
    class GateLinearStub:
        pass

    class FakeKernel:
        def __init__(self):
            self.warmup_calls = []

        def warmup(self, shapes, m_values):
            self.warmup_calls.append((shapes, m_values))

    def run_helper(is_available, with_shapes):
        kernel = FakeKernel()
        install_stub_module(
            "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16",
            is_available=lambda: is_available,
            ll_bf16_gemm_kernel=kernel)
        install_stub_module(
            "vllm.model_executor.layers.fused_moe.router.gate_linear",
            GateLinear=GateLinearStub)
        tree = ast.parse(P.read_text())
        ns = {
            "torch": TorchStub(),
            "logger": LoggerStub(),
            "_LL_BF16_WARMUP_M_RANGE": range(1, 17),
        }
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in (
                    "_ll_bf16_router_shapes_from_model",
                    "_warmup_ll_bf16_router_gemm"):
                exec(compile(ast.Module(body=[copy.deepcopy(node)],
                                        type_ignores=[]), str(P), "exec"), ns)  # noqa: S102
        model = SimpleNamespace()
        if with_shapes:
            gate = GateLinearStub()
            gate.weight = FakeTensor((256, 4096), "bfloat16")
            model.modules = lambda: [gate]
        else:
            model.modules = lambda: []
        ns["_warmup_ll_bf16_router_gemm"](model)
        return kernel

    k = run_helper(is_available=True, with_shapes=True)
    check("helper is_available=True + GateLinear shapes -> kernel.warmup called",
          len(k.warmup_calls) == 1
          and k.warmup_calls[0][0] == ((4096, 256),))
    check("helper is_available=False -> kernel.warmup NOT called",
          len(run_helper(is_available=False, with_shapes=True).warmup_calls) == 0)
    check("helper no shapes -> kernel.warmup NOT called",
          len(run_helper(is_available=True, with_shapes=False).warmup_calls) == 0)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{passed} passed, {failed} failed")
sys.exit(0 if failed == 0 else 1)
