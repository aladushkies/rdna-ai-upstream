#!/usr/bin/env python3
"""Repro for D-LATENT #61 (NOT VERIFIED on stand, desk only).

vllm/model_executor/warmup/kernel_warmup.py:356 (pinned vLLM 6ddf0953):
    if current_platform.has_device_capability(90):
        _warmup_ll_bf16_router_gemm(worker.get_model())

has(90) is True on gfx1201: rocm.py _capability_from_gcn_arch maps gfx1201
to (12, 0), to_int() = 120 >= 90 (interface.py:560-579). kernel_warmup() runs
on every engine start (gpu_worker.py:1224). The only remaining gate inside
the warmup is ll_bf16.is_available() = import cutlass + import cutlass.cute
(_ll_router_common.py:17-32, single-layer, no toolchain check). With
cutlass-dsl installed (requirements/cuda.txt:26; NOT in rocm.txt, but a user
can pip-install it), _warmup_ll_bf16_router_gemm calls
ll_bf16_gemm_kernel.warmup() (:174-177), which reaches cute_context() ->
`from cuda.bindings.driver import CUstream` (_ll_router_common.py:40) and
cute.compile (ptxas) -> loud failure at startup.

This script executes the REAL unpatched call-site `if` and the REAL
_warmup_ll_bf16_router_gemm helper against stubs, shows the warmup IS
reached on ROCm, then shows the patched call site skips it.
"""
import ast
import copy
import os
import pathlib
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
    def get_model(self):
        return object()


class FuncMock:
    def __init__(self):
        self.calls = []

    def __call__(self, *a, **k):
        self.calls.append((a, k))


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


check("pinned clone exists", (CLONE / ".git").exists())
head = subprocess.run(["git", "-C", str(CLONE), "rev-parse", "HEAD"],
                      capture_output=True, text=True).stdout.strip()
print("clone HEAD", head)
check("clone HEAD is pinned 6ddf0953", head.startswith("6ddf0953"))
check("patch file exists", PATCH.exists())

ORIG = CLONE / REL

# --- static evidence: the :356 condition has no platform check ---------------
node = find_if_node(ORIG, "has_device_capability(90)")
test_src = ast.unparse(node.test)
print("original :356 condition:", test_src)
check("original :356 condition has NO platform check",
      "is_cuda" not in test_src and "is_rocm" not in test_src)

# --- the unpatched call site IS entered on ROCm ------------------------------
warmup = FuncMock()
exec_if(ORIG, "has_device_capability(90)", {
    "current_platform": PlatformStub(rocm=True, has90=True),
    "worker": WorkerStub(),
    "_warmup_ll_bf16_router_gemm": warmup,
})
check("ORIGINAL call site ROCm+has(90) -> warmup entered (defect)",
      len(warmup.calls) == 1)


# --- the helper reaches kernel.warmup when cutlass is installed --------------
class GateLinearStub:
    pass


class FakeKernel:
    def __init__(self):
        self.warmup_calls = []

    def warmup(self, shapes, m_values):
        self.warmup_calls.append((shapes, m_values))


def run_helper(path, is_available):
    kernel = FakeKernel()
    install_stub_module(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16",
        is_available=lambda: is_available,
        ll_bf16_gemm_kernel=kernel)
    install_stub_module(
        "vllm.model_executor.layers.fused_moe.router.gate_linear",
        GateLinear=GateLinearStub)
    tree = ast.parse(pathlib.Path(path).read_text())
    ns = {
        "torch": TorchStub(),
        "logger": LoggerStub(),
        "_LL_BF16_WARMUP_M_RANGE": range(1, 17),
    }
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in (
                "_ll_bf16_router_shapes_from_model",
                "_warmup_ll_bf16_router_gemm"):
            exec(compile(ast.Module(body=[copy.deepcopy(n)], type_ignores=[]),
                         str(path), "exec"), ns)  # noqa: S102
    gate = GateLinearStub()
    gate.weight = FakeTensor((256, 4096), "bfloat16")
    model = SimpleNamespace(modules=lambda: [gate])
    ns["_warmup_ll_bf16_router_gemm"](model)
    return kernel


k = run_helper(ORIG, is_available=True)
check("helper is_available=True (cutlass installed) -> kernel.warmup reached",
      len(k.warmup_calls) == 1)
check("helper is_available=False -> kernel.warmup NOT reached (only gate is "
      "the import probe)",
      len(run_helper(ORIG, is_available=False).warmup_calls) == 0)

# --- the patched call site skips ROCm ----------------------------------------
tmp = tempfile.mkdtemp()
try:
    dst = pathlib.Path(tmp) / REL
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ORIG, dst)
    r = subprocess.run(["git", "apply", "-p1", str(PATCH)], cwd=tmp,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

    def run_patched_if(rocm, has90=True):
        w = FuncMock()
        exec_if(dst, "has_device_capability(90)", {
            "current_platform": PlatformStub(rocm=rocm, has90=has90),
            "worker": WorkerStub(),
            "_warmup_ll_bf16_router_gemm": w,
        })
        return w

    check("PATCHED call site ROCm+has(90) -> warmup NOT entered (guard closes it)",
          len(run_patched_if(rocm=True).calls) == 0)
    check("PATCHED call site CUDA+has(90) -> warmup entered (CUDA unchanged)",
          len(run_patched_if(rocm=False).calls) == 1)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{passed} passed, {failed} failed")
if failed == 0:
    print("\nDEFECT REPRODUCED (desk): the unguarded :356 call site routes "
          "ROCm (gfx1201, has(90) True) into the CUDA-only ll_bf16 warmup "
          "whenever cutlass-dsl is installed; the only gate is the "
          "import-only is_available() probe. The patch closes it with a "
          "one-line is_cuda() check; CUDA behaviour unchanged.")
sys.exit(0 if failed == 0 else 1)
