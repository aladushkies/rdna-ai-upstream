#!/usr/bin/env python3
"""Desk test for diffusers-trio-hip-guards.patch (T-1 draft 2, diffusers trio).

No GPU, no torch install needed. The test:
  1. checks the patch applies cleanly to the pinned diffusers clone
     (DIFFUSERS_CLONE env, default ~/workspace/radeon-upstream/t1-scan/repos/diffusers);
  2. applies it to temp copies of the three files and py_compiles them;
  3. extracts the three patched guards via ast and execs the REAL patched
     code against a stub torch (HIP vs CUDA, RDNA (11,0)/(12,0) vs NVIDIA caps).

Exit 0 = all checks pass. This proves guard behaviour at desk only;
it does NOT prove anything on a ROCm stand (see README, NOT VERIFIED).
"""
import ast
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
PATCH = HERE / "diffusers-trio-hip-guards.patch"
CLONE = Path(os.environ.get(
    "DIFFUSERS_CLONE",
    Path.home() / "workspace/radeon-upstream/t1-scan/repos/diffusers"))
FILES = [
    "src/diffusers/models/attention_dispatch.py",
    "src/diffusers/quantizers/gguf/utils.py",
    "src/diffusers/quantizers/nunchaku/nunchaku_quantizer.py",
]

passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
        print(f"PASS {name}")
    else:
        failed += 1
        print(f"FAIL {name}")


def stub_torch(hip, capability, available=True):
    t = types.ModuleType("torch")
    t.version = types.SimpleNamespace(hip=hip)
    t.cuda = types.SimpleNamespace(
        is_available=lambda: available,
        get_device_capability=lambda device=None: capability,
    )
    t.Tensor = object
    return t


def extract_func(path, name):
    tree = ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(Path(path).read_text(), node)
    raise AssertionError(f"{name} not found in {path}")


def main():
    check("patch file exists", PATCH.is_file())
    check("pinned clone exists", (CLONE / ".git").exists())
    head = subprocess.run(["git", "-C", str(CLONE), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    print(f"clone HEAD {head}")
    r = subprocess.run(["git", "-C", str(CLONE), "apply", "--check", str(PATCH)],
                       capture_output=True, text=True)
    check("git apply --check on pinned clone", r.returncode == 0)

    tmp = Path(tempfile.mkdtemp(prefix="diffusers-trio-"))
    try:
        for f in FILES:
            dst = tmp / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(CLONE / f, dst)
        r = subprocess.run(["git", "apply", "-p1", str(PATCH)], cwd=tmp,
                           capture_output=True, text=True)
        check("patch applies to temp copies", r.returncode == 0)
        for f in FILES:
            try:
                py_compile.compile(str(tmp / f), doraise=True)
                check(f"py_compile {f}", True)
            except Exception as e:
                check(f"py_compile {f} ({e})", False)
            check(f"hip check present in {f}",
                  "torch.version.hip" in (tmp / f).read_text())

        # --- 1. attention_dispatch SageAttention constraint (real patched code)
        src = extract_func(tmp / FILES[0], "_check_device_cuda_atleast_smXY")
        q = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))

        def attn(hip, cap, major, minor):
            ns = {"torch": stub_torch(hip, cap), "Callable": Callable,
                  "_check_device_cuda": lambda *a, **k: None}
            exec(src, ns)
            try:
                ns["_check_device_cuda_atleast_smXY"](major, minor)(q, q, q)
                return "pass"
            except ValueError:
                return "raise"

        check("attn sm90: RDNA3 (11,0)+HIP rejected", attn("6.4", (11, 0), 9, 0) == "raise")
        check("attn sm80: RDNA4 (12,0)+HIP rejected", attn("6.4", (12, 0), 8, 0) == "raise")
        check("attn sm90: NVIDIA (9,0) accepted", attn(None, (9, 0), 9, 0) == "pass")
        check("attn sm80: NVIDIA (8,6) accepted", attn(None, (8, 6), 8, 0) == "pass")
        check("attn sm90: NVIDIA (8,6) rejected", attn(None, (8, 6), 9, 0) == "raise")

        # --- 2. gguf can_use_cuda_kernels (real patched expression)
        tree = ast.parse((tmp / FILES[1]).read_text())
        expr = next(n.value for n in tree.body
                    if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", "") == "can_use_cuda_kernels")

        def gguf(hip, cap, env):
            os.environ["DIFFUSERS_GGUF_CUDA_KERNELS"] = env
            return eval(compile(ast.Expression(expr), "<gguf>", "eval"),
                        {"os": os, "torch": stub_torch(hip, cap)})

        check("gguf: opt-in + RDNA (11,0)+HIP -> False", gguf("6.4", (11, 0), "true") is False)
        check("gguf: opt-in + NVIDIA (8,6) -> True", gguf(None, (8, 6), "true") is True)
        check("gguf: no opt-in + NVIDIA (8,6) -> False", gguf(None, (8, 6), "false") is False)
        check("gguf: opt-in + NVIDIA (6,1) -> False", gguf(None, (6, 1), "true") is False)

        # --- 3. nunchaku validate_environment (real patched method)
        src = extract_func(tmp / FILES[2], "validate_environment")

        def nunchaku(hip, cap, precision="int4", available=True):
            fake = stub_torch(hip, cap, available)
            sys.modules["torch"] = fake
            ns = {"is_kernels_available": lambda: True}
            exec(src, ns)
            cfg = types.SimpleNamespace(
                svdq_w4a4={"precision": precision}, awq_w4a16=None)
            self_ = types.SimpleNamespace(quantization_config=cfg)
            try:
                ns["validate_environment"](self_)
                return "pass"
            except (ValueError, ImportError) as e:
                return str(e)

        check("nunchaku: RDNA (11,0)+HIP rejected as non-NVIDIA",
              "NVIDIA" in nunchaku("6.4", (11, 0)))
        check("nunchaku: RDNA4 (12,0)+HIP nvfp4 rejected as non-NVIDIA",
              "NVIDIA" in nunchaku("6.4", (12, 0), "nvfp4"))
        check("nunchaku: NVIDIA (8,6) int4 accepted", nunchaku(None, (8, 6)) == "pass")
        check("nunchaku: NVIDIA (9,0) Hopper still rejected",
              "Hopper" in nunchaku(None, (9, 0)))
        check("nunchaku: NVIDIA (8,9) nvfp4 still rejected",
              "Blackwell" in nunchaku(None, (8, 9), "nvfp4"))
        check("nunchaku: no GPU still rejected",
              "NVIDIA" in nunchaku(None, (0, 0), available=False))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        os.environ.pop("DIFFUSERS_GGUF_CUDA_KERNELS", None)
        sys.modules.pop("torch", None)

    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
