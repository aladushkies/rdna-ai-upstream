#!/usr/bin/env python3
"""Reproduce the diffusers trio guard defects on the UNPATCHED pinned clone.

Extracts the three guards via ast and execs them against a stub torch that
behaves like ROCm on RDNA3: cuda.is_available()=True, capability (11,0),
torch.version.hip set, device.type == "cuda". All three guards should
wrongly PASS (that is the defect). Run against a patched tree and the
repro correctly stops reproducing.

Exit 0 = defect reproduced on all three guards (unpatched tree).
No GPU / torch install needed. Desk arithmetic only, no stand claim.
"""
import ast
import os
import sys
import types
from pathlib import Path
from typing import Callable

CLONE = Path(os.environ.get(
    "DIFFUSERS_CLONE",
    Path.home() / "workspace/radeon-upstream/t1-scan/repos/diffusers"))
HIP, CAP = "6.4", (11, 0)  # ROCm on RDNA3 (gfx1101)


def stub_torch():
    t = types.ModuleType("torch")
    t.version = types.SimpleNamespace(hip=HIP)
    t.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda device=None: CAP)
    t.Tensor = object
    return t


def extract_func(path, name):
    text = Path(path).read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    raise AssertionError(name)


def main():
    defects = 0

    # 1. SageAttention sm90 constraint passes on RDNA (11,0) >= (9,0)
    src = extract_func(CLONE / "src/diffusers/models/attention_dispatch.py",
                       "_check_device_cuda_atleast_smXY")
    ns = {"torch": stub_torch(), "Callable": Callable,
          "_check_device_cuda": lambda *a, **k: None}
    exec(src, ns)
    q = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"))
    try:
        ns["_check_device_cuda_atleast_smXY"](9, 0)(q, q, q)
        print("DEFECT 1: SageAttention sm90 constraint PASSES on RDNA3/HIP "
              "(fails later inside CUDA kernel import instead)")
        defects += 1
    except ValueError:
        print("ok 1: sm90 constraint rejects HIP (patched?)")

    # 2. gguf opt-in selects CUDA kernels on RDNA
    p = CLONE / "src/diffusers/quantizers/gguf/utils.py"
    tree = ast.parse(p.read_text())
    expr = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == "can_use_cuda_kernels")
    os.environ["DIFFUSERS_GGUF_CUDA_KERNELS"] = "true"
    val = eval(compile(ast.Expression(expr), "<gguf>", "eval"),
               {"os": os, "torch": stub_torch()})
    if val:
        print("DEFECT 2: can_use_cuda_kernels=True on RDNA3/HIP with opt-in "
              "(tries to load CUDA ggml kernel package)")
        defects += 1
    else:
        print("ok 2: can_use_cuda_kernels=False on HIP (patched?)")

    # 3. nunchaku validate_environment passes on RDNA
    src = extract_func(
        CLONE / "src/diffusers/quantizers/nunchaku/nunchaku_quantizer.py",
        "validate_environment")
    sys.modules["torch"] = stub_torch()
    ns = {"is_kernels_available": lambda: True}
    exec(src, ns)
    cfg = types.SimpleNamespace(svdq_w4a4={"precision": "int4"}, awq_w4a16=None)
    try:
        ns["validate_environment"](types.SimpleNamespace(quantization_config=cfg))
        print("DEFECT 3: nunchaku validate_environment PASSES on RDNA3/HIP "
              "despite 'requires a CUDA-capable NVIDIA GPU' message")
        defects += 1
    except ValueError as e:
        print(f"ok 3: nunchaku rejects HIP: {e}")

    print(f"\n{defects}/3 defects reproduced")
    return 0 if defects == 3 else 1


if __name__ == "__main__":
    sys.exit(main())
