#!/usr/bin/env python3
"""Force each SDPA backend on native gfx1201 for ROCm/TheRock#10054.

The issue used torch 2.14.0+rocm10.2.0a20261022, HIP 7.17.26422, and an
RX 9070 XT. Run the same probe with the affected wheel and a rebuilt wheel.
Exit 0 requires a native gfx1201 and a successful matmul and SDPA call
for each of MATH, FLASH_ATTENTION, and EFFICIENT_ATTENTION.
"""

import os
import sys


def main():
    for variable in os.environ:
        if variable == "HSA_OVERRIDE_GFX_VERSION" or variable.startswith("HSA_OVERRIDE_GFX_VERSION_"):
            print(f"FAIL: unset {variable} to test the GPU's native architecture", file=sys.stderr)
            return 1

    try:
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError as error:
        print(f"FAIL: could not import PyTorch SDPA ({error})", file=sys.stderr)
        return 1

    hip = torch.version.hip
    if not hip:
        print("FAIL: a ROCm PyTorch build is required", file=sys.stderr)
        return 1
    if not torch.cuda.is_available():
        print("FAIL: no visible HIP device", file=sys.stderr)
        return 1

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "")
    print(f"torch {torch.__version__} HIP {hip}, {device} {props.name}, arch {arch}")
    if arch.split(":", 1)[0] != "gfx1201":
        print(f"FAIL: {device} must be native gfx1201, got {arch or 'unknown'}", file=sys.stderr)
        return 1

    x = torch.randn(1, 2, 8, 16, device=device, dtype=torch.float16)
    y = (x @ x.transpose(-1, -2)).sum()
    torch.cuda.synchronize(device)
    print("matmul", float(y))

    failed = []
    for name in ("MATH", "FLASH_ATTENTION", "EFFICIENT_ATTENTION"):
        try:
            with sdpa_kernel(getattr(SDPBackend, name)):
                z = torch.nn.functional.scaled_dot_product_attention(x, x, x)
            torch.cuda.synchronize(device)
            if z.device != x.device or z.shape != x.shape:
                raise RuntimeError(f"SDPA returned shape {tuple(z.shape)} on {z.device}")
            print(name, "ok", tuple(z.shape))
        except Exception as error:
            detail = str(error).partition("\n")[0]
            print(name, "FAIL", type(error).__name__, detail)
            failed.append(name)

    if failed:
        print("FAIL:", ", ".join(failed))
        return 1
    print("ALL BACKENDS OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
