"""Minimal repro for ROCm/TheRock#10054 (OPEN): SDPA FLASH and EFFICIENT
fail with hipErrorInvalidImage on gfx1201, MATH works.

Verbatim repro from the issue (indentation fixed; the issue body renders
the try/with block flat). Pinned environment from the issue:
torch 2.14.0+rocm10.2.0a20261022, HIP 7.17.26422, 2x RX 9070 XT (gfx1201).

Observed on that wheel (issue text):
    ver 2.14.0+rocm10.2.0a20261022 hip 7.17.26422 arch gfx1201
    matmul 267.5
    MATH ok (1, 2, 8, 16)
    FLASH_ATTENTION FAIL AcceleratorError CUDA error: device kernel image is invalid
    EFFICIENT_ATTENTION FAIL AcceleratorError CUDA error: device kernel image is invalid

Run on the stand (H-1, RX 7800 XT gfx1101 does NOT reproduce this --
it is gfx1201-specific; use the 9070 XT):
    python3 repro_sdpa_gfx1201.py

Exit code: 0 if MATH/FLASH/EFFICIENT all print ok; 1 if any backend fails.
On a machine without a ROCm torch (this VM included) it prints SKIP and
exits 0 -- the repro is only meaningful on the stand.
"""

import sys

try:
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError as e:  # no torch at all (e.g. this VM)
    print(f"SKIP: torch not importable here ({e}); run on the RDNA stand")
    sys.exit(0)

if not torch.cuda.is_available():
    print("SKIP: torch.cuda.is_available() is False; run on the RDNA stand")
    sys.exit(0)

p = torch.cuda.get_device_properties(0)
print(torch.__version__, torch.version.hip, p.gcnArchName, p.name)
x = torch.randn(1, 2, 8, 16, device="cuda", dtype=torch.float16)
y = (x @ x.transpose(-1, -2)).sum()
torch.cuda.synchronize()
print("matmul", float(y))

failed = []
for name in ("MATH", "FLASH_ATTENTION", "EFFICIENT_ATTENTION"):
    try:
        with sdpa_kernel(getattr(SDPBackend, name)):
            z = torch.nn.functional.scaled_dot_product_attention(x, x, x)
        torch.cuda.synchronize()
        print(name, "ok", tuple(z.shape))
    except Exception as e:
        print(name, type(e).__name__, str(e).splitlines()[0])
        failed.append(name)

if failed:
    print("FAIL:", ", ".join(failed))
    sys.exit(1)
print("ALL BACKENDS OK")
