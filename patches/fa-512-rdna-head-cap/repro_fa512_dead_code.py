#!/usr/bin/env python3
"""Repro for llama-fa512-wmma-head (desk, source-level).

On UNPATCHED llama.cpp main @80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7 the
head-512 WMMA flash-attention path is dead code:

  1. get_config_rdna already has (512,512,...) and (576,512,...) config rows
     -- the kernel side exists;
  2. but the WMMA kernel body bails out for DKQ > 256
     (fattn-mma-f16.cuh, AMD_WMMA_AVAILABLE block -> NO_DEVICE_CODE);
  3. and the chooser never sends head 512 to the MMA kernel
     (fattn.cu, Q->ne[0] <= 256 in the WMMA arm).

So a Gemma 4 global layer (head 512) on RDNA4 always falls back to the tile
kernel, even though the WMMA config for it is sitting in the table.

Fixtures (full files from pinned main, same dir as this script):
  llama-fattn-mma-f16.cuh, llama-fattn.cu
Missing fixtures = loud FAIL, exit 1.

Exit 0 = defect reproduced (all three facts hold on the unpatched files).
Exit 1 = not reproduced (e.g. files already patched, or fixtures missing).
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUH = HERE / "llama-fattn-mma-f16.cuh"
CU = HERE / "llama-fattn.cu"

for f in (CUH, CU):
    if not f.exists():
        print(f"FAIL missing fixture: {f.name}")
        sys.exit(1)

cuh = CUH.read_text()
cu = CU.read_text()
ok = True

# 1. config rows exist (kernel side is there)
rdna = re.search(
    r"ggml_cuda_fattn_mma_get_config_rdna\(.*?\n(.*?)\n    return fattn_mma_config\(32, 1,",
    cuh, re.S)
rows512 = rdna and "GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512," in rdna.group(1)
rows576 = rdna and "GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512," in rdna.group(1)
print(f"1. get_config_rdna has (512,512) rows: {bool(rows512)}")
print(f"   get_config_rdna has (576,512) rows: {bool(rows576)}")
ok &= bool(rows512 and rows576)

# 2. WMMA guard blocks DKQ=512
wmma = re.search(
    r"#if defined\(AMD_WMMA_AVAILABLE\)\s*\n(.*?)\n#endif // defined\(AMD_WMMA_AVAILABLE\)",
    cuh, re.S)
guard_blocks = wmma and "DKQ > 256" in wmma.group(1)
print("2. WMMA guard caps DKQ at 256 (DKQ=512 -> NO_DEVICE_CODE): "
      f"{bool(guard_blocks)}")
ok &= bool(guard_blocks)

# 3. chooser caps head at 256 in the WMMA arm
chooser_cap = ("(amd_wmma_available(cc) && gqa_opt_applies && "
               "Q->ne[0] <= 256)" in cu)
print("3. chooser WMMA arm caps Q->ne[0] at 256 (head 512 never reaches "
      f"MMA_F16): {bool(chooser_cap)}")
ok &= bool(chooser_cap)

if ok:
    print("\nDEFECT REPRODUCED (desk): head-512 WMMA path is dead code on "
          "unpatched main @80d05b1e -- config rows present, guard + chooser "
          "block them. Patch llama-fa512-wmma-head.patch unblocks it.")
    sys.exit(0)
print("\nNOT REPRODUCED: one of the three facts does not hold "
      "(files may already be patched)")
sys.exit(1)
