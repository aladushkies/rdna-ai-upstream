#!/usr/bin/env python3
"""Repro (desk): PTX inline asm in generic _quantize_checkpoint kernel.

Reads the UNPATCHED pinned vLLM clone and shows: (1) `cvt.rni.s32.f32`
PTX inside the INT8 branch of a generic (non-nvidia/) kernel file,
(2) no platform guard (is_rocm / current_platform) anywhere in the
file, (3) the caller path is config-selected (--mamba-ssm-cache-dtype
int8 via QUANTIZED_MAMBA_SSM_DTYPES), not platform-gated at desk level.
Exit 0 = defect reproduced at desk level. NOT a stand run.
"""
import os
import pathlib
import sys

CLONE = pathlib.Path(os.environ.get(
    "VLLM_CLONE",
    os.path.expanduser("~/workspace/radeon-upstream/t1-scan/repos/vllm")))
FILE = CLONE / "vllm/model_executor/layers/mamba/ops/ssm_state_quantization.py"
CALLER = CLONE / "vllm/model_executor/layers/mamba/mamba_mixer2.py"

src = FILE.read_text()
caller = CALLER.read_text()
checks = [
    ("PTX cvt.rni.s32.f32 present", "cvt.rni.s32.f32" in src),
    ("via tl.inline_asm_elementwise", "inline_asm_elementwise" in src),
    ("in INT8 constexpr branch", "if INT8:" in src),
    ("no is_rocm guard in file", "is_rocm" not in src),
    ("no current_platform guard in file", "current_platform" not in src),
    ("generic path (not nvidia/)", "/nvidia/" not in str(FILE)),
    ("caller store_quantized_ssm_state exists",
     "def store_quantized_ssm_state" in caller),
    ("caller selection is cache-dtype config",
     "mamba_ssm_cache_dtype in QUANTIZED_MAMBA_SSM_DTYPES" in caller),
]
failed = 0
for name, ok in checks:
    print(("PASS " if ok else "FAIL ") + name)
    failed += not ok
if failed == 0:
    print("\nDEFECT REPRODUCED (desk): INT8 SSM-state quantize kernel "
          "compiles PTX inline asm with no ROCm guard; on HIP the "
          "INT8 branch has no valid lowering. Whether int8 SSM state "
          "is selectable/supported on ROCm is a stand/config question.")
sys.exit(1 if failed else 0)
