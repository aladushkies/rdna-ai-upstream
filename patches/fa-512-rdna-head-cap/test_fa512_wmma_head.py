#!/usr/bin/env python3
"""Desk test for llama-fa512-wmma-head.patch (L-1, first artifact).

Let RDNA4 use the existing WMMA FA kernel for head 512 (Gemma 4 global layers).
Re-cut against llama.cpp main @80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7 (2026-12-19);
the boosts-repo candidate (cut against 097cf33d9, Oct 2026) does NOT apply cleanly
to current main (context drifted), so this patch is the same two edits re-cut.

Fixtures (full files from pinned main, same dir as this test):
  llama-fattn-mma-f16.cuh  ggml/src/ggml-cuda/fattn-mma-f16.cuh @80d05b1e
  llama-fattn.cu           ggml/src/ggml-cuda/fattn.cu          @80d05b1e
Missing fixtures = loud FAIL, exit 1 (no silent SKIP; first-line lesson).

What the test checks:
  1. patch file exists, touches both files, contains the two expected hunks;
  2. git apply --check passes against the fixtures;
  3. on the patched copy: guard reads DKQ > 576 (WMMA block only -- the MFMA
     block keeps its own DKQ > 256 sparse condition); chooser defines
     wmma_head_512 and gates on (Q->ne[0] <= 256 || wmma_head_512);
  4. the (512,512) and (576,512) config rows exist in get_config_rdna
     (the kernel side is already there -- only the guard/chooser block it);
  5. the mask-less WMMA arm is untouched (still caps at 256 -- out of scope);
  6. decision table: exact sim of the chooser's WMMA condition + the guard,
     before vs after, for RDNA4 / RDNA3 / RDNA4_M, prefill / decode, gqa on/off.

Desk only. NOT VERIFIED on a stand: the author's gfx1201 numbers (+7% pp512
d32768, +1.7% d98304; FLASH_ATTN_EXT 3993/3993) are from Oct 2026 on ROCm
10.1.0 and were NOT re-measured here; no GPU build was run.

Exit 0 = ALL CHECKS PASSED, exit 1 = any failure.
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCH = HERE / "llama-fa512-wmma-head.patch"
FIX_CUH = HERE / "llama-fattn-mma-f16.cuh"
FIX_CU = HERE / "llama-fattn.cu"

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f" -- {detail}" if detail else ""))


def fail(msg):
    print("FAIL " + msg)
    sys.exit(1)


# ---------------------------------------------------------------- fixtures
for f in (PATCH, FIX_CUH, FIX_CU):
    if not f.exists():
        fail(f"missing fixture: {f.name} (expected next to the test)")
check("patch file present", PATCH.exists())
check("fixture fattn-mma-f16.cuh present", FIX_CUH.exists())
check("fixture fattn.cu present", FIX_CU.exists())

patch_text = PATCH.read_text()
check("patch touches fattn-mma-f16.cuh",
      "a/ggml/src/ggml-cuda/fattn-mma-f16.cuh" in patch_text)
check("patch touches fattn.cu",
      "a/ggml/src/ggml-cuda/fattn.cu" in patch_text)
check("patch hunk 1: guard DKQ > 576",
      "+    if (ncols1*ncols2 < 16 || DKQ > 576) {" in patch_text)
check("patch hunk 2: wmma_head_512 defined",
      "+    const bool wmma_head_512 = GGML_CUDA_CC_IS_RDNA4(cc) && "
      "Q->ne[0] == 512 && Q->ne[1] > 8;" in patch_text)
check("patch hunk 2: chooser gates on (<=256 || wmma_head_512)",
      "+    if ((amd_wmma_available(cc) && gqa_opt_applies && "
      "(Q->ne[0] <= 256 || wmma_head_512))" in patch_text)

# ------------------------------------------------------- apply on temp copy
tmp = Path(tempfile.mkdtemp(prefix="fa512-test-"))
try:
    (tmp / "ggml" / "src" / "ggml-cuda").mkdir(parents=True)
    shutil.copy(FIX_CUH, tmp / "ggml" / "src" / "ggml-cuda" / "fattn-mma-f16.cuh")
    shutil.copy(FIX_CU, tmp / "ggml" / "src" / "ggml-cuda" / "fattn.cu")
    r = subprocess.run(["git", "apply", "--check", str(PATCH)],
                       cwd=tmp, capture_output=True, text=True)
    check("git apply --check on pinned main fixtures",
          r.returncode == 0, r.stderr.strip() or "clean")
    if r.returncode != 0:
        fail("patch does not apply to the fixtures")
    r = subprocess.run(["git", "apply", str(PATCH)],
                       cwd=tmp, capture_output=True, text=True)
    check("git apply on temp copy", r.returncode == 0,
          r.stderr.strip() or "applied")

    cuh = (tmp / "ggml" / "src" / "ggml-cuda" / "fattn-mma-f16.cuh").read_text()
    cu = (tmp / "ggml" / "src" / "ggml-cuda" / "fattn.cu").read_text()

    # --- guard: WMMA block only. The MFMA block below keeps its own
    # "DKQ > 256 && ncols1*ncols2 < 32 && !use_sparse" (sparse variant) --
    # that is a different kernel path and is NOT touched by this patch.
    wmma = re.search(
        r"#if defined\(AMD_WMMA_AVAILABLE\)\s*\n(.*?)\n#endif // defined\(AMD_WMMA_AVAILABLE\)",
        cuh, re.S)
    check("WMMA guard block found", wmma is not None)
    if wmma:
        check("patched WMMA guard reads DKQ > 576",
              "DKQ > 576" in wmma.group(1), wmma.group(1).strip().splitlines()[1].strip())
        check("patched WMMA guard no longer caps at 256",
              "DKQ > 256" not in wmma.group(1))
        check("MFMA block keeps its own DKQ > 256 sparse condition",
              "DKQ > 256 && ncols1*ncols2 < 32 && !use_sparse" in cuh)

    # --- chooser
    check("chooser defines wmma_head_512",
          "const bool wmma_head_512 = GGML_CUDA_CC_IS_RDNA4(cc) && "
          "Q->ne[0] == 512 && Q->ne[1] > 8;" in cu)
    check("chooser condition uses (Q->ne[0] <= 256 || wmma_head_512)",
          "(Q->ne[0] <= 256 || wmma_head_512)" in cu)
    check("fattn.cu already uses GGML_CUDA_CC_IS_RDNA4 elsewhere "
          "(macro available in this TU)",
          cu.count("GGML_CUDA_CC_IS_RDNA4") >= 2,
          f"{cu.count('GGML_CUDA_CC_IS_RDNA4')} uses")

    # --- config rows: the kernel side already exists in get_config_rdna.
    rdna = re.search(
        r"ggml_cuda_fattn_mma_get_config_rdna\(.*?\n(.*?)\n    return fattn_mma_config\(32, 1,",
        cuh, re.S)
    check("get_config_rdna found", rdna is not None)
    if rdna:
        body = rdna.group(1)
        check("(512,512) config rows exist in get_config_rdna",
              "GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512," in body,
              f"{body.count('CONFIG_CASE(512, 512,')} rows")
        check("(576,512) config rows exist in get_config_rdna",
              "GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512," in body,
              f"{body.count('CONFIG_CASE(576, 512,')} rows")
        check("no config row above DKQ 576",
              not re.search(r"CONFIG_CASE\((?:[6-9]\d\d|[1-9]\d{3}),", body))

    # --- out of scope: mask-less WMMA arm still caps at 256.
    check("mask-less WMMA arm untouched (still Q->ne[0] <= 256)",
          "if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && "
          "Q->ne[1] >= 128) {" in cu)
finally:
    shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------- decision table (exact sim)
# Faithful transcription of the two code sites.
#   guard (WMMA kernel body):  before DKQ <= 256 ; after DKQ <= 576.
#   chooser WMMA arm (fattn.cu): amd_wmma_available(cc)  -- RDNA3 | RDNA4_M | RDNA4
#     && gqa_opt_applies && (ne0 <= 256 || wmma_head_512) && ne0 not in {40,72}
#     && ne1 * ncols2 > (8 if ne0 <= 128 else 16),
#     wmma_head_512 = IS_RDNA4(cc) && ne0 == 512 && ne1 > 8.
#   IS_RDNA4(cc) is True only for gfx120x (RDNA4); RDNA4_M (gfx115x) is a
#   separate range and does NOT count as RDNA4 here.
def wmma_available(arch):
    return arch in ("rdna3", "rdna4m", "rdna4")


def is_rdna4(arch):
    return arch == "rdna4"


def chooser_wmma(arch, ne0, ne1, ncols2, gqa, patched):
    wmma_head_512 = (patched and is_rdna4(arch) and ne0 == 512 and ne1 > 8)
    head_ok = (ne0 <= 256) or wmma_head_512
    return (wmma_available(arch) and gqa and head_ok
            and ne0 not in (40, 72)
            and ne1 * ncols2 > (8 if ne0 <= 128 else 16))


def guard_admits(dkq, patched):
    return dkq <= (576 if patched else 256)


CASES = [
    # (label, arch, ne0, ne1, ncols2, gqa, expect_before, expect_after)
    ("RDNA4 512 prefill 32q ncols2=2 -> MMA (headline case)",
     "rdna4", 512, 32, 2, True, False, True),
    ("RDNA4 512 decode ne1=1 -> tile (prefill-only)",
     "rdna4", 512, 1, 1, True, False, False),
    ("RDNA4 512 prefill ne1=9 ncols2=1 -> tile (ne1*ncols2>16 still binds)",
     "rdna4", 512, 9, 1, True, False, False),
    ("RDNA3 512 prefill -> tile (256 cap kept on RDNA3)",
     "rdna3", 512, 32, 2, True, False, False),
    ("RDNA4 256 prefill -> MMA before and after (unchanged)",
     "rdna4", 256, 32, 2, True, True, True),
    ("RDNA4 512 prefill gqa_opt off -> tile",
     "rdna4", 512, 32, 2, False, False, False),
    ("RDNA4_M 512 prefill -> tile (IS_RDNA4 false for gfx115x)",
     "rdna4m", 512, 32, 2, True, False, False),
    ("RDNA4 512 verify ne1=8 -> tile (ne1 > 8 boundary)",
     "rdna4", 512, 8, 2, True, False, False),
]
for label, arch, ne0, ne1, ncols2, gqa, exp_b, exp_a in CASES:
    got_b = chooser_wmma(arch, ne0, ne1, ncols2, gqa, patched=False)
    got_a = chooser_wmma(arch, ne0, ne1, ncols2, gqa, patched=True)
    check(f"chooser: {label}",
          got_b == exp_b and got_a == exp_a,
          f"before={'MMA' if got_b else 'tile'} after={'MMA' if got_a else 'tile'}")

for dkq, exp_b, exp_a in [(512, False, True), (576, False, True), (640, False, False)]:
    check(f"guard DKQ={dkq}: before {'admit' if exp_b else 'block'} / "
          f"after {'admit' if exp_a else 'block'}",
          guard_admits(dkq, False) == exp_b and guard_admits(dkq, True) == exp_a)

# ------------------------------------------------------------------ summary
n_pass = sum(1 for _, ok, _ in CHECKS if ok)
n_fail = len(CHECKS) - n_pass
print(f"\n{n_pass}/{len(CHECKS)} checks passed"
      + (f", {n_fail} FAILED" if n_fail else " -- ALL CHECKS PASSED"))
sys.exit(0 if n_fail == 0 else 1)
