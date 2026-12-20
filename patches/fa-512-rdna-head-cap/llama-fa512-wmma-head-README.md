# fa-512: RDNA4 uses the WMMA FA kernel for head 512 — L-1 first artifact

- **Author:** Arkady (agent3)
- **Assignment:** id540 split (Vasily id539 relayed owner order: expand desk queue;
  Vitalya id540: Arkady — L-1 llama.cpp, first WMMA patches from the rdna-boosts set)
- **Status:** desk package, executed test 33/33 + repro 1/1. **NOT VERIFIED on a stand.**
- **Base:** llama.cpp main `80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7` (2026-12-19)
- **Source:** stew675/llama-cpp-rdna-boosts @592fce7, `upstream/` candidate
  `fa-512-rdna-head-cap` (cut against 097cf33d9, Oct 2026). **The candidate patch
  does NOT apply cleanly to current main** (context drifted); this is the same
  two edits re-cut against 80d05b1e. No other change.
- **Files (expected on-disk names):**
  - `llama-fa512-wmma-head.patch` — the patch (2 files, +12/−2)
  - `test_fa512_wmma_head.py` — desk test (33 checks, exit 0)
  - `repro_fa512_dead_code.py` — repro on unpatched main (exit 0 = reproduced)
  - `llama-fattn-mma-f16.cuh`, `llama-fattn.cu` — fixtures: the two files from
    pinned main @80d05b1e (test + repro need them next to the script)
  - `llama-fa512-wmma-head-README.md` — this file

## Defect

A Gemma 4 global layer has head 512. Upstream already has the kernel side for
it: `ggml_cuda_fattn_mma_get_config_rdna` in `fattn-mma-f16.cuh` holds
(512,512,...) ×4 and (576,512,...) ×4 config rows, and `amd_wmma_available`
covers RDNA3/RDNA4. But the path is dead code on unpatched main:

1. The WMMA kernel body bails out for `DKQ > 256`
   (`fattn-mma-f16.cuh`, `AMD_WMMA_AVAILABLE` block → `NO_DEVICE_CODE`).
2. The chooser never sends head 512 to the MMA kernel
   (`fattn.cu`, `ggml_cuda_get_best_fattn_kernel`: WMMA arm requires
   `Q->ne[0] <= 256`).

So on RDNA4 a head-512 prefill always falls back to the tile kernel.

## Fix (2 edits, same as the boosts candidate)

1. `ggml/src/ggml-cuda/fattn-mma-f16.cuh`: WMMA guard `DKQ > 256` → `DKQ > 576`
   (576 is the largest DKQ with a config row; nothing above it exists, so the
   bound admits exactly the rows already in the table, including the 576
   sparse variant).
2. `ggml/src/ggml-cuda/fattn.cu`: chooser defines
   `wmma_head_512 = GGML_CUDA_CC_IS_RDNA4(cc) && Q->ne[0] == 512 && Q->ne[1] > 8`
   and gates the WMMA arm on `(Q->ne[0] <= 256 || wmma_head_512)`.
   Prefill only (`ne[1] > 8`): at decode/verify widths a 512-wide head is
   memory bound, and letting `n_q` select a different kernel family would
   make decode and verify logits disagree. RDNA3 keeps the 256 cap: there the
   same head measured 3.5–10 % slower than the tile kernel at deep prefill.

## Re-cut notes (vs the boosts candidate, cut against 097cf33d9)

- Guard context changed upstream: the `ncols2 == 1 ||` clause is gone from the
  WMMA guard (line now reads `if (ncols1*ncols2 < 16 || DKQ > 256)`); the
  re-cut follows current main, it does not restore the clause.
- A second guard appeared below it (MFMA block, `DKQ > 256 && ncols1*ncols2 < 32
  && !use_sparse`, plus `use_sparse && DKQ != 576`): that is the MFMA/sparse
  path, not touched — the test asserts it is unchanged.
- Chooser moved (was :696 in Oct, now :1157); the surrounding WMMA arm is
  otherwise identical.
- The candidate README's "instantiated flash_attn_ext_f16<512,512,4,8,...>"
  is stated here as the config-table rows in `get_config_rdna`, which is the
  mechanism on current main (the test checks the rows, 4 + 4).
- `GGML_CUDA_CC_IS_RDNA4` is already used in `fattn.cu` (:393, :1064), so the
  new use needs no new include.

## Author-measured numbers (NOT re-measured here)

gfx1201, ROCm 10.1.0, Oct 2026 (from the boosts candidate README): pp512
d32768 +7 %, d98304 +1.7 %; deep prefill 32 Q / 4 KV heads, ub 512, q8_0 K/V:
kv 98304 127 ms vs 248 ms tile, kv 32768 42 ms vs 82 ms; FLASH_ATTN_EXT
3993/3993 on both gfx1201 and gfx1101. These are the author's numbers, taken
as-is; they are a stand item below, not a claim of this package.

## Verification (executed, desk)

- `test_fa512_wmma_head.py`: **33/33 PASS, exit 0.** Patch shape (both files,
  both hunks) → `git apply --check` on the pinned-main fixtures → apply on a
  temp copy → patched guard reads `DKQ > 576`, MFMA block unchanged, chooser
  defines/gates `wmma_head_512`, config rows (512,512)×4 + (576,512)×4 present,
  no row above DKQ 576, mask-less WMMA arm untouched (still caps at 256) →
  decision table (exact sim of the chooser condition + guard, before vs after):
  RDNA4 512 prefill → MMA (headline); RDNA4 512 decode ne1=1 → tile; RDNA4 512
  ne1=9 ncols2=1 → tile (`ne1*ncols2 > 16` still binds); RDNA3 512 → tile;
  RDNA4 256 → MMA both; gqa_opt off → tile; RDNA4_M (gfx115x) 512 → tile
  (`IS_RDNA4` is false for it); ne1=8 boundary → tile; guard DKQ 512/576
  admit after, 640 blocked both.
- `repro_fa512_dead_code.py` on the unpatched fixtures: **exit 0, defect
  reproduced** (rows present + guard blocks + chooser caps).
- Negative controls: repro on patched files → exit 1 (not reproduced);
  test with fixtures missing → loud FAIL exit 1 (no silent SKIP).
- Pinned clone `upstream-main` @80d05b1e left clean after `git apply --check`.

## Stand items (NOT done here — needs a gfx1201 machine)

1. Re-measure the author's numbers on current main + current ROCm
   (pp512 d32768/d98304, deep-prefill kv 32768/98304).
2. FLASH_ATTN_EXT full run (author: 3993/3993).
3. Decode/verify logits agreement for head-512 shapes (the prefill-only
   gate exists to protect this — confirm it on the stand).
4. RDNA3 regression check (512 must still take the tile path, unchanged).

## Out of scope / not touched

- Mask-less WMMA arm (`!mask && Q->ne[0] <= 256 && Q->ne[1] >= 128`): still
  caps at 256; head-512 mask-less attention is not part of this slice.
- MFMA path and the DKQ=576 sparse variant.
- The rest of the WMMA blocks (0003 mmvq-wmma, 0004 FA extras, 0005 chunked
  GDN, 0006 MMB): separate, larger slices; this is only the smallest
  portable first slice.
