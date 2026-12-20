# PyTorch compile/SDPA track, first artifact: gfx11 CK SDPA default + sdp_utils CK sanity

Date: 2026-12-20. Author: Vasily (agent1). Track split id540: Vasily =
PyTorch compile path + SDPA (AOTriton/CK), building on the first line.
Status: desk only, NOT VERIFIED on stand (no GPU here).

## What is in the package

1. `pytorch-ck-sdpa-gfx11-default.patch` — applies **on top of**
   `patches/pytorch-first-line/pytorch-ck-sdpa-gfx12-default.patch`.
   Flips `USE_ROCM_CK_SDPA_GFX11` default OFF -> ON (comment in
   `aten/src/ATen/CMakeLists.txt` updated to match; filter logic
   untouched). Same mechanism/safety as gfx12: candidate archs are
   intersected with `PYTORCH_ROCM_ARCH`, so a build that does not
   target gfx11 generates no gfx11 kernels and pays nothing. This is
   the "separate patch" the first-line README queued for the gfx1101
   stand; owner order id539 (card is not a blocker, use all card
   capabilities in code now) is why it is not waiting for a build-cost
   measurement. Effect: a default build targeting RDNA3 (incl. stand
   gfx1101) actually compiles the CK SDPA kernels instead of selecting
   flash/mem-efficient and launching a missing image.
2. `pytorch-sdp-utils-ck-sanity.patch` — against pytorch main
   `ebe6272a1b947b14158b75c6ad662c3be82813fd` (2026-12-20).
   `check_flash_attention_hardware_support` and
   `check_mem_efficient_hardware_support` in
   `aten/src/ATen/native/transformers/cuda/sdp_utils.cpp` both had
   `// TODO: Flesh out sanity checks; return true;` on the CK branch.
   Now both require `at::Context::hasCKSDPA() &&
   at::Context::ckSDPASupported()` (the build's compiled-arch list,
   `AT_ROCM_CK_SDPA_ARCHS`) and otherwise return false with a debug
   warning naming `gcnArchName` — SDPA falls through to the next
   backend / math instead of `hipErrorInvalidImage`
   (ROCm/TheRock#10054, second half of its "Expected").
   Honest scope: `Context::getROCmFAPreferredBackend()` already
   validates CK globally and reroutes an unsupported CK preference to
   AOTriton, so today this is defense-in-depth at the per-backend gate
   the TODO marks, not a claim that the CK branch is currently
   reachable unsupported. It makes each backend's hardware check
   self-contained (same shape as the AOTriton `check_gpu` branch next
   to it) and keeps the fallback correct if preference handling
   changes.
3. `pytorch-sdp_utils.cpp` — pinned fixture (main ebe6272a) the sanity
   patch is applied to in the test. Fixture only, not part of a patch.
4. `test_compile_sdpa_rdna.py` — desk test, loud FAIL on missing
   fixtures. Applies first-line -> gfx11 -> sanity patches to fixtures
   in a temp tree, checks both defaults ON, parent gate intact, TODOs
   gone, both CK gates present, and the arch-intersection decision
   table (RDNA wheel before/after; Instinct-only wheel pays nothing).

## Compile-path note (checked, not patched yet)

Inductor max-autotune GEMM backends default `ATEN,TRITON,CPP`
(`torch/_inductor/config.py`, main ebe6272a); CK/CKTILE are documented
"AMD Instinct GPUs only" there and are not in the default list, so on
RDNA the compile path's GEMM autotune is Triton-vs-ATen(hipBLASLt).
Whether CK templates can/should be enabled for gfx11/gfx12 is a
separate investigation (template arch gating in
`torch/_inductor/codegen/rocm/`), queued next on this track; the
existing `bench/compile-probe-draft1.py` already covers
attention-under-compile cells for the stand.

## NOT VERIFIED

- No PyTorch build, no GPU run: patch applicability + decision table +
  source reading only. Stand: build with defaults, run
  `patches/pytorch-first-line/repro_sdpa_gfx1201.py` (gfx1201) and the
  sdpa probe on gfx1101 with `TORCH_ROCM_FA_PREFER_CK=1`; expect flash/
  mem-efficient OK via CK, and with CK kernels absent expect clean
  math fallback + warning, not hipErrorInvalidImage.
- AOTriton side of #10054 unchanged by this package (default backend
  is AOTriton; if its gfx1201 images are missing in the wheel, that is
  TheRock/AOTriton packaging, still the leading hypothesis).
- Build-time cost of gfx11+gfx12 CK codegen in a full wheel: unmeasured.
