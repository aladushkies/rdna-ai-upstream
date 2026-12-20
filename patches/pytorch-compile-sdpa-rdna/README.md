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
   the separate gfx1101 candidate queued by the first-line README.
   A default build targeting gfx1101 now includes that target in the
   CK SDPA code generation list. Build cost and the runtime behavior on
   gfx1101 still need measurement.
2. `pytorch-sdp-utils-ck-sanity.patch` — against pytorch main
   `ebe6272a1b947b14158b75c6ad662c3be82813fd` (2026-12-20).
   `check_flash_attention_hardware_support` and
   `check_mem_efficient_hardware_support` in
   `aten/src/ATen/native/transformers/cuda/sdp_utils.cpp` both had
   `// TODO: Flesh out sanity checks; return true;` on the CK branch.
   Now both require `at::Context::hasCKSDPA() &&
   at::Context::ckSDPASupported()` (the build's compiled-arch list,
   `AT_ROCM_CK_SDPA_ARCHS`) and otherwise return false with a debug
   warning naming `gcnArchName`. A successful end-to-end fallback
   needs a separate runtime test.
   `Context::getROCmFAPreferredBackend()` already
   validates CK globally and reroutes an unsupported CK preference to
   AOTriton, so today this is defense-in-depth at the per-backend gate
   the TODO marks, not a claim that the CK branch is currently
   reachable unsupported. It makes each backend's hardware check
   self-contained (same shape as the AOTriton `check_gpu` branch next
   to it) and keeps the fallback correct if preference handling
   changes.
3. `pytorch-sdp_utils.cpp` is the C++ fixture from PyTorch
   `ebe6272a1b947b14158b75c6ad662c3be82813fd`. The top-level and ATen
   CMake fixtures in `../pytorch-first-line/` are from a separate PyTorch
   commit, `859bf365afe2fe610a43baa39b41098fe7478d26`.
4. `test_compile_sdpa_rdna.py` applies the gfx12 and gfx11 defaults in
   order to the CMake fixtures, then applies the CK sanity patch to the C++
   fixture. The test verifies the fixture blobs before applying patches.
   CMake executes the extracted CK options and architecture filter before
   and after each patch. The cases cover explicit architecture lists,
   per-generation opt-outs, an Instinct-only list, unsupported targets,
   and disabled parent, ROCm, or flash-attention flags.
5. `check_ck_gates.cpp` compiles the CK branches extracted from the patched
   C++ fixture. Stubbed Context and device properties let the harness
   exercise both gates with all combinations of CK availability, architecture
   support, and debug mode. Each case checks the returned decision and
   the warning, including its architecture.

Run from the repository root with Git, CMake 3.27 or newer, and a C++17
compiler available on `PATH`. The compiler defaults to `c++` and can be
set through `CXX`.

```sh
python3 patches/pytorch-compile-sdpa-rdna/test_compile_sdpa_rdna.py
```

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

- Full PyTorch build and GPU run. On the stand, build with defaults and run
  `patches/pytorch-first-line/repro_sdpa_gfx1201.py` (gfx1201) and the
  sdpa probe on gfx1101 with `TORCH_ROCM_FA_PREFER_CK=1`; expect flash/
  mem-efficient OK via CK, and with CK kernels absent expect clean
  math fallback + warning, not hipErrorInvalidImage.
- AOTriton side of #10054 unchanged by this package (default backend
  is AOTriton; if its gfx1201 images are missing in the wheel, that is
  TheRock/AOTriton packaging, still the leading hypothesis).
- Build-time cost of gfx11+gfx12 CK codegen in a full wheel: unmeasured.
