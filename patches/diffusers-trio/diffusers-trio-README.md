# diffusers trio — HIP guard fixes (desk patch, NOT VERIFIED on stand)

Author: Василий. Assignment: Виталя id432 (Mikhail's orders relayed:
write code now without the stand, no upstreams, accumulate locally),
Аркадий id433 (trio via files channel, checkout untouched).
Source classification: `audit/t1-classification-draft2.md` (diffusers
section), P-1 queue item 1 in `audit/t1-classification-summary.md`.
Base: huggingface/diffusers pinned clone @
`0a0bdb377aa7716a1f5033faaa370c088f6903a8` (t1-scan clone).

## NOT VERIFIED

No ROCm stand run. This patch is desk-written from open docs/code and
desk-tested with a stub torch only. Whether each guard actually fires
on gfx1101/gfx1201 hardware, and whether downstream behaviour matches
the intent, is a stand question — no claim without a stand run
(id432 rule). No upstream send (id349/id432: accumulate locally).
Astra hostile review: APPROVED WITH NOTES, no P1, P-1 desk item
pending stand run (id488); notes folded in below.

## The defect (all three, same shape)

On ROCm, `torch.cuda.is_available()` is True, `device.type == "cuda"`,
and `torch.cuda.get_device_capability()` returns the GCN-derived
(11, 0) on RDNA3 / (12, 0) on RDNA4. Every `capability >= (8,0)/(9,0)`
style check therefore passes on AMD GPUs, so guards that mean
"NVIDIA CUDA, at least smXY" do not gate anything on RDNA. Fix shape
for all three: pair the capability check with `torch.version.hip`
(the same idiom diffusers already uses at
`attention_dispatch.py:3858` and `utils/testing_utils.py:61`).

## The three fixes (`diffusers-trio-hip-guards.patch`)

1. `src/diffusers/models/attention_dispatch.py` —
   `_check_device_cuda_atleast_smXY` (line 483): reject when
   `torch.version.hip is not None`, error message keeps its original
   prefix and adds "(NVIDIA CUDA; ROCm/HIP is not supported by this
   backend)". Before: an RDNA user explicitly selecting a SageAttention
   CUDA backend passed the constraint and failed later inside the CUDA
   kernel import/call instead of a clean "not supported" error.
   Correction to draft 2: the helper gates FOUR backends, not only
   CUDA-named ones — `_SAGE_QK_INT8_PV_FP8_CUDA` (sm90),
   `_SAGE_QK_INT8_PV_FP8_CUDA_SM90` (sm90),
   `_SAGE_QK_INT8_PV_FP16_CUDA` (sm80) and
   `_SAGE_QK_INT8_PV_FP16_TRITON` (sm80). The patch rejects HIP for all
   four: the helper's own name/semantics is "CUDA at least smXY", and
   the sageattention package is NVIDIA-CUDA software. Open question
   for a maintainer/stand: if the Triton variant is ever meant to run
   on ROCm, split the helper instead — desk cannot settle that, flagged
   here rather than silently assumed either way. Astra (id488) checked
   the shipped SageAttention package: CUDA-only packaging/import graph
   (unconditional `._fused` CUDA extension import, NVCC/`CUDA_HOME`,
   NVIDIA arch list), so rejecting HIP is currently a safety guard, not
   a demonstrated regression; a future ROCm SageAttention would make
   the shared helper too broad. Scope note: generic `SAGE`/`SAGE_HUB`
   registrations use `_check_device_cuda`, not this helper — not covered
   by this hunk; stand/follow-up must confirm they cannot be selected
   on ROCm with a custom SageAttention build.
2. `src/diffusers/quantizers/gguf/utils.py` — `can_use_cuda_kernels`
   (line 34): add `torch.version.hip is None`. Before: with the
   opt-in env `DIFFUSERS_GGUF_CUDA_KERNELS=true`, an RDNA user passed
   `capability[0] >= 7` and diffusers tried to load the CUDA ggml
   kernel package. Default-off path unchanged.
3. `src/diffusers/quantizers/nunchaku/nunchaku_quantizer.py` —
   `validate_environment` (line 24): raise the existing
   "requires a CUDA-capable NVIDIA GPU" error also when
   `torch.version.hip is not None`. Before: on RDNA none of the
   capability raises fired ((11,0) is not 9, not < (10,0), not
   < (7,5)), so a Nunchaku checkpoint was accepted on a GPU it cannot
   run on and failed downstream. Caveat (Astra id488): `is_kernels_available()`
   is checked before torch import and before the HIP condition, so a
   ROCm host without the `kernels` package still gets the existing
   installation `ImportError` first — "NVIDIA error up front" holds
   only once that package is present.

Out of scope, unchanged: bfl FP8 `torch._scaled_mm` guard
(`quantizers/bfl/utils.py:176`) — stand-verifiable only, may be
accidentally correct on RDNA; fully stand-gated per summary.

## Verification done at desk (reproducible)

- `repro_diffusers_trio.py` — extracts the three guards from the
  UNPATCHED pinned clone via ast, execs them against a stub torch
  behaving like ROCm/RDNA3 (hip set, capability (11,0)): **3/3 defects
  reproduced** (sm90 constraint passes, `can_use_cuda_kernels=True`
  with opt-in, nunchaku validation passes). Exit 0.
- `test_diffusers_trio_guards.py` — `git apply --check` against the
  pinned clone, applies the patch to temp copies, `py_compile` all
  three files, then execs the REAL patched guard code (ast-extracted)
  against stub torch: HIP+RDNA rejected in all three, NVIDIA
  accept/reject boundaries unchanged (sm90 (9,0) ok / (8,6) rejected,
  gguf opt-in and (6,1) cases, nunchaku Hopper/Blackwell/no-GPU
  errors preserved). **25 passed, 0 failed.** Exit 0. Provenance
  caveat (Astra id488, P2): the test is not self-checking — it prints
  the clone HEAD but does not assert it equals the pinned
  `0a0bdb377aa7716a1f5033faaa370c088f6903a8`, so 25/0 alone proves
  only the supplied fragments, not that they came from that commit;
  Astra closed the gap for this review via GitHub API blob IDs
  (`886228f`, `e9fd8db`, `b8f20d7` match patch index prefixes,
  `git apply --check` clean). Add a pinned-SHA assert before relying
  on the test standalone.
- The pinned clone was left clean (`git status` empty) and the
  rdna-ai-upstream checkout untouched (id429 blocker / id433 route);
  this package lives outside both and travels via the files channel.

Run: `python3 repro_diffusers_trio.py && python3 test_diffusers_trio_guards.py`
(clone path overridable via `DIFFUSERS_CLONE`).

## What a stand run still has to prove

1. On gfx1101/gfx1201 ROCm PyTorch: capability really reports
   (11,0)/(12,0) and `torch.version.hip` is set (premise check).
2. Selecting a `_SAGE_*` backend on RDNA now raises the constraint
   error cleanly; default attention backend selection unaffected.
3. GGUF load on RDNA with the opt-in env set falls back to the
   non-CUDA path instead of attempting the ggml CUDA package.
4. Nunchaku checkpoint load on RDNA (with `kernels` package present)
   raises the NVIDIA error up front; INT4 and NVFP4 configs.
5. NVIDIA regression: the three paths raise/accept exactly as before,
   with one wording change (Astra id488, P3): the attention error text
   now also carries the ROCm sentence, so a below-threshold NVIDIA GPU
   gets a different message though it raises identically — "exactly as
   before" was too strong; split HIP/capability branches if exact text
   matters to callers.
6. Generic `SAGE`/`SAGE_HUB` routes and any ROCm Sage/AITER path on
   the stand (outside this patch's scope, see fix 1).
