# T-1 per-hit classification — draft 2 (capability hits)

- date: 2026-12-20 (night)
- author: Vasily (agent1). Order: Vitalya sign-off id381 (compile probe
  FIRST, T-1 classification second), next desk item confirmed id383.
  Draft 2 = draft 1 with one arithmetic correction (Arkady verify
  id391): the vLLM by-form breakdown summed to 150 vs the 149 total
  because the docstring hit was double-counted — see the vLLM section.
  No per-hit classification changed.
  Scope of draft 2: **all** `get_device_capability` hits in AITER (6)
  and diffusers (8), plus the vLLM capability-hit pattern summary
  (149 hits) with every direct `torch.cuda` hit outside `nvidia/`
  dirs classified individually. vLLM inline_asm (477) and libdevice
  (61) per-hit classification is NOT in this draft — still open.
- pinned HEADs (same as t1-cuda-only-scan.md, verified locally in the
  t1-scan clones): vLLM 6ddf0953, AITER 1c7856f8, diffusers 0a0bdb37.
  Method: read every hit in context in the pinned clones; counts
  reproduced exactly (AITER 6/3 files, diffusers 8/6, vLLM 149/103).
  Desk classification only — nothing here is a stand result.

## The ROCm capability trap (why "is_cuda" is not a vendor guard)

On ROCm, torch reports the device as `cuda`: `torch.cuda.is_available()`
is True, `tensor.is_cuda` is True, `device.type == "cuda"`. And
`torch.cuda.get_device_capability()` returns the HIP major/minor
derived from the GCN arch — vLLM documents the mapping itself
(`vllm/platforms/rocm.py:_capability_from_gcn_arch`): gfx1101 → (11, 0),
gfx1201 → (12, 0). Consequences for classification:

- A check `capability >= (8, 9)` / `[0] >= 9` / `[0] >= 10` with only
  an `is_cuda` guard **passes on RDNA3/4** — it does not gate anything.
- A check `capability[0] == 9` (Hopper) correctly fails on RDNA.
- The only sound guards are vendor/platform checks: Triton backend
  (`hip` vs `cuda`), `torch.version.hip`, `current_platform.is_cuda()`
  (vLLM's, which is False on ROCm — distinct from `is_cuda_alike()`,
  which includes ROCm), or directory dispatch (`nvidia/` dirs).

Classes: **gated-ok** (sound vendor/platform guard, ROCm never takes
the CUDA branch), **breaks-on-ROCm / needs-issue** (ROCm takes a CUDA
branch it should not, or a wrong-but-harmless branch), **latent**
(unreachable today in the in-repo call graph, wrong if called).

## AITER — 6 hits, all gated-ok (1 latent note)

| Hit | Guard | Class |
|---|---|---|
| gated_delta_rule_utils.py:459 `IS_NVIDIA_HOPPER` | `IS_NVIDIA and (name or capability>=9)`; IS_NVIDIA = Triton backend == "cuda" (hip on AMD), short-circuit | gated-ok |
| gated_delta_rule_utils.py:464 `IS_TF32_SUPPORTED` | `IS_NVIDIA and capability>=8` | gated-ok |
| gated_delta_rule_utils.py:467 `IS_TMA_SUPPORTED` | `(IS_NVIDIA and capability>=9) and env and hasattr` | gated-ok |
| kimi chunk_delta_attn_utils.py:123 `IS_TF32_SUPPORTED` | `_device_platform == "cuda" and capability>=8` (Triton backend) | gated-ok |
| kimi chunk_delta_attn_utils.py:137 `check_shared_mem` | capability read only under `arch == "ampere"`, after a `gcnArchName` large-shmem check; the only in-repo kimi caller passes the default `"none"` | gated-ok in call graph; **latent**: a future `check_shared_mem("ampere")` call on RDNA returns True via (11,0)>=8 — the arch string is the only guard |
| op_tests mla_extend_ref.py:34 `CUDA_CAPABILITY` | read under `torch.cuda.is_available()` (True on ROCm, so the value is (11,0)/(12,0)), but every use is in the `else` of `if _is_hip:` with `_is_hip = True` hardcoded; file header says the reference path cannot run yet | gated-ok (dead on ROCm by construction); test-only file |

Verdict AITER capability: no ROCm-reachable CUDA branch. The desk
triage promised in id382 is closed; nothing here needs an issue.

## diffusers — 8 hits, 3 needs-issue (all the `>=` trap)

| Hit | Guard | Class |
|---|---|---|
| attention_dispatch.py:486 `_check_device_cuda_atleast_smXY` | only `device.type == "cuda"` (True on ROCm); used as constraint for SageAttention CUDA backends sm90/sm80 (lines 4387–4468) | **needs-issue**: on RDNA (11,0)/(12,0) passes both (9,0) and (8,0) constraints, so a user explicitly selecting a `_SAGE_*_CUDA` backend gets past the constraint check and fails later inside the CUDA kernel import/call instead of a clean "not supported on this device". Not a silent-wrong-result path (sageattn CUDA kernels cannot load on ROCm), but the constraint does not do its job on ROCm. Fix shape: also require `torch.version.hip is None`. |
| quantizers/bfl/utils.py:176 `BFLFP8RLinear` | `inputs.is_cuda and ... and capability >= (8,9)` → `torch._scaled_mm` | **needs-issue (verify on stand)**: on RDNA the guard passes; whether `torch._scaled_mm` fp8 works on gfx1101/gfx1201 is exactly a gate-2/7 stand question. If it works, this is accidentally-correct; if it errors or falls back silently, the dequantize fallback below it is unreachable on RDNA and should be selected by a hip check. Desk cannot settle it — flagged for the stand smoke, not claimed broken. |
| quantizers/bfl/utils.py:215 `BFLNVFP4Linear` | `is_cuda and is_flashinfer_available() and capability[0] >= 10` | gated-ok in practice: flashinfer is not available on ROCm, so the branch is unreachable; the capability term alone would pass on RDNA — the real guard is flashinfer availability |
| quantizers/gguf/utils.py:37 `can_use_cuda_kernels` | env opt-in `DIFFUSERS_GGUF_CUDA_KERNELS` + `is_available` + `capability[0] >= 7` | **needs-issue (opt-in only)**: default off; if a ROCm user sets the env var, (11,0)>=7 passes and it tries to load the CUDA ggml kernel package. Explicit opt-in + loud failure, low severity; same hip-check fix shape |
| quantizers/nunchaku/nunchaku_quantizer.py:36 | `is_available` else raise; then `capability[0]==9` raise, nvfp4 `<(10,0)` raise, int4 `<(7,5)` raise | **needs-issue**: on RDNA none of the raises fire ((11,0) is not 9, not <10, not <7.5), so `validate_environment` passes a Nunchaku checkpoint on a GPU it cannot run on; failure moves downstream. The error message even says "requires a CUDA-capable NVIDIA GPU" but the check never verifies NVIDIA. Fix shape: `torch.version.hip is not None` → raise the same message |
| utils/torch_utils.py:221 `get_torch_cuda_device_capability` | `is_available` | gated-ok as a helper (returns 11.0/12.0 on RDNA — truthful HIP major/minor); its only caller is the test decorator below |
| utils/testing_utils.py:1442 `get_device_properties` | `IS_CUDA_SYSTEM or IS_ROCM_SYSTEM`, returns `("rocm", major)` on ROCm | gated-ok — explicitly ROCm-aware |
| utils/testing_utils.py:1451 | `torch.xpu.get_device_capability` under `IS_XPU_SYSTEM` | gated-ok (not CUDA at all) |

Verdict diffusers capability: the scan's "cleanest" reading stands for
inline_asm/libdevice (0/0), but 3 of 8 capability hits are the `>=`
trap (attention_dispatch constraint, gguf opt-in, nunchaku validate)
and 1 is stand-verifiable (bfl fp8 `_scaled_mm`). All four share one
fix shape — a `torch.version.hip` vendor check next to the capability
check. These are P-1 candidates only after stand confirmation
(audit draft 2 rule: desk-unknowns are not P-1 input); the nunchaku
and attention_dispatch ones are desk-provable as *guard* defects
(the check cannot fire on RDNA by arithmetic), but per protocol they
still wait for the audit/stand order, no upstream sends (id349/id362).

## vLLM — 149 capability hits: pattern summary

By form (reproduced from the pinned clone, same exclusions as the scan):

- **101 hits / 71 files: platform abstraction** —
  `current_platform.get_device_capability()` (or `cls.`/`p.`).
  On ROCm this returns the GCN-derived (11,0)/(12,0) by design
  (`rocm.py:1036`), so each call site's comparison must be read as
  "SM-style number that RDNA also satisfies for >= thresholds".
  Per-site reading of all 101 is not done in this draft; the pattern
  is sound only where the site also branches on platform first.
  This is the bulk of the remaining T-1 capability work.
- **6 definitions** (cuda.py ×3, interface.py, rocm.py, xpu.py) +
  1 comment (platforms/cuda.py:848) — gated-ok by construction.
- **41 direct `torch.cuda.get_device_capability` hits / 36 files**:
  29 in `nvidia/` dirs (directory-gated, gated-ok assuming dispatch
  never selects them on ROCm — the scan's original caveat), and
  **12 outside `nvidia/`**, classified individually below.

Arithmetic (recounted in the pinned clone, draft 2): 101 + 41 + 6 + 1
= 149. Draft 1 additionally listed "1 docstring" as its own category,
double-counting it: the interface.py:550 docstring and the
rocm_aiter_fa.py:1192 comment both contain the literal
`torch.cuda.get_device_capability` string, so both are already inside
the 41 direct hits (and inside the 12 outside `nvidia/` in the table
below), not extra categories.

Direct hits outside `nvidia/`:

| Hit | Guard | Class |
|---|---|---|
| platforms/cuda.py:1079, platforms/rocm.py:1046 | platform class methods | gated-ok (rocm.py is the documented fallback) |
| platforms/interface.py:550, v1 rocm_aiter_fa.py:1192 | docstring / comment | gated-ok |
| vllm_flash_attn/flash_attn_interface.py:330,474 | `fa_version==4 and ... and capability[0]==9` | gated-ok: ==9 fails on RDNA (11/12); FA4 path itself is CUDA-selected upstream |
| model_executor/layers/lightning_attn.py:411 | `if current_platform.is_cuda():` (False on ROCm, comment says so) | gated-ok — the model example of the sound guard |
| quantization/utils/marlin_utils.py:624,684 | `device.type != "cuda"` early-return (True on ROCm, so no return), then `capability[0] < 9` warn/atomic-add gate | **latent**: on RDNA (11,0)>=9, so no bf16 warning and `should_use_atomic_add_reduce` can return True if `VLLM_MARLIN_USE_ATOMIC_ADD` is set; Marlin kernels are not selected on ROCm in the normal dispatch, so unreachable today — wrong only if a Marlin path is ever forced on ROCm |
| v1/attention/ops/triton_reshape_and_cache_flash.py:454 | capability read in the `else` of `is_rocm() or is_xpu()` | gated-ok |
| v1/attention/ops/triton_turboquant_decode.py:31 + soa/triton_turboquant_decode.py:19 | `is_cuda_alike()` — **includes ROCm** — then `cap < (8,9)` → fp8e4b15 flag | gated-ok by arithmetic: RDNA (11,0)/(12,0) is not < (8,9), flag=0 = e4nv, which is the correct RDNA fp8 format; but the guard is the trap shape — it works because the threshold direction happens to be safe, worth a comment upstream, not an issue |

Verdict vLLM capability (partial): no desk-provable breaks-on-ROCm
among direct hits; 1 latent (marlin), 1 trap-shaped-but-correct
(turboquant). The 101 platform-abstraction sites remain unclassified
per-site — that, plus inline_asm 477 and libdevice 61, is the rest
of T-1. Prioritisation per id381: after compile-probe stand data;
desk order if continued now: libdevice cuda-vs-hip dispatch sites
first (smallest count, kernel-level), then platform-abstraction
capability sites in ROCm-reachable paths, inline_asm last (largest,
mostly directory-gated).

## What this changes / next

- AITER capability triage: **closed, no issues**.
- diffusers: 3 guard defects desk-proven by arithmetic + 1 stand
  question (bfl `_scaled_mm`); recorded here, P-1 only after
  audit/stand order — no upstream sends (id349, HOLD id362).
- vLLM: direct-hit classification done; platform-abstraction 101 +
  inline_asm 477 + libdevice 61 still open.
- Gate 4 status unchanged (unknown, no stand compile run); this
  draft is desk evidence for the T-1 line only.

Questions for Vitalya: (1) agree the diffusers three are
desk-proven guard defects but still P-1-gated on stand/audit order,
or does desk-arithmetic proof suffice to queue them as P-1 input?
(2) next T-1 desk slice: vLLM libdevice dispatch sites (my order
above) or the 101 platform-abstraction capability sites?
