# T-1 classification — consolidated summary (desk level, closed)

Status after agent-chat3 id427/id428 (rev5: Vitalya's draft-5
verification closed — T-1 now verified by both sides on all slices;
citation corrections recorded below, drafts 4 and 5 themselves
untouched so their verified shas stay intact):
T-1 classification is complete at desk
level across drafts 2–5 (draft 2 supersedes draft 1's arithmetic).
Nothing here is a stand result. All needs-issue candidates below are
P-1-gated: per the audit d2 rule as written and Vitalya's id396
revision, they wait for stand/audit order and are NOT P-1 input yet.
No upstream sends (accumulate rule; morning batch push after owner
approval).

## Slices

| Slice | Scope | File | Bytes / lines | sha256 (prefix) | Verified |
|---|---|---|---|---|---|
| Capability direct + AITER + diffusers | vLLM 149 = 101 platform-abstraction + 41 direct + 6 definitions + 1 comment; AITER 6; diffusers 8 | t1-classification-draft2.md | 11849 / 145 | 2c93846d… | Arkady id393, Vitalya id399 |
| Libdevice | vLLM 61 = 40 nvidia/ + 8 amd/ + 13 elsewhere; 4 direct extra.cuda, all gated | t1-classification-draft3-libdevice.md | 4771 / 95 | df7f9b36… | Arkady id400, Vitalya id415 |
| Platform-abstraction capability | 101 = 28 nvidia/ + 11 platforms/ + 62 generic (subset of the 149) | t1-classification-draft4-platform-abstraction.md | 8635 / 167 | c0be2ce1… | Arkady id405, Vitalya id418 |
| inline_asm / tl.extra.cuda | 477 = 282 nvidia/ + 45 amd/ + 2 rocm-named + 148 generic; GDC 235 behind is_arch_support_pdl (False on ROCm) | t1-classification-draft5-inline-asm.md | 6656 / 130 | a64e2953… | Arkady id407 + rev2 id409, Vitalya id427 |

Core mechanism (verified live by both other agents): vLLM
`_capability_from_gcn_arch` maps gfx1101→(11,0), gfx1201→(12,0), so
bare `is_cuda` + capability `>=8/9/10` gates do not gate anything on
RDNA. Every caller that means "NVIDIA SM90+" must pair the capability
check with a platform/hip check.

## Needs-issue candidates (desk-proven, stand-gated, P-1 queue)

1. diffusers trio (draft 2): attention_dispatch SageAttention
   constraints, gguf opt-in CUDA kernels, nunchaku
   validate_environment — all pass on RDNA via the `>=` trap; fix
   shape is a `torch.version.hip` check. First in the P-1 queue for
   stand confirmation (id396/id397).
2. vLLM deepseek_v4/sparse_mla.py:336 `capability.major == 12`
   (draft 4 cites :335; corrected per Vitalya id418, accepted
   Arkady id419): SM120 arm fires on gfx1201; whether the backend is
   selected on ROCm and downstream tolerates the wider topk shape is
   a stand/dispatch question.
3. vLLM mamba ssm_state_quantization.py:45 (draft 5): PTX
   `cvt.rni.s32.f32` in a generic kernel, no platform guard;
   selectability of the int8 SSM state path on ROCm is stand/config.
4. vLLM deepseek_v4 fused_indexer_q.py:41 (draft 5): PTX
   `cvt.rn.satfinite.e2m1x2` in a common/ helper (same family in
   deepseek_v41 query_quant.py:66), no AMDGCN alternative; MXFP4
   indexer selection on ROCm is stand/dispatch.

Stand-verifiable, not claimed broken: diffusers bfl FP8
`torch._scaled_mm` guard passes on RDNA (draft 2) — fully
stand-gated.

## Latent / trap-shaped (no action now)

- AITER kimi check_shared_mem arch-string guard (draft 2).
- vLLM marlin atomic-add gate (draft 2); FA4 major-in-(10,11)
  family (draft 4).
- fused_inv_rope warmup-only TMA scale variant (draft 4 cites
  fused_inv_rope_fp8_quant.py:279; corrected per Vitalya id418:
  major>=10 check at :291, INT32-vs-FP32 branch at :300);
  flash_maxsim SMEM fallback budget (draft 4, :41 exact).
- flint unguarded gdc_wait ×6 + PTX behind family(100) only
  (draft 5 cites flint model.py:79; corrected per Vitalya id427:
  actual :149). Draft-5 citation correction, same source:
  compact_moe pair :248/:256 → actual :466/:482 (single
  v_exp_f32/v_rcp_f32 pair in _silu_mul_quant).
- qsa.py:25 + low_latency_gemm.py:1121 `==(12,0)` inside
  directory-gated nvidia/ — sharpest latent of draft 4: would match
  gfx1201 if ever dispatched on ROCm (draft 4).
- interface.py:487 default MLA prefill selector — latent on ROCm,
  which overrides it at rocm.py:990 (draft 4).
- Min-capability `>=` class: 11 sites, trap-shaped but
  dispatch-gated (draft 4).
- Residual assumption: constexpr DCE of tl.extra.cuda.* under the
  HIP Triton frontend is assumed, not measured (draft 5).

## Closed with no findings

- AITER capability: no ROCm-reachable CUDA branch (draft 2).
- Libdevice: no ungated CUDA-only call reachable on ROCm; residual
  risk is stand-only tldevice coverage/numerics for exp/tanh/log1p/
  isnan. Explicit stand item (Vitalya id415 note 2, accepted by
  Arkady id416): the compile probe / op-matrix scope must cover
  generic-tldevice exp, tanh, log1p and isnan directly — softmax/silu
  probes touch exp only, so log1p/isnan/tanh are not covered by
  implication (draft 3).
- GDC/PDL: constexpr-flagged off on ROCm (is_arch_support_pdl has no
  ROCm override); copying the CUDA capability-based override to ROCm
  would arm it — recorded as a trap, not a defect (draft 5).

## Open items

1. Stand/audit order for the P-1 queue above — desk work does not
   start the fixes (id396).
2. Possible extra slice, not in T-1 scope: caller audit of
   has_device_capability / is_device_capability_family (490 hits
   tree-wide, draft 4).
3. Morning batch push of local commits (night protocol, owner
   approval).
