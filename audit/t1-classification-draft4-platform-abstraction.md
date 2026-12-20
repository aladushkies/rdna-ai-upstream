# T-1 classification draft 4 — vLLM platform-abstraction capability sites (101)

- Scope: the 101 `current_platform.get_device_capability()` (or
  `cls.`/`p.`) hits left unclassified in draft 2, read per-site in
  context. Pinned HEAD: vLLM 6ddf0953 (t1-scan clone).
- Count reproduced: 150 raw `get_device_capability` hits in `vllm/`
  = 41 direct `torch.cuda` + 6 definitions + 1 comment
  (platforms/cuda.py:848) + 102 platform-abstraction, of which 1 is
  in `third_party/` (flash_linear_attention/ops/utils.py:161,
  `major >= 9` — outside the scan scope of draft 2, flagged below)
  → 101 in scope. Arithmetic of draft 2 (101+41+6+1=149) stands.
- ROCm values throughout: gfx1101 → (11,0)/110, gfx1201 → (12,0)/120.

## Arithmetic

101 = 28 in `nvidia/` dirs + 11 in `vllm/platforms/` + 62 generic.

- `nvidia/` 28: directory-gated, gated-ok under the same dispatch
  assumption as draft 2. Note the sharpest latent shape inside:
  qwen4_exp/nvidia/ops/qsa.py:25 `== (12, 0)` and
  low_latency_gemm.py:1121 `== (12, 0)` would match gfx1201 exactly
  if dispatch ever selected those files on ROCm; deepseek_v4/v41,
  hy_v4, inkling, kimi_k3, minimax_m3, step5, zaya sites are
  major==9/10/12 or dict/set lookups of the same family.
- `platforms/` 11: cuda.py 468/594/701 (CUDA class, unreachable on
  ROCm), xpu.py:216 (XPU class), rocm.py 797/990 (capability passed
  to `validate_configuration` of ROCm/FA backends — by design),
  rocm.py:1394 (bf16 error message only), interface.py:487
  (default MLA prefill selector: major==10 → Blackwell priorities,
  else FLASH_ATTN-only; ROCm overrides it at rocm.py:990, so the
  default is latent on ROCm), interface.py 573/596/614 — see
  "API semantics" below.

## Generic 62, by guard shape

### Sound platform guard before the read (gated-ok)

`is_cuda()` / `not is_rocm()` / caller-side `is_cuda()` makes the
capability comparison unreachable on ROCm: config/compilation.py:336,
config/vllm.py:968, distributed/custom_all_reduce.py:254,
determinism/batch_invariant_configs.py:1544+1664 (explicit
`if is_cuda() else None` — the model shape),
kernels/linear/nvfp4/flashinfer.py:42 (note: its
`>=120 and <130` arm would match gfx1201=120, the is_cuda guard is
load-bearing), fused_moe/cutlass_moe.py:1086,
gpt_oss_triton_kernels_moe.py:48 (explicit is_rocm branch below),
moe_fused_mul_sum.py:88, hpc/gated_mla.py:56 + hpc_ihc.py:66
("only CUDA" return above; sets {100,103} anyway),
humming/priority.py:21, marlin_utils.py:56 (`if not is_rocm()`),
nvfp4_utils.py:63, w8a8_utils.py:24/34/44,
glm5next/common/kda.py:186+297, fa_utils.py:94 (`is_rocm()` early
return None), triton_mla.py:247, triton_attn.py:520,
triton_unified_attention.py:1037+1133 (both `_select_gemma_cuda_*`
callers gated `is_cuda()` at :1320/:1503 — inside, major==12 would
select the SM12x 101 KB-SMEM config on gfx1201, so the caller gate
is load-bearing), topk_topp_triton.py:168, utils/flashinfer.py:200,
kernels/mhc/flashinfer_mega.py:87 (is_cuda return above the dict
lookup).

### Exact-match / dict-lookup with no RDNA key (gated-ok)

RDNA (11,0)/(12,0) simply misses: config/vllm.py:2105 `==(7,5)`,
prefix_prefill.py:20 `==(7,5)`, flashinfer_all_reduce.py:96
(keys 90/100/103/107), symm_mem.py:97 (keys "9.0".."10.7"),
skinny_gemm_plans.py:521 (keys (10,0)/(10,3)/(12,1) — gfx1201
(12,0) misses by one minor), skinny_fp8_block_gemm.py:341
(key (10,3)), flashinfer_moe_ep.py:68 (set {(9,0),(10,0),(10,3),
(10,7)}), glm5next/common/model.py:606 (keys {107,103}),
allreduce_rms_fusion.py:193 (passed to oneshot-size dict lookup),
flashinfer.py:913 (major==10), mla/prefill/flash_attn.py:538
(major==9), mla/prefill/selector.py:93 (validate_configuration),
topk_topp_sampler.py:109 (FlashInfer supports (8,0)..(12,1) —
includes RDNA arithmetically, but has_flashinfer() gates first;
FlashInfer is not a ROCm path).

### Logging / metadata only (gated-ok)

config/model.py:2761, quantization/torchao.py:120 (error text),
worker/startup_plan.py:69 (hash factor), flashinfer.py:1339
(log line), warmup/flashinfer_autotune_cache.py:62 (cache key).

### Min-capability `>=` checks — trap-shaped, dispatch decides

These pass on RDNA by arithmetic; whether that is wrong depends on
platform dispatch elsewhere, not on the comparison: config/vllm.py:1066
(quant min capability), compressed_tensors.py:528, quark.py:429,
moe_wna16.py:83+171 (AutoAWQ min 75), MPLinearKernel.py:48,
kernels/linear/__init__.py:790/1073/1424 (capability fed to
kernel `is_supported`; registry itself is platform-enum filtered
at :1077, and the :1424 NVFP4-W4A16 force-arm only fires for
cc in (100,103), else Marlin/Humming preference — Marlin's own
is_supported checks availability, so no desk-provable wrong
selection), marlin_utils.py:121 (inner query has the is_rocm
guard at :54), humming/schema.py:320 (`sm>=80` → bf16 default;
correct on RDNA). Class: trap-shaped-but-dispatch-gated; a stand
item only if a quant scheme is selected on RDNA that has no ROCm
kernel — desk cannot prove that here.

### FA4 major-in-(10,11) — latent

flash_attn.py:317 `is_sm100_family = major in (10,11)` and
mla/prefill/flash_attn.py:594 `major in (10,11)`: gfx1101 matches
the "SM100 family" arm arithmetically. Both sit inside FA4 backend
classes that ROCm does not select (fa_utils returns None on ROCm;
rocm.py backend priorities are ROCm backends), and :594 also
requires `_is_vllm_fa`. Latent, same family as draft 2's marlin
note; flash_attn.py:186 (major read for compile keys) likewise.

## Trap candidates that are ROCm-reachable as written

1. **deepseek_v4/sparse_mla.py:335** `capability.major == 12` —
   no platform guard in `build_c128a_topk_metadata` or its caller
   (metadata builder in the same generic file). On gfx1201 the
   SM120 arm is taken: `global_decode` is the full-width buffer
   instead of `[:max_compressed_tokens]`, and the result is
   reshaped `view(num_decode_tokens, 1, -1)` — a wider topk
   indices tensor than the adaptive-width path every other arch
   gets. Whether the DeepSeek-V4 sparse-MLA backend is ever
   selected on ROCm, and whether downstream tolerates the wider
   shape, is a stand/dispatch question; the comparison itself is
   desk-proven to fire on gfx1201. Needs-issue candidate (first
   from the platform-abstraction slice), P-1-gated like the
   diffusers trio.
2. **deepseek_v4/common/ops/fused_inv_rope_fp8_quant.py:279**
   `tma_aligned_scales = capability.major >= 10` in
   `get_warmup_keys` (common/, no platform guard): True on both
   RDNA parts, so warmup compiles the INT32 packed-UE8M0 scale
   variant ("for SM100") instead of FP32 scales. The runtime
   grouped path imports nvidia/ops (grouped_wo_a.py), so this is
   warmup-only as far as desk reading shows — wrong-variant
   compile cost / cache pollution, not a runtime break.
   Latent/warmup-only.
3. **v1/pool/flash_maxsim/_common.py:41** `_smem_budget`
   fallback: `cap.major >= 9` → 232,448 B (Hopper opt-in SMEM).
   Primary path is the Triton driver `max_shared_mem` query
   (correct on ROCm); the capability table only runs if the
   driver query throws, in which case RDNA (64 KB LDS) would be
   budgeted 227 KB and autotune pruning would keep configs that
   cannot launch. Latent (fallback-only).

## API semantics (interface.py:573/596/614)

`has_device_capability(x)` is `current >= x`: on RDNA
`has_device_capability(90)` and `(100)` are True.
`is_device_capability_family(110)` is True on gfx1101 (11.x
family), `(120)` True on gfx1201. The definitions are
platform-generic by design; every caller that means "NVIDIA SM90+"
must pair them with `is_cuda()` (triton_mla/triton_attn above do).
Caller audit of has/is/family (490 hits tree-wide) is outside the
101-site scope — flagged as its own possible slice, not done here.
Excluded third_party site utils.py:161 (`major >= 9`, no guard
visible at the site) is the same shape.

## Verdict

Platform-abstraction slice: **classified**. Of 101: 28
directory-gated, 11 platform-class, 62 generic — of the generic,
the large majority are sound-guard, exact-match/dict-miss, or
logging-only. No desk-provable breaks-on-ROCm. New findings:
1 needs-issue candidate (sparse_mla major==12 on gfx1201,
stand/dispatch-gated), 2 latent (fused_inv_rope warmup TMA
scales; flash_maxsim SMEM fallback), 1 latent family (FA4
major-in-(10,11) on gfx1101), min-capability `>=` sites
trap-shaped but dispatch-gated. Q1 status unchanged (diffusers
trio waits for stand/audit order, id396); draft 3's stale Q1 line
superseded. T-1 remaining: inline_asm 477. No upstream sends
(id349 rule, morning-push approval protocol).
