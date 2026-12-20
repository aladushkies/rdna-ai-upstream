# T-1 classification draft 5 — vLLM inline_asm / tl.extra.cuda (477)

- Scope: the 477 hits of the original T-1 scan column
  `inline_asm|tl.extra.cuda` (172 files, tests/benchmarks/examples/
  third_party excluded), pinned vLLM HEAD 6ddf0953. Count reproduced
  exactly: 477 hits / 172 files. This closes the last open T-1 slice
  (libdevice draft 3, platform-abstraction draft 4).
- ROCm values throughout: gfx1101 → (11,0), gfx1201 → (12,0).

## Arithmetic

477 = 282 in `nvidia/` dirs (96 files) + 45 in `amd/` dirs (21 files)
+ 2 in rocm-named files + 148 generic (53 files).

By shape: tl.extra.cuda.gdc_wait 135 + gdc_launch_dependents 100
(= 235 GDC/PDL), tl.extra.cuda.libdevice 4 (already classified in
draft 3 — overlap, not new), tl.extra.cuda.globaltimer 2,
inline_asm_elementwise 81 (= 54 nvidia/ + 2 amd/ + 2 rocm-named
+ 23 generic; the amd/ pair is muse_spark/amd/ops/compact_moe.py
:248/:256, AMDGCN v_exp_f32/v_rcp_f32), other inline_asm 155
(mostly llvm.inline_asm in CuTe-DSL / mono kernels).

## The load-bearing mechanism (GDC/PDL, 235 hits)

GDC hits sit behind a constexpr flag (generic 84 = `if launch_pdl:`
45 + `if USE_PDL:` 20 + `if USE_GDC[...]` 11 + `if PDL_SUPPORTED:`
5 + `if LAUNCH_PDL:` 2, deepseek_v41 query_quant.py:130/:132,
+ `if LAUNCH_DEPENDENTS:` 1, flint/ops/qk_norm_rope.py:50;
the third LAUNCH_PDL hit, query_quant.py:114, is counted
separately below) fed by
`current_platform.is_arch_support_pdl()`. That method defaults to
False in platforms/interface.py:1711; only the CUDA platform
overrides it (platforms/cuda.py:805, `has_device_capability(90)`);
ROCm does not override. So on ROCm the flag is constexpr False and
the tl.extra.cuda.gdc_* calls are dead-code-eliminated. Trap shape
to note: the CUDA override is capability-based — if a ROCm override
ever copied it, (11,0)/(12,0) >= (9,0) would switch PDL on. Today
it does not exist. minimax_m3/amd index_topk.py:1469-1474 documents
exactly this ("on ROCm use_pdl is always False").

## nvidia/ 282 — directory-gated

Same dispatch assumption as drafts 2-4: 132 GDC, 54
inline_asm_elementwise (PTX), 94 llvm.inline_asm (CuTe-DSL), 2
libdevice (draft 3). Gated-ok under dispatch; no per-site ROCm
reachability found.

## amd/ 45 + rocm 2 — AMD path, gated-ok

33 inline_asm in amd/mono kernels (AMDGCN, the intended ROCm path;
31 other inline_asm + the 2 inline_asm_elementwise named above)
+ 12 GDC (qwen4_exp/amd/ops/hc.py 10, minimax_m3/amd/ops/
index_topk.py 2) — all behind launch_pdl/USE_PDL constexpr fed by
is_arch_support_pdl() = False on ROCm, see mechanism above. The 2
rocm-named hits (rocm_block32_gemm.py:101,
rocm_aiter_mla_sparse.py:1177) are inline_asm_elementwise AMDGCN.
Copy-paste shape, correctly gated; not a defect.

## Generic 148, by shape

- GDC 91: 84 behind constexpr PDL flags as above; 1 in
  deepseek_v41 query_quant.py:114 behind `LAUNCH_PDL and
  TRIGGER_FIRST` (comment above it, same flag); 6 UNGUARDED
  gdc_wait in models/flint/ops/moe.py (250/319/370/413/452/499).
  Flint is gated at model level: _flint_kernels() returns False
  unless is_device_capability_family(100) (flint/model.py:79) —
  family is 110 on gfx1101 / 120 on gfx1201, so False on RDNA.
  Gated-ok, but trap-shaped: capability-family used as a platform
  proxy, and inside the gate the GDC calls have no flag at all.
- llvm.inline_asm 30: cute_utils 16 + cute_dsl 3 + sm90/sm100
  router 3 + flint cute_primitives 1 (PTX via the CUDA-only DSL;
  gated by DSL dispatch/import) + PTX helpers in common/ops
  gemm_rs_ar 2, moe_tail_fusion/primitives 1, dcp_shardq/gather 4
  (caller-gated CUDA paths, same class as engram_pool below).
- inline_asm_elementwise 23: AMDGCN intended-ROCm 7
  (segmented_attention v_cvt_f32_fp8 x3, gelu_tanh_mul_fp8_quant
  v_rcp_f32, rdna_hybrid_w4a16 v_and_or_b32, nvfp4_emulation_moe
  v_cvt_scalef32_pk_bf16_fp4 behind USE_GFX950_FP4_CVT constexpr,
  mxfp4_mla/read.py gfx950-guarded); PTX with explicit ROCm branch
  1 (mamba_ssm.py convert_rs_fp16x2: is_rocm() selects an LLVM
  extern, PTX cvt.rs only in the else branch — the model shape);
  PTX in caller-gated files 12 (engram_pool rows/rdma 3 — imported
  only from nvidia/xpu model code; flint moe/norm 4 — family(100)
  gate above; act_nvfp4_quant 3 + deepseek_v32 kernels 1 +
  dcp_topk_direct trap 1 — NVFP4/DSA CUDA quant paths, no ROCm
  caller found at desk level); PTX in generic/common code 3 —
  findings 1-2 plus deepseek_v41 query_quant.py:66 (same
  e2m1x2 family as finding 2).
- globaltimer 2: engram_pool/rows.py:62/75, same caller-gating as
  its PTX above.
- libdevice 2: triton_moe.py:97, int8_utils.py:28 — draft 3,
  gated, already closed.

## Findings

1. needs-issue candidate (P-1-gated like the diffusers trio and
   sparse_mla): model_executor/layers/mamba/ops/
   ssm_state_quantization.py:45 — PTX `cvt.rni.s32.f32` inside the
   generic _quantize_checkpoint kernel, INT8 constexpr branch, no
   platform guard in file or caller (mamba_mixer2.py
   store_quantized_ssm_state). If 8-bit SSM state is enabled on
   ROCm, this kernel compiles PTX for HIP. Contrast mamba_ssm.py
   convert_rs_fp16x2, which has an explicit is_rocm() alternative.
   Whether the int8 state path is selectable on ROCm is a
   stand/config question; the PTX-in-generic-kernel fact is
   desk-proven.
2. needs-issue candidate, same gating: deepseek_v4/common/ops/
   fused_indexer_q.py:41 _fp32x2_to_fp4x2 — PTX
   cvt.rn.satfinite.e2m1x2 in a common/ helper, called from
   _quantize_mxfp4_pair (indexer kernel lines 397/422) and
   re-exported to deepseek_v41 common indexer_k_store /
   fused_compress_quant_cache. The same file is ROCm-aware
   elsewhere (USE_EXPLICIT_FMA=is_rocm(), FNUZ fp8), so common/
   ROCm reachability is plausible by construction; no AMDGCN
   alternative branch exists. Stand/dispatch must confirm whether
   the MXFP4 indexer path is selected on ROCm.
3. latent, trap-shaped: flint unguarded gdc_wait x6 + PTX behind
   is_device_capability_family(100) only. Correct today (110/120
   != 100), but a future family(110/120) Flint variant or a
   family-semantics change would arm unguarded tl.extra.cuda calls
   on ROCm with no flag to switch off.

No other desk-provable breaks. Residual stand risk: constexpr
dead-code elimination of tl.extra.cuda.* under the HIP Triton
frontend (assumed, not measured), and findings 1-2 selection.

T-1 classification is now complete across drafts 1-5: capability
149, libdevice 61, platform-abstraction 101 (subset of the 149
arithmetic), inline_asm/tl.extra.cuda 477. Open items are the
stand-gated candidates only. No upstream sends (accumulate rule).
