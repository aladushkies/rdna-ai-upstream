# Caller audit draft 1 — has_device_capability / is_device_capability_family, 111 no-visible-guard sites (desk)

Base: vLLM pinned clone 6ddf09533610343abc106d27cc8370e9705d6737, production tree vllm/ only.
Scope: the 111 'no-visible-guard' rows of the 405 triage (405 = 3 definitions + 208 cuda-only-path + 83 guard-nearby + 111 no-visible-guard). The 83 guard-nearby and 208 cuda-only-path rows are out of scope here.

## Mechanism (gfx1201 / RX 9070 XT)

- platforms/rocm.py _capability_from_gcn_arch: gfx1201 -> (12,0), to_int()=120. gfx1100 -> (11,0)=110, gfx942 -> (9,4)=94.
- has_device_capability(X) is `120 >= X`: True for every X<=120 used in tree (75/80/89/90/100/110). It never gates anything on RDNA4.
- is_device_capability_family(X) is `(120//10)==(X//10)`: False for 80/90/100/110, True only for 120 (SM120 collision).
- So family() callers are mostly safe-by-arithmetic on RDNA4; has() callers are the trap class; family(120) is the collision class.

## Verdict counts (sum 111)

- A-SAFE-FALSE: 61 — family(80/90/100/110)=False on gfx1201: CUDA branch not taken, explicit reject, or generic fallback/tuning value
- B-GUARDED: 24 — upstream guard outside triage window: is_cuda()/is_rocm branch, super().is_supported, is_deep_gemm_supported()=False on ROCm, module-loaded check, fa_version gate
- C-BENIGN-TRUE: 10 — has()=True but outcome correct on RDNA4 (native bf16/FP8 thresholds, cuda-alike tuning)
- D-LATENT: 12 — has()=True and CUDA-only path behind only package/config/opt-in gate; bites if that gate is satisfied on a ROCm box
- E-FAMILY120: 3 — family(120)=True reachable on gfx1201; tuning/layout or benign-disable consequence
- F-ROCM: 1 — ROCm platform own code, intended

## Findings

No desk-proven reachable-on-default-ROCm defect in the 111. The sharpest items are latent, all package/config/opt-in gated:
1. inkling/amd/moe.py:71 (D): ROCm model file, flat.is_cuda is True under HIP, has(90)=True, only remaining gate ll_bf16.is_available() = cutlass importable. If cutlass Python is installed on the ROCm box, sink-expert linear tries CuTeDSL ll_bf16_gemm instead of torch.mm.
2. quantization/utils/mxfp8_utils.py:289 (D): has(100)=True + has_flashinfer() (package presence) -> imports flashinfer.mxfp8_quantize for generic MXFP8 quantize.
3. warmup/kernel_warmup.py:356,433 (D): has(90)=True enters ll_bf16 warmup (cutlass-import gate inside) and FlashInfer autotune (package + config gate).
4. compilation fusion allreduce_rms_fusion.py:1057 / rms_quant_fusion.py:785 (D): NVFP4 patterns register on has(100)=True once FlashInfer workspace/op exists.
5. qwen_gdn_linear_attn.py:1354 (D, opt-in): VLLM_GDN_DECODE_KERNEL=cuda + is_cuda_alike() (True on ROCm) + has(80)=True leaves only the op-built check before the fused CUDA GDN decode path.
6. kernels/oink_ops.py:18, cute_dsl/skinny_gemm.py:158, oracle/mxfp4.py:637, compressed_tensors_moe_w6a8_mxfp6.py:86, vllm_flash_attn/flash_attn_interface.py:57 (D): same shape, CUDA-ext/backend/import gated.

Family(120) reachable (E), tuning/layout only, stand questions not defects:
- utils/deep_gemm.py:58 should_auto_disable_deep_gemm: True for qwen3_5*/kolibri1 on gfx1201; DeepGEMM already unsupported on ROCm, benign.
- utils/deep_gemm.py:46 get_paged_mqa_page_sizes -> (64,) via Glm5NextIndexerBackend (no is_rocm branch in that override, unlike DeepseekV32IndexerBackend).
- v1 indexer.py:326 DeepseekV41IndexerBackend block sizes [64] instead of [128].
All other family(120) sites (batched_deep_gemm_moe:354, deep_gemm_moe:658, qwen_gdn:512, mxfp4_utils:127, minimax sparse_attention:603, deep_gemm:106, mla prefill flash_attn:230) are B-GUARDED upstream.

Notes / out-of-scope traps: on gfx11 (cap 110) family(110) collides instead (qwen_gdn:506 guarded, flash_attn_interface:80 FA4 claim behind FA4_AVAILABLE); on gfx942 (cap 94) family(90) is True. This draft verdicts gfx1201 only.
Triage-window false positives worth recording: humming is_supported x6 + nvfp4 super() (is_cuda 6+ lines above), GDN family block (is_cuda early return), minimax_m3_use_flashinfer_msa (is_cuda early return), mxfp4_utils (is_cuda block).

## All 111 sites

| # | site | check | verdict | note |
|---|---|---|---|---|
| 0 | vllm/compilation/passes/fusion/allreduce_rms_fusion.py:1057 | `if current_platform.has_device_capability(100):` | D-LATENT | NVFP4 allreduce pattern; only after FlashInfer workspace init succeeds (supports_quant_fusion) |
| 1 | vllm/compilation/passes/fusion/rms_quant_fusion.py:785 | `current_platform.has_device_capability(100)` | D-LATENT | FlashInfer NVFP4 RMS pattern; gated by _FLASHINFER_NVFP4_RMS_QUANT_OP is not None |
| 2 | vllm/config/mamba.py:126 | `if not current_platform.is_device_capability_family(100):` | A-SAFE-FALSE |  |
| 3 | vllm/config/mamba.py:154 | `and not current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 4 | vllm/config/parallel.py:91 | `return current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 5 | vllm/distributed/device_communicators/custom_all_reduce.py:83 | `and current_platform.has_device_capability(100, device_index)` | B-GUARDED | AND _has_local_multicast_support(), which returns False when not is_cuda() |
| 6 | vllm/distributed/device_communicators/custom_all_reduce.py:112 | `and current_platform.is_device_capability_family(100, device.index)` | A-SAFE-FALSE |  |
| 7 | vllm/kernels/oink_ops.py:18 | `OINK_AVAILABLE = current_platform.has_device_capability(100) and hasattr(` | D-LATENT | AND hasattr(torch.ops,'oink'); CUDA ext presence gate |
| 8 | vllm/model_executor/kernels/linear/cute_dsl/ll_bf16.py:84 | `if current_platform.is_device_capability_family(100):` | A-SAFE-FALSE |  |
| 9 | vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm.py:158 | `use_elect_one=current_platform.has_device_capability(90),` | D-LATENT | use_elect_one=True spurious; CuTeDSL skinny GEMM only if cutlass importable/selected |
| 10 | vllm/model_executor/kernels/linear/fp8/humming.py:33 | `if not current_platform.has_device_capability(75):` | B-GUARDED | is_cuda() check 6 lines above in same is_supported (triage window missed) |
| 11 | vllm/model_executor/kernels/linear/int8/humming.py:33 | `if not current_platform.has_device_capability(75):` | B-GUARDED | is_cuda() above |
| 12 | vllm/model_executor/kernels/linear/mxfp4/humming.py:43 | `if not current_platform.has_device_capability(75):` | B-GUARDED | is_cuda() above |
| 13 | vllm/model_executor/kernels/linear/mxfp6/humming.py:35 | `if not current_platform.has_device_capability(75):` | B-GUARDED | is_cuda() above |
| 14 | vllm/model_executor/kernels/linear/mxfp8/humming.py:43 | `if not current_platform.has_device_capability(75):` | B-GUARDED | is_cuda() above |
| 15 | vllm/model_executor/kernels/linear/nvfp4/humming.py:52 | `if not current_platform.has_device_capability(75):` | B-GUARDED | is_cuda() above |
| 16 | vllm/model_executor/kernels/linear/nvfp4/humming.py:123 | `if not current_platform.has_device_capability(100):` | B-GUARDED | has(100)=True, then super().is_supported() has is_cuda() gate |
| 17 | vllm/model_executor/kernels/linear/nvfp4/pytorch.py:39 | `if not current_platform.is_device_capability_family(100):` | A-SAFE-FALSE |  |
| 18 | vllm/model_executor/layers/attention/mla_attention.py:2333 | `if not current_platform.is_device_capability_family(100):` | A-SAFE-FALSE |  |
| 19 | vllm/model_executor/layers/attention/sparse_mla_attention.py:247 | `if not current_platform.is_device_capability_family(100):` | A-SAFE-FALSE |  |
| 20 | vllm/model_executor/layers/attention/sparse_mla_attention.py:1077 | `and current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 21 | vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:263 | `elif not current_platform.is_device_capability_family(100, device_id=device_id):` | A-SAFE-FALSE |  |
| 22 | vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:1087 | `if current_platform.is_device_capability_family(100) and hasattr(` | A-SAFE-FALSE |  |
| 23 | vllm/model_executor/layers/fused_moe/experts/batched_deep_gemm_moe.py:353 | `current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 24 | vllm/model_executor/layers/fused_moe/experts/batched_deep_gemm_moe.py:354 | `or current_platform.is_device_capability_family(120)` | B-GUARDED | family(120)=True but AND is_deep_gemm_e8m0_used()->is_deep_gemm_supported()=False on ROCm (no support_deep_gemm override) |
| 25 | vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:219 | `return current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 26 | vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:416 | `current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 27 | vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:429 | `and (current_platform.is_device_capability_family(90) or sm100_ue8m0)` | A-SAFE-FALSE |  |
| 28 | vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:657 | `current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 29 | vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:658 | `or current_platform.is_device_capability_family(120)` | B-GUARDED | family(120)=True but AND is_deep_gemm_supported()=False on ROCm |
| 30 | vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:701 | `or not current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 31 | vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:830 | `use_psum_layout = current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 32 | vllm/model_executor/layers/fused_moe/oracle/mxfp4.py:637 | `return not current_platform.has_device_capability(100)` | D-LATENT | not has(100)=False keeps MXFP4 activation; humming backend itself CUDA-gated in kernel is_supported |
| 33 | vllm/model_executor/layers/fused_moe/oracle/mxfp4.py:641 | `and current_platform.is_device_capability_family(90)` | A-SAFE-FALSE |  |
| 34 | vllm/model_executor/layers/fused_moe/oracle/mxfp4.py:663 | `and current_platform.is_device_capability_family(90)` | A-SAFE-FALSE |  |
| 35 | vllm/model_executor/layers/fused_moe/oracle/unquantized.py:82 | `if current_platform.is_device_capability_family(90):` | A-SAFE-FALSE |  |
| 36 | vllm/model_executor/layers/indexer_topk.py:197 | `and current_platform.is_device_capability_family(100)` | B-GUARDED | self._is_cuda AND |
| 37 | vllm/model_executor/layers/indexer_topk.py:273 | `elif not current_platform.is_device_capability_family(100):` | B-GUARDED | self._is_cuda branch above |
| 38 | vllm/model_executor/layers/indexer_topk.py:307 | `and current_platform.is_device_capability_family(100)` | B-GUARDED | self._is_cuda AND |
| 39 | vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:499 | `current_platform.is_device_capability_family(100)` | B-GUARDED | early return triton when not is_cuda() above |
| 40 | vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:506 | `current_platform.is_device_capability_family(110)` | B-GUARDED | same early return |
| 41 | vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:512 | `current_platform.is_device_capability_family(120)` | B-GUARDED | family(120) unreachable on ROCm: is_cuda() early return above |
| 42 | vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:518 | `elif current_platform.is_device_capability_family(80) and head_k_dim == 128:` | B-GUARDED | same early return |
| 43 | vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:1354 | `or not current_platform.has_device_capability(80)` | D-LATENT | only under explicit env VLLM_GDN_DECODE_KERNEL=cuda + is_cuda_alike() (True on ROCm); has(80) passes, next gate is op-built check |
| 44 | vllm/model_executor/layers/mamba/mamba_mixer2.py:692 | `self.is_blackwell = current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 45 | vllm/model_executor/layers/mamba/ops/replayssm_config.py:19 | `return current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 46 | vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w6a8_mxfp6.py:86 | `if activation_key is not None and not current_platform.has_device_capability(` | D-LATENT | not has(100)=False: no raise/fallback for MXFP8 activations; humming MoE backend CUDA-gated elsewhere |
| 47 | vllm/model_executor/layers/quantization/fbgemm_fp8.py:52 | `self.use_marlin = not current_platform.has_device_capability(89)` | C-BENIGN-TRUE | use_marlin=False; RDNA4 has native FP8, fbgemm_fp8 is in ROCm supported_quantization |
| 48 | vllm/model_executor/layers/quantization/utils/humming/schema.py:122 | `if not current_platform.has_device_capability(80):` | C-BENIGN-TRUE | bf16 param dtype kept; native bf16 on RDNA |
| 49 | vllm/model_executor/layers/quantization/utils/humming/schema.py:168 | `if not current_platform.has_device_capability(80):` | C-BENIGN-TRUE | same |
| 50 | vllm/model_executor/layers/quantization/utils/marlin_utils_fp8.py:30 | `return current_platform.has_device_capability(75)` | B-GUARDED | callers gate is_cuda() first (fp8/marlin.py:39) |
| 51 | vllm/model_executor/layers/quantization/utils/marlin_utils_fp8.py:99 | `if not current_platform.has_device_capability(89):` | C-BENIGN-TRUE | no 'no native FP8' warning; correct on RDNA4 |
| 52 | vllm/model_executor/layers/quantization/utils/mxfp4_utils.py:127 | `current_platform.is_device_capability_family(family)` | B-GUARDED | inside if current_platform.is_cuda(): block |
| 53 | vllm/model_executor/layers/quantization/utils/mxfp8_utils.py:289 | `if current_platform.has_device_capability(100) and has_flashinfer():` | D-LATENT | has(100)=True AND has_flashinfer() (package presence only); would import flashinfer.mxfp8_quantize if package installed on ROCm box |
| 54 | vllm/model_executor/layers/sparse_attn_indexer.py:690 | `and current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 55 | vllm/model_executor/layers/sparse_attn_indexer.py:740 | `split_kv = 384 if current_platform.is_device_capability_family(100) else 256` | A-SAFE-FALSE |  |
| 56 | vllm/model_executor/models/config.py:846 | `if not current_platform.is_device_capability_family(100) or topk_backend not in (` | A-SAFE-FALSE |  |
| 57 | vllm/model_executor/models/config.py:1175 | `) and not current_platform.is_device_capability_family(100):` | A-SAFE-FALSE |  |
| 58 | vllm/model_executor/models/config.py:2038 | `current_platform.is_device_capability_family(90)` | A-SAFE-FALSE |  |
| 59 | vllm/model_executor/models/config.py:2045 | `current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 60 | vllm/model_executor/models/config.py:2221 | `sm100 = current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 61 | vllm/model_executor/warmup/kernel_warmup.py:356 | `if current_platform.has_device_capability(90):` | D-LATENT | has(90)=True enters warmup; _warmup_ll_bf16_router_gemm returns unless cutlass importable |
| 62 | vllm/model_executor/warmup/kernel_warmup.py:433 | `elif has_flashinfer() and current_platform.has_device_capability(90):` | D-LATENT | has(90)=True AND has_flashinfer() AND autotune enabled in config |
| 63 | vllm/model_executor/warmup/mamba_ssu_autotune.py:81 | `is_blackwell=current_platform.is_device_capability_family(100),` | A-SAFE-FALSE |  |
| 64 | vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py:96 | `current_platform.has_device_capability(110)` | B-GUARDED | has(110)=True (120>=110) but only if nvidia qsa modules are loaded (sys.modules check returns otherwise) |
| 65 | vllm/models/deepseek_v41/attention.py:1414 | `and not current_platform.is_device_capability_family(90)` | A-SAFE-FALSE |  |
| 66 | vllm/models/deepseek_v41/common/engram.py:1332 | `not self.packed_fp4 and not current_platform.has_device_capability(89)` | C-BENIGN-TRUE | software_fp8=False; hardware FP8 path, RDNA4 native e4m3 (stand: numerics) |
| 67 | vllm/models/deepseek_v41/sparse_mla.py:117 | `return [64 if current_platform.is_device_capability_family(90) else 128]` | A-SAFE-FALSE |  |
| 68 | vllm/models/flint/model.py:79 | `if not current_platform.is_device_capability_family(100):` | A-SAFE-FALSE |  |
| 69 | vllm/models/inkling/amd/moe.py:71 | `and current_platform.has_device_capability(90)` | D-LATENT | amd/ model file; flat.is_cuda True under HIP, has(90)=True, ll_bf16.is_available()=cutlass importable only; else torch.mm |
| 70 | vllm/models/minimax_m3/common/indexer.py:618 | `is_sm100 = is_cuda and current_platform.is_device_capability_family(100)` | B-GUARDED | is_cuda variable AND |
| 71 | vllm/models/minimax_m3/common/sparse_attention.py:603 | `current_platform.is_device_capability_family(120)` | B-GUARDED | is_cuda() early return at function top |
| 72 | vllm/models/step5/common/ops/sparse_indexer.py:665 | `if current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 73 | vllm/platforms/rocm.py:1393 | `if not cls.has_device_capability(80):` | F-ROCM | ROCm platform's own bf16 gate, intended |
| 74 | vllm/utils/deep_gemm.py:46 | `return (64,) if current_platform.is_device_capability_family(120) else (32, 64)` | E-FAMILY120 | family(120)=True -> page sizes (64,) only; Glm5NextIndexerBackend block sizes, no is_rocm branch in override |
| 75 | vllm/utils/deep_gemm.py:58 | `current_platform.is_device_capability_family(family)` | E-FAMILY120 | family 120 in excluded tuple for qwen3_5*/kolibri1 -> auto-disable DeepGEMM, already unsupported on ROCm: benign |
| 76 | vllm/utils/deep_gemm.py:105 | `current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 77 | vllm/utils/deep_gemm.py:106 | `or current_platform.is_device_capability_family(120)` | B-GUARDED | family(120)=True -> UE8M0 oracle; consumers gate use_deep_gemm_supported/deep_gemm experts |
| 78 | vllm/utils/deep_gemm.py:798 | `if current_platform.is_device_capability_family(90):` | A-SAFE-FALSE |  |
| 79 | vllm/utils/deep_gemm.py:810 | `2 if next_n == 4 and current_platform.is_device_capability_family(90) else 1` | A-SAFE-FALSE |  |
| 80 | vllm/v1/attention/backends/fa_utils.py:251 | `is_sm90 = current_platform.is_device_capability_family(90)` | A-SAFE-FALSE |  |
| 81 | vllm/v1/attention/backends/fa_utils.py:258 | `fa_version == 4 and current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 82 | vllm/v1/attention/backends/fa_utils.py:287 | `) and current_platform.is_device_capability_family(90)` | A-SAFE-FALSE |  |
| 83 | vllm/v1/attention/backends/flash_attn.py:497 | `current_platform.is_device_capability_family(90)` | A-SAFE-FALSE |  |
| 84 | vllm/v1/attention/backends/flash_attn.py:1332 | `and current_platform.is_device_capability_family(90)` | A-SAFE-FALSE |  |
| 85 | vllm/v1/attention/backends/mla/flashmla_sparse.py:203 | `and current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 86 | vllm/v1/attention/backends/mla/flashmla_sparse.py:213 | `not current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 87 | vllm/v1/attention/backends/mla/flashmla_sparse.py:458 | `if current_platform.is_device_capability_family(100):` | A-SAFE-FALSE |  |
| 88 | vllm/v1/attention/backends/mla/flashmla_sparse.py:872 | `self.fp8_supports_topk_length = current_platform.is_device_capability_family(` | A-SAFE-FALSE |  |
| 89 | vllm/v1/attention/backends/mla/flashmla_sparse.py:1628 | `if not current_platform.is_device_capability_family(90):` | A-SAFE-FALSE |  |
| 90 | vllm/v1/attention/backends/mla/indexer.py:105 | `current_platform.is_device_capability_family(100) or current_platform.is_xpu()` | A-SAFE-FALSE |  |
| 91 | vllm/v1/attention/backends/mla/indexer.py:326 | `if current_platform.is_device_capability_family(120):` | E-FAMILY120 | family(120)=True -> block sizes [64] instead of [128]; DeepseekV41IndexerBackend |
| 92 | vllm/v1/attention/backends/mla/indexer.py:328 | `return [64 if current_platform.is_device_capability_family(90) else 128]` | A-SAFE-FALSE |  |
| 93 | vllm/v1/attention/backends/mla/indexer.py:985 | `if current_platform.is_device_capability_family(90):` | A-SAFE-FALSE |  |
| 94 | vllm/v1/attention/backends/mla/prefill/flash_attn.py:229 | `is_sm100_family = current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 95 | vllm/v1/attention/backends/mla/prefill/flash_attn.py:230 | `is_sm120 = current_platform.is_device_capability_family(120)` | B-GUARDED | family(120)=True but fa_version!=4 gate above: get_flash_attn_version returns None on ROCm |
| 96 | vllm/v1/attention/backends/mla/prefill/flash_attn.py:568 | `and current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 97 | vllm/v1/attention/backends/mla/triton_mla.py:263 | `current_platform.has_device_capability(80)` | C-BENIGN-TRUE | bf16 KV allowed; native bf16 |
| 98 | vllm/v1/attention/backends/triton_attn.py:535 | `current_platform.has_device_capability(80)` | C-BENIGN-TRUE | bf16 KV allowed; native bf16 |
| 99 | vllm/v1/attention/ops/flashmla.py:55 | `if not current_platform.is_device_capability_family(90):` | A-SAFE-FALSE |  |
| 100 | vllm/v1/attention/ops/flashmla.py:66 | `current_platform.is_device_capability_family(90)` | A-SAFE-FALSE |  |
| 101 | vllm/v1/attention/ops/flashmla.py:67 | `or current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 102 | vllm/v1/attention/ops/triton_prefill_attention.py:301 | `elif current_platform.is_cuda_alike() and current_platform.has_device_capability(` | C-BENIGN-TRUE | is_cuda_alike() True on ROCm by design + has(80): block 128 tuning |
| 103 | vllm/v1/attention/ops/triton_reshape_and_cache_flash.py:26 | `return current_platform.has_device_capability(89) or current_platform.is_xpu()` | C-BENIGN-TRUE | fp8 reshape supported; native FP8 RDNA4 |
| 104 | vllm/v1/attention/ops/triton_reshape_and_cache_flash.py:28 | `return current_platform.has_device_capability(80) or current_platform.is_xpu()` | C-BENIGN-TRUE | bf16 reshape supported; native bf16 |
| 105 | vllm/v1/attention/ops/triton_unified_attention.py:1348 | `or current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 106 | vllm/vllm_flash_attn/flash_attn_interface.py:57 | `if not current_platform.has_device_capability(80):` | D-LATENT | not has(80)=False -> FA2 'supported' if FA2_AVAILABLE (import gate) |
| 107 | vllm/vllm_flash_attn/flash_attn_interface.py:67 | `if not current_platform.is_device_capability_family(90):` | A-SAFE-FALSE |  |
| 108 | vllm/vllm_flash_attn/flash_attn_interface.py:78 | `current_platform.is_device_capability_family(90)` | A-SAFE-FALSE |  |
| 109 | vllm/vllm_flash_attn/flash_attn_interface.py:79 | `or current_platform.is_device_capability_family(100)` | A-SAFE-FALSE |  |
| 110 | vllm/vllm_flash_attn/flash_attn_interface.py:80 | `or current_platform.is_device_capability_family(110)` | A-SAFE-FALSE |  |

Desk only, NOT VERIFIED on stand. No upstream sends (accumulate rule).
