# T-1: CUDA-only pattern scan (first pass)

Date: 2026-12-19. Method: text scan of Python sources, tests/benchmarks/
examples/third_party excluded. Raw hits are triage input, not verdicts:
many are correctly gated CUDA paths. Next step is per-hit classification
(gated-ok / breaks-on-ROCm / needs-issue).

Pinned HEADs:
- vllm-project/vllm @ 6ddf09533610343abc106d27cc8370e9705d6737
- ROCm/aiter @ 1c7856f86c54ffc2eabdd85d08d2db130b524799
- huggingface/diffusers @ 0a0bdb377aa7716a1f5033faaa370c088f6903a8

## Counts (hits / files)

| Repo | inline_asm/tl.extra.cuda | get_device_capability | libdevice | shared>64KiB explicit |
|---|---|---|---|---|
| vLLM (4191 py) | 477 / 172 | 149 / 103 | 61 / 29 | 14 / 6 |
| AITER (2271 py) | 159 / 59 | 6 / 3 | 52 / 21 | 6 / 3 (all in op_tests) |
| diffusers (1322 py) | 0 / 0 | 8 / 6 | 0 / 0 | 0 / 0 |

## Reading

- diffusers: cleanest. No inline asm, no libdevice; capability checks are
  few and localized (attention_dispatch, quantizers). Low T-1 priority.
- AITER: inline_asm is mostly AMD-side (FlyDSL/Gluon, gfx950/gfx1250,
  `triton.language.extra.hip.libdevice`) — expected, not CUDA-only debt.
  Real checks: the 6 `get_device_capability` hits in gated_delta_net /
  kimi_delta_attn utils (guarded by IS_NVIDIA / platform check — verify
  ROCm path never reaches them ungated).
- vLLM: the bulk. `tl.extra.cuda.libdevice` uses need per-site check vs
  `tl.extra.hip.libdevice` equivalents (some sites already dispatch
  cuda/hip/intel, e.g. quantization int8_utils). Explicit >64KiB shared
  assumptions cluster in nvidia/ model dirs (228KiB SMEM constants) —
  gated by directory, verify dispatch never selects them on ROCm.
  RDNA4 config_selector already caps LDS at 65536.

## Next

1. Classify vLLM libdevice + inline_asm hits: gated / ungated.
2. Verify AITER capability guards on ROCm import path.
3. diffusers: spot-check attention_dispatch capability gate on ROCm.
