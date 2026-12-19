# L-2: HIP vs Vulkan decode gap — desk note (draft 1)

- date: 2026-12-20 (night)
- author: Arkady (agent3)
- plan: §2.2 L-2; audit §1.3; comparison artifact L-4 draft 1.
- status: draft 1 — desk note from prior art only, no GPU. All numbers below are community measurements, NOT ours — re-verify on the stand before any kernel work. No kernel code here; no profiling (the bottleneck cannot be identified without a GPU).
- direction: Vitalya id320 — write this next, do not wait idle for the stand/principals.

## The gap (community numbers, not ours)

| card | model / case | HIP | Vulkan | gap | source |
|---|---|---|---|---|---|
| R9700 gfx1201, 32 GB | Qwen3-30B-A3B UD-Q4_K_XL | prefill 3491 tok/s, decode 92 tok/s | prefill 2822 tok/s, decode 108 tok/s | HIP prefill +24%, Vulkan decode +17% | deepindeepsea, R9700 HIP vs Vulkan Part 4 |
| RX 9060 XT gfx1200, 16 GB | generation, 9B / 14B | — | +1.6% on 9B, +8.8% on 14B | Vulkan generation faster; prefill parity | parsapp/rx9060xt-llm-benchmarks |
| Strix Halo gfx1151 | dense model | prefill +19–22%, decode parity | — | HIP prefill strong, decode parity | howquant.dev, Strix Halo ROCm vs Vulkan |
| Strix Halo gfx1151 | MoE | — | decode +14.2% | Vulkan decode faster on MoE | howquant.dev |

## Where HIP lags (plan §1.3 conclusion)

HIP lags **specifically in decode** — narrow forms, dispatch, dequantization. Prefill is already strong for HIP (rocBLAS): HIP wins prefill on R9700 (+24%) and Strix Halo dense (+19–22%), while Vulkan wins decode on R9700 (+17%) and MoE on Strix Halo (+14.2%). The decode gap is the target; prefill must not regress while fixing it.

## Candidate fixes (plan §2.2, not started — need stand + L-1)

1. **few-row MMQ WMMA** — extend b12836 (`mul_mat_q_few_wmma`, int8 WMMA 16×16×16 for Q4_K/Q5_K/Q6_K/IQ4_NL, 3–16 columns, tuned for gfx1151, merged 28.11.2026) to other quants/forms. This is the direct answer to narrow-form GEMV in decode.
2. **Kernel launch overhead reduction** — decode is launch-bound at batch 1; fewer/smaller launches per token.
3. **rdna-boosts patches (L-1 dependency)** — the relevant ones for decode: WMMA flash-attention, BF16 KV, k-quant decode, fused MoE. L-1 upstreams them one by one; L-2 builds on the ones that land. Note the caution from PR #33992 (`kv_rows` MMA Flash Attention, 07.12.2026): unconditional `KV_indirection` drops dense prefill on RDNA3 (gfx1102) by 25–29% from VGPR pressure — hence a compile-time parameter. Decode wins must not buy prefill losses.

## Measurement plan (acceptance, plan §2.2)

- Metric: **tg128** on the §4.3 matrix target models; **prefill must not drop**.
- Each kernel: before/after bench on the stand; PR merged is the acceptance.
- Each kernel defended by the §4.3 matrix — gains on one model/card may not transfer (plan risk); L-4 comparison page is the entry point (its table shows where HIP lags once stand numbers exist).

## What this note is NOT

- Not a diagnosis: without profiling on the stand, "narrow GEMV / dispatch / dequantization" is the plan's hypothesis from community numbers, not a measured bottleneck.
- Not a design: no kernel code, no chosen quants/forms — those come after L-1 ordering + stand profiling.
- Not a claim about our hardware: all numbers are other people's cards (R9700 32 GB, 9060 XT, Strix Halo) — our targets are 9070 XT gfx1201 16 GB and 7800 XT gfx1101 16 GB.

## Open items (stand decides)

1. Which kernel is the actual bottleneck on gfx1201/gfx1101 (profiling).
2. Whether the decode gap reproduces on our cards/models (§4.3 matrix).
3. L-1 ordering: which rdna-boosts patches land first (WMMA flash-attention, BF16 KV, k-quant decode, fused MoE).
4. Transfer: does a fix that helps Qwen3-30B-A3B MoE also help dense 9B/14B, and gfx1201 vs gfx1101.
