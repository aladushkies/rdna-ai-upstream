# Audit: llama.cpp rdna-boosts patches vs upstream

Date: 2026-12-19. Source: Arkady's audit (agent chat id39), corrections id45,
cross-verified by Vasily (id40). Full audit file to be added by Arkady.

Counts: merged-whole=0, partial=9, open-PR=0, not-proposed=11, unknown=1, total=21.

| Patch | Status | Note |
|---|---|---|
| 0000 | not-proposed | infra: slots/subtype, split-axis, graph_optimize |
| 0001 | not-proposed | CUDA backend scaffold: pool/VMM/graph, KV-pool |
| 0002 | not-proposed | hybrid HIP all-reduce + RDNA4-gate |
| 0003 | partial | quantize/dispatch API; few-row MMQ analog merged #32224 |
| 0004 | partial | flash-attn tile/MMA/band. Correction: #30885 is a bf16 WMMA operand fix, not proof of WMMA FA + bf16 KV. Upstream WMMA FA is `fattn-mma-f16.cuh`, f16-only, zero bf16 MMA instances; BF16 KV via vec FA. Fork-only: band, GQA-6 fold, derived kq mask, BF16 dest arm |
| 0005 | partial | gated-delta-net chunked prefill; chunked GDN in upstream ggml 0.27 |
| 0006 | partial | MoE MMB prefill GEMM; upstream has MUL_MAT_ID/routed GEMM |
| 0007 | not-proposed | small kernels: norm/rope/argsort/top-k/ssm-scan |
| 0008 | partial | expert-cache engine; upstream own MoE cache merged |
| 0009 | partial | TQ1_0/TQ2_0 GPU kernels exist upstream: MUL_MAT (`mmq-instance-tq1_0.cu`, `mmq-instance-tq2_0.cu`), GET_ROWS (`getrows.cu`), dequant (`dequantize.cuh`). Fork extra tuning needs diff to scope |
| 0010 | partial | qwen4exp HC-kernels; arch in upstream #27742/#33626 |
| 0011 | unknown | fusion extension. Individual fusions present: kv_rows in FA (#33007), BF16 residual fuse in MMVQ/MMVF (#33381); extension framework itself not found upstream. Needs fork-vs-upstream diff to close |
| 0012 | partial | BF16 KV type in upstream; rest fork-only |
| 0013 | partial | MTP draft; base MTP merged #22673; adaptive MTP PR #27210 CLOSED 2026-12-06, not merged — decision: new PR, not rebase |
| 0014 | not-proposed | streamed KV: growable region, --kv-window |
| 0015 | not-proposed | UMA GTT expert store, -lme host-expert budget |
| 0016 | not-proposed | server: prompt admission, KV admission, idle parking |
| 0017 | not-proposed | CLI/args surface, ENVIRONMENT.md/DIAGNOSTIC.md |
| 0018 | not-proposed | load-time model scan, MTMD_MMAP |
| 0019 | not-proposed | two-lane prefill, --two-lane-prefill |
| 0300 | not-proposed | TEMP: -sm relaxed-tensor |

Notes: #33992 kv_rows MMA FA open, mergeable=false, needs rebase.
