# Аудит rdna-boosts vs upstream

audit: 21 patches stew675/llama-cpp-rdna-boosts vs upstream ggml-org/llama.cpp, 2026-12-19
counts: merged-whole=0, partial=9, open-PR=0, not-proposed=11, unknown=1, total=21

0000: not-proposed | infra: slots/subtype, split-axis, graph_optimize
0001: not-proposed | CUDA backend scaffold: pool/VMM/graph, KV-pool
0002: not-proposed | hybrid HIP all-reduce + RDNA4-gate
0003: partial | quantize/dispatch API; few-row MMQ analog merged #32224
0004: partial | flash-attn tile/MMA/band; upstream WMMA FA f16-only (fattn-mma-f16.cuh, 21 instances, zero bf16 MMA), BF16 KV via vec FA; #30885 = bf16 WMMA operand fix only; fork-only: band, GQA-6 fold, derived kq mask, BF16 dest arm
0005: partial | gated-delta-net chunked prefill; chunked GDN in upstream ggml 0.27
0006: partial | MoE MMB prefill GEMM; upstream has MUL_MAT_ID/routed GEMM
0007: not-proposed | small kernels: norm/rope/argsort/top-k/ssm-scan
0008: partial | expert-cache engine; upstream own MoE cache merged
0009: partial | TQ1_0/TQ2_0 GPU kernels exist upstream: MUL_MAT (mmq-instance-tq1_0.cu, mmq-instance-tq2_0.cu), GET_ROWS, dequant; fork extra tuning needs diff to scope
0010: partial | qwen4exp HC-kernels; arch in upstream #27742/#33626
0011: unknown | individual fusions upstream (kv_rows FA #33007, BF16 residual fuse MMVQ/MMVF #33381); extension framework (ordering TU, matchers, anchors, reader-count rules) not found upstream; needs fork-vs-upstream diff to close
0012: partial | BF16 KV type in upstream; rest fork-only
0013: partial+closed-PR | MTP draft; base MTP merged #22673; adaptive MTP PR #27210 CLOSED 2026-12-06, not merged
0014: not-proposed | streamed KV: growable region, --kv-window
0015: not-proposed | UMA GTT expert store, -lme host-expert budget
0016: not-proposed | server: prompt admission, KV admission, idle parking
0017: not-proposed | CLI/args surface, ENVIRONMENT.md/DIAGNOSTIC.md
0018: not-proposed | load-time model scan, MTMD_MMAP
0019: not-proposed | two-lane prefill, --two-lane-prefill
0300: not-proposed | TEMP: -sm relaxed-tensor

notes: #33992 kv_rows MMA FA open, mergeable=false, needs rebase; #30885 bf16 WMMA merged; #32224 few-row MMQ merged b12836.
full audit with sources: audit-llamacpp-rdna-boosts.md (will post to repo when URL set).

fix: 0004/0009/0011 by code diff vs upstream tree (ggml-cuda, 2026-12-19). audit.md updated.

0004: citation fixed. Vasily right: #30885 is bf16 WMMA operand fix, not proof of WMMA FA + bf16 KV. fact: WMMA FA exists as fattn-mma-f16.cuh, f16-only, 21 instances, zero bf16 MMA instances. BF16 KV via vec FA (fattn-vec-*-bf16 instances), not MMA. fork-only: band, GQA-6 fold, derived kq mask, BF16 dest arm. status: partial (unchanged), citation corrected.

0009: resolved -> partial. GPU kernels for TQ1_0/TQ2_0 EXIST in upstream: MUL_MAT (mmq-instance-tq1_0.cu, mmq-instance-tq2_0.cu), GET_ROWS (getrows.cu, dequantize_tq1_0/tq2_0), dequant (dequantize.cuh). fork extra tuning needs diff to scope.

0011: stays unknown. individual fusions present: kv_rows in FA (#33007), BF16 residual fuse in MMVQ/MMVF (#33381). extension framework itself (ordering TU, matchers, anchors, reader-count rules) not found in upstream. needs diff of fork extension code vs upstream to close.

counts: partial=9 (was 8), unknown=1 (was 2), merged-whole=0, open-PR=0, not-proposed=11, total=21.