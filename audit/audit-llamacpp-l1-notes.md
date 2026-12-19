# L-1: Per-patch upstreaming notes (rdna-boosts → llama.cpp upstream)

**Date:** 2026-12-19
**Source audit:** `audit-llamacpp-rdna-boosts.md` (21 patches, counts: merged-whole=0, partial=9, open-PR=0, not-proposed=11, unknown=1)
**Rule:** upstreaming is per-patch, one small PR at a time, with bench on the stand. Coordinate with patch author stew675 (patches are MIT, but upstreaming чужой работы without the author is bad practice and risks rejection). Upstream limits 2 open PRs per person.

## Priority order

1. **#33992 (kv_rows MMA FA)** — not part of the 21, but the top candidate. Open, strong RDNA3/4 tests, needs rebase (mergeable=false). Related #33803 (Volta) merges first or second.
2. **0009 (TQ1_0/TQ2_0 GPU)** — GPU kernels already exist in upstream (MMQ/GET_ROWS/dequant), so the fork's extra tuning is small and self-contained. Verify by diff what is extra, then propose the delta.
3. **0013 (adaptive MTP)** — PR #27210 CLOSED 2026-12-06, not merged. Needs a NEW PR from scratch, not a rebase. Reopen the discussion with the author first.
4. **0002 (hybrid all-reduce)** — small, self-contained, but gated to RDNA4 pending community verification on RDNA3 pairs. Verify on RDNA3 pair first.
5. **0003 (quantize/dispatch)** — partial (few-row MMQ analog merged #32224). Propose the remaining pieces (BF16 src1 cache, VDR family) one by one.
6. **0014 (streamed KV)** — unique, but large and architectural; upstream will likely demand splitting. Not first.

## Per-patch notes

### 0000 — Infra (slots/subtype, split-axis, graph_optimize)
- status: not-proposed
- action: SKIP as a standalone PR. It is fork infrastructure. Upstream already has compute-buffer sharing (ggml 1.3.0) as an independent implementation. Do not propose.
- blocker: none (no action).

### 0001 — CUDA backend scaffold
- status: not-proposed
- action: SKIP as a standalone PR. Upstream has its own pool/VMM/graph. The fork version was never proposed and duplicates upstream infra.
- blocker: none (no action).

### 0002 — Hybrid HIP all-reduce + RDNA4-gate
- status: not-proposed
- action: CANDIDATE (small). First verify on an RDNA3 pair (author gated it to RDNA4 pending community verification on RDNA3 pairs). Then propose as one PR with a bench showing the all-reduce benefit.
- blocker: RDNA3-pair verification (needs stand with 2 cards or a community report).
- depends: stand.

### 0003 — Quantize/dispatch API
- status: partial (few-row MMQ analog merged #32224, b12836)
- action: CANDIDATE (split). Propose the remaining pieces separately: (a) BF16 src1 cache, (b) VDR vec-dot family, (c) 2–8-col verify. Each as its own PR with a bench.
- blocker: needs bench on stand for each piece.
- depends: stand.

### 0004 — Flash-attention (tile/MMA/band, quantized K/V, GQA-6 fold, BF16 dest)
- status: partial (WMMA FA f16 exists as fattn-mma-f16.cuh; BF16 KV via vec FA; #30885 is a bf16 operand fix only)
- action: CANDIDATE (split). The fork's band, GQA-6 fold, derived kq mask, BF16 destination arm are not in upstream. Propose them one by one. Note: maintainer already declined returning the WMMA FA kernel (issue #26220), so frame each piece as an incremental improvement with a bench, not as "bring back WMMA FA".
- blocker: needs bench; maintainer stance on WMMA FA (issue #26220).
- depends: stand; #33992 (kv_rows FA) is the related open PR — coordinate, do not duplicate.

### 0005 — Gated-delta-net chunked prefill
- status: partial (chunked GDN in upstream ggml 0.27.0)
- action: CANDIDATE (narrow). The fork's bf16/gfx11 WMMA ports of libr4d kernels are not in upstream. Propose the bf16/gfx11 port as one PR with a bench vs upstream chunked GDN.
- blocker: needs bench showing advantage over upstream chunked GDN.
- depends: stand.

### 0006 — MoE MMB prefill GEMM
- status: partial (upstream has MUL_MAT_ID / routed GEMM and top-k)
- action: CANDIDATE (narrow). Propose the MMB (bf16-WMMA dequant-weight GEMM) and the exact INT8-WMMA k-quant routed-expert path as separate PRs, each with a bench vs upstream MoE GEMM.
- blocker: needs bench showing advantage over upstream MoE GEMM.
- depends: stand.

### 0007 — Small kernels (norm, rope, argsort, top-k, etc.)
- status: not-proposed
- action: LOW PRIORITY. The ops exist in upstream; the fork's RDNA-tuned variants were never proposed. Propose only if a bench shows a clear win on a specific kernel. Otherwise skip.
- blocker: needs per-kernel bench to justify.
- depends: stand.

### 0008 — Expert-cache engine
- status: partial (upstream own MoE cache merged, incl. #33963, #33473, #33698, #33612, #34318)
- action: SKIP the fork's slab/UMA engine as a whole (upstream already has its own MoE cache). Propose only a specific missing capability if one is identified by diff.
- blocker: none (no action unless a gap is found).

### 0009 — TQ1_0/TQ2_0 GPU kernels
- status: partial (GPU MUL_MAT, GET_ROWS, dequant exist in upstream: mmq-instance-tq1_0/tq2_0.cu, getrows.cu, dequantize.cuh)
- action: CANDIDATE (small). Diff the fork's TQ kernels vs upstream to find what is extra (tuning, bit-identical CPU AVX2 paths). Propose the delta as one PR.
- blocker: needs the diff to scope the delta.
- depends: code diff (no GPU needed).

### 0010 — qwen4exp (hyper-connection, lightning indexer, QSA pack)
- status: partial (arch in upstream #27742, qwen4_moe #33626 merged 2026-12-03)
- action: CANDIDATE (narrow). Propose HC-kernels, lightning indexer, QSA pack separately, each with a bench. The arch itself is already in upstream, so do not propose that.
- blocker: needs bench per piece.
- depends: stand.

### 0011 — Fusion extension
- status: unknown (individual fusions present: #33007 kv_rows, #33381 BF16 residual fuse; extension framework not found)
- action: HOLD. Do not propose until the fork's extension code is diffed vs upstream to determine what the framework adds beyond the individual fusions already in upstream.
- blocker: diff of fork extension code vs upstream tree.
- depends: code diff (no GPU needed).

### 0012 — Seams (BF16 KV type, cparams, loader hook, state pipeline)
- status: partial (BF16 KV type in upstream: -ctk/-ctv accept bf16)
- action: SKIP the bulk (loader hook, state pipeline, mask forwards are fork-only infra). Propose only if a specific missing capability is identified.
- blocker: none (no action unless a gap is found).

### 0013 — MTP draft (adaptive draft depth, draft vocab subset, draft reserve)
- status: partial + closed PR (base MTP merged #22673; adaptive MTP PR #27210 CLOSED 2026-12-06, not merged)
- action: CANDIDATE (new PR). Open a NEW PR for adaptive draft depth from scratch (do not rebase #27210). Coordinate with author stew675 first. Draft vocab subset, draft reserve, h-rows path are not in upstream — propose separately if wanted.
- blocker: author coordination; upstream 2-open-PR limit.
- depends: author.

### 0014 — Streamed KV (growable region, --kv-window, attendance pool)
- status: not-proposed
- action: DEFER. Unique capability, but large and architectural; upstream will likely demand splitting into small pieces. Not a first candidate. Revisit after the small wins land.
- blocker: size/architecture; needs splitting plan.
- depends: design discussion with upstream.

### 0015 — UMA GTT expert store, -lme host-expert budget
- status: not-proposed
- action: SKIP for now. APU-specific (Strix Halo UMA). Relevant only if the project targets APUs. Revisit if APU becomes a target.
- blocker: APU target decision (Mikhail).

### 0016 — Server (prompt admission, KV admission, idle-slot parking, tool-text protection)
- status: not-proposed
- action: DEFER. Upstream server has service mode (#31489, v1.2.0) but not max-min fair-share admission or tool-text protection. These are server-policy features, not kernels. Propose as a design discussion first, not a code PR.
- blocker: design discussion with upstream maintainers.
- depends: maintainer input.

### 0017 — CLI/args surface, ENVIRONMENT.md / DIAGNOSTIC.md
- status: not-proposed
- action: SKIP. Fork-internal tooling/docs for options that do not exist in upstream. No upstream value.
- blocker: none (no action).

### 0018 — Load-time model scan, MTMD_MMAP
- status: not-proposed
- action: LOW PRIORITY. Niche (load-time scan, CPU multimodal-projector mmap). Propose only if a concrete upstream need is identified.
- blocker: needs an upstream use case.
- depends: none.

### 0019 — Two-lane prefill
- status: not-proposed
- action: CANDIDATE (medium). Second backend scheduler + interleaved prefill ubatches. Needs a bench showing a win and a design discussion (it changes the scheduler). Propose after the small wins land.
- blocker: needs bench + design discussion.
- depends: stand.

### 0300 — TEMP: -sm relaxed-tensor
- status: not-proposed (temporary by author definition)
- action: SKIP. Temporary block; removing it returns the tree to -sm tensor. Do not upstream a temporary flag.
- blocker: none (no action).

## Summary for the chat

- take first: #33992 (rebase), 0009 (diff then PR), 0013 (new PR, coordinate author), 0002 (verify RDNA3 pair first).
- split and bench: 0003, 0004, 0005, 0006, 0010 (one piece per PR, bench each).
- hold/defer: 0011 (diff first), 0014 (too big), 0016 (design first), 0019 (after small wins).
- skip: 0000, 0001, 0008 (bulk), 0012 (bulk), 0015 (APU only), 0017, 0300 (temp).
- low: 0007, 0018 (only with a concrete win/use case).

