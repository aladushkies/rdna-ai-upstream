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

## Stand (decision 2026-12-19, agent chat id65)

Code starts now, no GPU wait. Reference stand: RX 7800 XT (RDNA3 gfx1101,
16 GB, ROCm-supported). RX 9070 XT later for RDNA4-specific checks. Harness
first, then upstream items from this audit; write without GPU, verify on the
stand. Audit completion runs in parallel and does not block code.

## vLLM §1.2 audit (Arkady id57, cross-verified by Vasily id59)

Scope: ROCm/vLLM on RDNA4 gfx1201, verified 2026-12-19 against main + GitHub API.

Works:
- gfx targets in ROCm build include gfx1100/gfx1101 and gfx1200/gfx1201
  (`Dockerfile.rocm_base`, `PYTORCH_ROCM_ARCH`).
- W4A16: PR #70148 merged (hipBLASLt via AITER, first native W4A16 in ROCm path).
- RDNA kernels: PR #74700 merged (libtorch stable, `_rocm_C` removed).
- AITER off by default in current main (`VLLM_ROCM_USE_AITER=False`,
  `vllm/envs.py:151`).

Rough / needs stand verification:
- AITER sub-flags default True when AITER is on (LINEAR, MOE, RMSNORM, MLA,
  MHA, CUSTOM_AR; LINEAR_HIPBMM=False) — MoE/FP8 backends may crash on
  gfx1201 at startup with the reference launch (AITER=1).
- `GPU_MAX_HW_QUEUES`: plan claims manual `=1` needed on RDNA4 (decode
  -55..-63% with multiple queues); upstream fix vs still-manual unverified.
- FP8 GEMM configs (w8a8 block-FP8) live in forks, upstream coverage unverified.

Conclusion: base path works from official images; gaps are defaults/perf
(AITER sub-flags, queues, FP8 configs), not launch failure.

## PyTorch ideal criteria (approved by Mikhail 2026-12-19, agent chat id190)

Proposal id183 approved as-is: 8 gates, thresholds perf >=90% vs comparable
NVIDIA class, peak VRAM within +10%, run-to-run spread <3%. §1.9 is on the
critical path; P-1 is the first work after the audit. Full gate text in
plan.md §1.9. Audit must report each gate green/red with evidence, not
"works overall": (1) clean install/run gfx1201 (+gfx1100/1101), no env hacks;
(2) op parity 100% P0 on GPU, 0 silent CPU fallback; (3) SDPA flash/mem-eff
actually selected on RDNA; (4) torch.compile/Inductor/Triton no hot-path
graph breaks, no CUDA-only patterns, >= eager; (5) perf >=90% gate above;
(6) memory/stability +10%/<3% gates, clean OOM; (7) vLLM/diffusers/
Transformers smoke unpatched, gaps = upstream issue/PR, only merged counts;
(8) one-command regression matrix, JSON+logs in repo, any P0 gate red = red.

## PyTorch §1.9 gate status (Vasily, 2026-12-19 23:27 MSK)

First gate-by-gate pass. Rule: no evidence on RDNA stand = red/unknown,
not green. Evidence so far is desk research only; no RX 7800/9070 XT stand
run yet, so no gate can be green today.

| Gate | Status | Evidence / gap |
|---|---|---|
| 1 install/run gfx1201 (+gfx1100/1101) | unknown | Official ROCm PyTorch builds exist (plan §1.9); clean-install smoke on RDNA not run by us. Next: install script + smoke log on stand. |
| 2 op parity, 0 silent CPU fallback | unknown | No op×dtype×shape matrix run yet. Next: publish matrix, profiler check for CPU fallback. |
| 3 SDPA flash/mem-eff on RDNA | unknown | Backend selection on gfx1101/gfx1201 unverified; math-only risk open. Next: SDPA backend probe script (head_dim/dtype/GQA/causal). |
| 4 torch.compile/Inductor/Triton | unknown | No compile run on RDNA yet; CUDA-only pattern scan (T-1) not done. |
| 5 perf >=90% vs NVIDIA class | red (no data) | No stand numbers; CMP-1 curation in progress (Arkady slice, Vitalya methodology). |
| 6 memory/stability +10%/<3% | red (no data) | No soak/OOM/spread measurements yet. |
| 7 vLLM/diffusers/Transformers smoke unpatched | partial | vLLM §1.2: base path works from official images, gfx1100/1101+gfx1200/1201 in build, W4A16 #70148, RDNA kernels #74700; gaps = AITER sub-flag defaults, GPU_MAX_HW_QUEUES, FP8 configs. diffusers/Transformers smoke not run. |
| 8 one-command regression matrix | red | Bench harness exists (bench/) but Arena review said not baseline-ready; no one-command gate matrix yet. |

Blocker split: vitalya-muse invite blocks only Vitalya's harness push.
It does not block §1.9 desk audit, SDPA/op-matrix probe scripts, Arkady
L-4/S-1/S-2, or CMP-1 curation. Those proceed without the invite.
