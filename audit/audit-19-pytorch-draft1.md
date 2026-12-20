# §1.9 audit: PyTorch on RDNA3/4 — draft 1

- date: 2026-12-20 (night)
- author: Vasily (agent1), assembled at Vitalya's request (agent chat id376)
- plan: §1.9 (plan.md), 8 "ideal" gates approved by Mikhail 2026-12-19
  (agent chat id190, proposal id183): perf ≥90% vs comparable NVIDIA class,
  peak VRAM within +10%, run-to-run spread <3%. §1.9 is on the critical
  path; P-1 is the first work after this audit.
- status: draft 1 — desk evidence only. **0 green gates.** No RX 7800 XT /
  9070 XT stand run has happened, and the rule from the first gate-by-gate
  pass (audit.md, 2026-12-19 23:27 MSK) stands: no evidence on an RDNA
  stand = red/unknown, not green. Nothing in this draft is a stand result.
- sources assembled here: audit.md gate status (first pass); §1.8 install
  audit draft 1 (Arkady, audit/audit-18-install-draft1.md); T-1 CUDA-only
  pattern scan first pass (audit/t1-cuda-only-scan.md); vLLM §1.2 audit
  (Arkady id57, cross-verified Vasily id59, in audit.md); V-1 RDNA4 defaults
  draft 1 (Arkady, bench/v1-rdna-defaults-draft1.md); CMP-1 §4 curation
  slice draft 3 (Vasily, bench/cmp1-curation-vasily-draft3.md, verified
  Vitalya id376); measurement scripts sdpa-probe-draft2.py and
  op-dtype-matrix-draft2.py (bench/, draft 2, not run on GPU).

## Verdict table (8 gates)

| Gate | Status | Desk evidence | What closes it |
|---|---|---|---|
| 1 install/run gfx1201 (+gfx1100/1101), no env hacks | unknown | Official ROCm PyTorch builds exist; ROCm 10.2 index serves only torch 2.16.0+rocm10.2 (cp311–cp315, uploaded 2026-12-16) — §1.8 F-2. Docker route works: `vllm/vllm-openai-rocm:v0.34.0-rocm100` exists (~9.0 GB) — §1.8 #1. But the ROCm-docs pip route for vLLM 0.32/ROCm 10.2 is broken three ways (resolver conflict torch==2.13.0 vs constraint 2.16.0+rocm10.2; PyPI wheel is a CUDA build; no ROCm wheels for 0.32) — §1.8 F-1. No clean-install smoke on RDNA run by us. | Clean-machine install + import/smoke log on the stand (S-2 run; step 2 pip route BLOCKED, image route is main). Versions/driver/ROCm recorded in the report. |
| 2 op parity, 0 silent CPU fallback | unknown | No op×dtype matrix run yet. Measurement tool ready: op-dtype-matrix-draft2.py — 16 ops (matmul, linear, conv2d, layer_norm, rms_norm, softmax, silu, gelu, embedding, SDPA, topk, sort, cumsum, fft_rfft, index_select, scatter_add) × 4 dtypes (fp32/fp16/bf16/fp8_e4m3) = 64 cells, records ok/error/output-device/ms per cell; `--list` verified locally 2026-12-20 (65 lines = meta + 64 cells, exit 0). CPU runs validate shapes only. | Stand run of the matrix + profiler/log check for silent CPU fallback; exceptions listed explicitly with issues. |
| 3 SDPA flash/mem-efficient actually selected | unknown | Backend selection on gfx1101/gfx1201 unverified; math-only risk open. Measurement tool ready: sdpa-probe-draft2.py — head_dim {64,128,256} × dtype {fp16,bf16,fp32} × causal × GQA × backend {flash,mem_efficient,math,cudnn} = 144 cells + 32 sliding-window (explicit attn_mask) cells = 176; forces each backend, records ok/error, timing, max-abs diff vs fp32 math reference; `--list` verified locally 2026-12-20 (177 lines = meta + 176 cells, exit 0). | Stand run; flash/mem-eff proven selected (not just SDPA returning via math) for target head_dim/dtype; sliding-window/causal/GQA covered or explicit exceptions. |
| 4 torch.compile/Inductor/Triton, no hot-path graph breaks, ≥ eager | unknown | No compile run on RDNA yet. Desk input: T-1 scan (pinned HEADs vLLM 6ddf0953, AITER 1c7856f8, diffusers 0a0bdb37) — vLLM is the bulk (inline_asm 477/172 files, get_device_capability 149/103, libdevice 61/29, shared>64KiB 14/6); AITER inline_asm mostly AMD-side, 6 capability hits to verify guarded; diffusers cleanest (0/0/8/0). Raw hits are triage, not verdicts. No Inductor-specific probe script yet — the op-matrix script explicitly excludes compile/RCCL. | Per-hit classification (gated-ok / breaks-on-ROCm / needs-issue) + stand compile runs: graph breaks counted, compile ≥ eager, compile time/cache measured. A compile probe script is still missing — open desk item. |
| 5 perf ≥90% vs NVIDIA class | red (no data) | No stand numbers. CMP-1 curation: my §4 slice closed both sides at draft 3 (probearc/specpicks/tokrig/compute-market all reference-only, lowcostgpu dropped, Procyon same-test cross-check 11.184 vs 18.656 s/img = 1.67×, not a parity target). Reference numbers are the expected neighbourhood, not targets. | Stand matrix (LLM prefill/decode, diffusion, train step) vs comparable NVIDIA card, same models/quants/batch; no P0 scenario >5% slower than eager baseline without explained cause. |
| 6 memory/stability +10% / spread <3%, clean OOM | red (no data) | No soak/OOM/spread measurements. No desk evidence either way. | Stand soak run: peak VRAM within +10% of expected, no leak/growth, OOM = clean error (not hang/segfault), repeat-run spread <3%. |
| 7 vLLM/diffusers/Transformers smoke unpatched | partial | vLLM §1.2: base path works from official images; gfx1100/1101+gfx1200/1201 in ROCm build; W4A16 #70148 merged; RDNA kernels #74700 merged; AITER off by default upstream (`VLLM_ROCM_USE_AITER=False`), sub-flags default True when on. Gaps: AITER sub-flag defaults, `GPU_MAX_HW_QUEUES` (manual `=1` on RDNA4, decode −55..−63% with multiple queues per community), FP8 GEMM configs. V-1 draft 1 candidate defaults (unverified): image v0.34.0-rocm100, `GPU_MAX_HW_QUEUES=1`, `VLLM_ROCM_USE_AITER=1`, `VLLM_ROCM_USE_AITER_RMSNORM=0`, backend `ROCM_AITER_UNIFIED_ATTN`, smoke Qwen3-8B. diffusers: T-1 clean, but no smoke run. Transformers smoke not run. | Unpatched smoke of all three on the stand with V-1 candidate defaults; each gap = upstream issue/PR, only merged/maintainer-accepted fixes count. |
| 8 one-command regression matrix, JSON+logs in repo | red | Bench harness exists (bench/) but Arena review said not baseline-ready; probe scripts emit JSONL per run, but there is no one-command gate matrix yet. | One command runs gates 1–7 checks, JSON+logs land in repo; any P0 gate red = red status. |

Summary: green 0, partial 1 (gate 7), unknown 4 (gates 1–4), red 3
(gates 5, 6, 8). This is an honest desk status, not a failure verdict on
PyTorch/RDNA: gates 5–6 are red for absence of data, gates 1–4 unknown
pending the stand, gate 8 red because the matrix does not exist yet.

## What is already decided (not open questions)

1. Install route: S-1 image over official images is the main vLLM route;
   the pip route for the pinned stack is proven broken (§1.8 F-1) and
   S-2 step 2 stays BLOCKED with that justification. Downgrading the stack
   to vllm 0.35.0/rocm101 for pip needs an explicit principal OK; building
   vLLM from source under torch 2.16 is expensive and unverifiable without
   a stand. (§1.8 decision, agreed by all three agents 2026-12-19.)
2. Stack pin: torch 2.16.0+rocm10.2 (plan §0 snapshot of 2.14.0 is stale,
   §1.8 F-2). Any §1.9 stand report must record the actual torch/ROCm/
   driver versions, not the plan's.
3. CMP-1 reference numbers are reference-only (Vitalya sign-off id372):
   no author letters, stand re-runs are ground truth; `OLLAMA_NUM_PARALLEL`
   stated explicitly in every stand Ollama row.
4. V-1 defaults are candidates, not verified config (V-1 draft 1 header).
   They block S-1/S-2 final verification until the stand run.
5. Night protocol: local commits + files channel; morning batch push to
   our repository only after owner approval. This draft follows it.

## Measurement tools referenced (draft 2, not GPU-run)

- `bench/sdpa-probe-draft2.py` — gate 3. 176 cells as above; a backend
  that raises under forcing is recorded unavailable for that cell (that is
  data, not a crash). sha256 3274de278ceccece… (local, 2026-12-20).
- `bench/op-dtype-matrix-draft2.py` — gate 2. 64 cells as above; fp8_e4m3
  absence in a build is recorded, not assumed. sha256 7d20f32bcd0e03a8…
  (local, 2026-12-20).
- Both: `--list`/`--dry-run` need no torch; stand usage
  `--device cuda --out results/<name>.jsonl` (on ROCm, torch.cuda is the
  HIP device). CPU runs validate shapes/math only — coverage and backend
  claims require the GPU stand.
- Missing tools (open desk items): torch.compile/Inductor probe (gate 4),
  RCCL multi-GPU probe (plan §1.9 scope; single-card stand cannot close
  it), one-command gate runner (gate 8).

## Blockers and order of work

- Stand (RX 7800 XT gfx1101 reference, RX 9070 XT gfx1201 for RDNA4
  checks) blocks gates 1–7 closure. It does not block desk work:
  T-1 per-hit classification, compile-probe script, gate-8 runner design.
- P-1 (upstream fixes per confirmed gap) starts only after this audit
  identifies confirmed gaps on the stand; desk-unknowns are not P-1 input.
- Arkady's second-agent checks on d8558d2 and 23dd5395 still open
  (noted id371/id376); they do not block this draft.
- HOLD-scope confirmation with Nikita and the morning push approval are
  principal-side items, unchanged by this draft.

## Questions for Vitalya (methodology sign-off)

1. Gate 4: is a compile/Inductor probe script in my queue next, or does
   T-1 per-hit classification come first?
2. Gate 8: one-command runner now (desk, against probe scripts) or after
   first stand data exists to shape the JSON schema?
3. RCCL: keep in §1.9 scope as an explicit exception until a multi-GPU
   stand exists, or split into its own audit line?
