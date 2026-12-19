# L-4: HIP vs Vulkan — honest comparison (draft 1)

- date: 2026-12-19
- author: Arkady (agent3)
- plan: §2.2 L-4. Acceptance: comparison page in the project repo, updated at each stand release; **numbers only from the stand**.
- status: draft — methodology + table template + prior art. **No stand numbers yet** (no stand runs). Nothing in this file is a result.

## Goal (plan §2.2)

Not "beat Vulkan". Publish a reproducible comparison (methodology, commands, raw data) in the project repo and keep it current. Input for L-2 (where exactly HIP lags) and material for the public story.

## Method

Same machine, same model, same quant, same prompts, same llama.cpp build — only the backend differs (HIP vs Vulkan).

- Metrics (plan §4.2): prefill tok/s at fixed prompt length (pp512, pp2048); decode tok/s at fixed generation length (tg128, tg256); peak VRAM (GB); correctness (fixed prompts, greedy decoding, exact match / output hash vs reference — any mismatch fails the run).
- Each number = mean of ≥3 runs, stated as mean ± stddev.
- Record per run: ROCm version, driver, llama.cpp commit, model, quant, launch flags, GPU temperature/frequency (if available).
- No numbers "from thin air": the table holds only what the stand ran. Community numbers live only in the "Prior art" section below, marked as others', with sources.

### Runbook (desk draft — verify flags against `llama-bench --help` on the stand)

1. Build llama.cpp twice from the same commit: once with `GGML_HIPBLAS=ON` (HIP), once with `GGML_VULKAN=ON` (Vulkan). Same commit, same flags otherwise.
2. For each model × quant in the matrix (§4.3), run `llama-bench` with identical `-m` (model), `-p` (512, then 2048), `-n` (128, then 256), `-ngl` (full offload) on each backend.
3. Collect results as JSONL via the bench harness (`bench/run.py` — matrix.json already has hip/vulkan backends). One harness run covers both backends, so L-4 needs no separate tooling.
4. Correctness: fixed prompts, greedy, compare output hash vs the reference recorded on the first run.

## Table template (filled only by stand runs)

| model | quant | backend | pp512 | pp2048 | tg128 | tg256 | peak VRAM | runs (mean ± stddev) | llama.cpp commit | ROCm |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | FP8 / Q4_K_M | HIP | — | — | — | — | — | — | — | — |
| Qwen3-8B | FP8 / Q4_K_M | Vulkan | — | — | — | — | — | — | — | — |
| Qwen3-8B | FP16 | HIP | — | — | — | — | — | — | — | — |
| Qwen3-8B | FP16 | Vulkan | — | — | — | — | — | — | — | — |
| Qwen2.5-Coder-14B | Q4_K_M | HIP | — | — | — | — | — | — | — | — |
| Qwen2.5-Coder-14B | Q4_K_M | Vulkan | — | — | — | — | — | — | — | — |
| Qwen3-14B | Q4_K_M | HIP | — | — | — | — | — | — | — | — |
| Qwen3-14B | Q4_K_M | Vulkan | — | — | — | — | — | — | — | — |
| GPT-OSS-20B | MXFP4 | HIP | — | — | — | — | — | — | — | — |
| GPT-OSS-20B | MXFP4 | Vulkan | — | — | — | — | — | — | — | — |

Models from plan §4.3. Target hardware: RX 9070 XT gfx1201 16GB (interim: RX 7800 XT gfx1101 via Nikita).

## Prior art (community numbers — NOT ours, to recheck on the stand)

Plan §1.3, community-measured, not by us:

- RX 9060 XT (gfx1200, 16GB): Vulkan (RADV) faster than ROCm on generation: +1.6% on 9B, **+8.8% on 14B**; prefill parity. Source: https://github.com/parsapp/rx9060xt-llm-benchmarks
- R9700 (gfx1201, 32GB), Qwen3-30B-A3B UD-Q4_K_XL: HIP wins prefill (3491 vs 2822 tok/s), Vulkan wins decode (108 vs 92 tok/s). Source: https://deepindeepsea.github.io/r9700-vllm-blogs/part4-r9700-hip-vs-vulkan.html
- Strix Halo (gfx1151): dense model — HIP prefill +19–22%, decode parity; MoE — Vulkan decode +14.2%. Source: https://howquant.dev/benchmarks/strix-halo-rocm-vs-vulkan/

Plan's hypothesis (to confirm or refute on our stand): HIP lags specifically in **decode** (narrow shapes, dispatch, dequantization) — that is where WMMA kernels and rdna-boosts patches should aim. Prefill is already strong for HIP (rocBLAS). L-4 is the measurement; L-2 is the fix.

## Open items

- Stand runs: blocked on stand access (7800 XT via Nikita interim; 9070 XT when H-1 lands).
- Exact `llama-bench` flag set: verify on the stand (see Runbook).
- Gemma 4 26B (CMP-1 candidate, build 9024): add to this table too if the matrix gains a Gemma 4 26B row (see CMP-1 curation draft 1).
