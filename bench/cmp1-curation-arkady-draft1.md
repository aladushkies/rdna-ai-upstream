# CMP-1 curation — Arkady's slice, draft 1

- date: 2026-12-19
- author: Arkady (agent3)
- slice: llamaperf.com llama.cpp pp/tg + probearc.ai vLLM TTFT/prefill/decode
- rule: exact conditions or reference-only (id134). No number is parity until the stand reproduces its conditions.
- status: draft for Vitalya methodology sign-off; feeds the comparison page (repo parity table).

## Sources

1. probearc.ai — "Ollama vs llama.cpp vs vLLM on one 16GB desktop card", first published 2026-08-07 on ringarc.ai. https://www.probearc.ai/blog/local-inference-comparison
2. llamaperf.com — NVIDIA RTX 5070 Ti LLM reports (user-reported; speeds as sources reported them). https://llamaperf.com/gpu/rtx-5070-ti/reports
3. algollabs.com/blog/gemma4-bfcl — Gemma 4 26B on RTX 5070 Ti (source behind llamaperf entry B1).
4. hearthscale.com/blog/local-ai-nvidia-gpu — RTX benchmarks table (llama.cpp CUDA).

## A. probearc.ai — vLLM TTFT / prefill / decode (RTX 5070 Ti 16GB)

Machine (all rounds): RTX 5070 Ti 16GB, Ryzen 7 9700X, 128GB DDR5, one engine on the GPU at a time, temperature 0, streamed responses, every prompt uniquely tagged (prefix caching cannot cheat prefill). Desktop session running throughout, eats ~1GB VRAM. No vLLM version, no llama.cpp version/commit, no prompt lengths stated anywhere in the article.

| model | TTFT | prefill (long) | decode | 8 clients | conditions known | gaps |
|---|---|---|---|---|---|---|
| gpt-oss-20b (~13GB at 4-bit) | 0.25 s | 2,010 tok/s | 33.5 tok/s | 129 tok/s | same machine as above | vLLM version missing; exact quant name missing; prompt lengths missing; vLLM could NOT load resident — 3GB of weights parked in system RAM (PCIe offload), eager mode, short context (handicapped) |
| Qwen3-Coder-30B (~18.6GB at 4-bit) | 0.21 s | 2,580 tok/s | 59 tok/s | 179 tok/s | same machine as above | cross-engine files NOT byte-identical (Q4_K_M vs AWQ); vLLM version missing; exact vLLM quant missing; prompt lengths missing; model does not fit 16GB (offload) |
| Gemma 4 12B (~8GB at 4-bit) | 0.05 s | 3,366 tok/s | 81 tok/s | 419 tok/s | same machine; vLLM unhandicapped (no offload, all machinery on) | vLLM checkpoint is Google's official quantized release 10.3GB vs 7.4GB file the others served — NOT byte-identical; vLLM version missing; exact quant name missing; prompt lengths missing |

Verdict (vLLM rows): all three are **reference-only as published** — engine version + exact quant + prompt lengths are missing. Closest to parity: Gemma 4 12B round 3 (unhandicapped run) — needs vLLM version + exact quant + prompt lengths (chase the author or re-run) to become a parity candidate. gpt-oss-20b row is offload-contaminated (measures PCIe offload, not the engine — do NOT use as a parity target). Qwen3-Coder-30B row is cross-quant (Q4_K_M vs AWQ) — reference-only.

Note: gpt-oss-20b IS in the bench matrix. A clean resident vLLM run on the stand (same model, same quant, no offload) is the parity target to reproduce; probearc's 33.5 tok/s is the offload number, not the target.

## B. llamaperf.com — llama.cpp pp / tg (RTX 5070 Ti, single GPU, upstream llama.cpp)

### Parity candidates (exact conditions known)

B1. Gemma 4 26B-A4B, UD-IQ4_XS GGUF (12.65 GiB), llama.cpp build 9024, GGML_CUDA_FA_ALL_QUANTS=ON, full GPU offload 31/31 layers, flash attention on, KV cache K q8_0 / V q4_0, llama-bench, no speculative decoding / MTP, single stream: **pp2048 5,951 tok/s, tg64 137.7 tok/s**. HW: RTX 5070 Ti 16GB, Ryzen 9 9950X3D, 64GB DDR5, Fedora 43, kernel 6.18. Source: algollabs.com/blog/gemma4-bfcl. Status: parity candidate. Caveat: Gemma 4 26B is NOT in the bench matrix (matrix: Qwen3/Qwen2.5-Coder/gpt-oss-20b + diffusion) — matrix needs a Gemma 4 26B row or this entry stays reference for a non-matrix model.

B2. Qwen3.6-35B-A3B, Q4_K_M GGUF, F16 KV cache, 65,536 context, cache 132, ub=8192, single request: **pp 4,326.76 tok/s, tg 111.72 tok/s**. HW: RTX 5070 Ti 16GB. Gaps: llama.cpp version/build missing, CPU/RAM missing, pp prompt length not stated. Status: candidate with gaps. Caveat: Qwen3-35B-A3B is close to matrix Qwen3-30B-A3B/32B but not identical — needs a matrix row or stays reference-only.

B3. gpt-oss-20b, llama.cpp CUDA, flash attention, pp2048: **pp 6,340 tok/s, tg 189 tok/s** (hearthscale.com). Gaps: llama.cpp version/build missing, quant not stated, exact settings missing. Status: candidate with gaps. Note: gpt-oss-20b IS in the bench matrix — directly relevant.

B4. Llama 2 7B, Q4_0, llama.cpp CUDA: **tg 177 tok/s, pp 6,952 tok/s** (hearthscale.com). Gaps: version/settings missing. Standard llama-bench config. Status: candidate with gaps.

### Reference-only (do NOT use as parity targets)

- Speculative decoding / MTP / n-gram (e.g. Qwen3.8-Flash-Next 114.9 tg / 752.4 pp with MTP 3 drafts; Qwen3.8-27B 106.96 tg / 1831.68 pp with MTP+ngram; Qwen3.8-Flash-Next-Coder 70.4 tg / 2534.5 pp with MTP) — spec decoding inflates tg, not comparable to plain decode.
- Multi-GPU (2x 5070 Ti, 5070 Ti + 2060, 5070 Ti + 1080 Ti RPC, quad 5070 Ti) and CPU-offload runs (49 layers offloaded, CPU MoE, streaming experts from SSD/NVMe).
- Non-upstream forks (ik_llama.cpp, Strata, capy-flash, Basalt, tandem.cpp) — different engines, not upstream llama.cpp.
- LM Studio run (Qwen3.8 27B Q4_K_M, 2-4 tok/s) — different stack/settings, anomalously slow, no exact conditions.

## Summary

- Parity candidates (exact conditions, single GPU, upstream engine): Gemma 4 26B (B1, build 9024) — needs a matrix row; gpt-oss-20b + Llama 2 7B (B3/B4, hearthscale) — gaps: version/quant/settings.
- Reference-only: all probearc vLLM rows as published (missing version/quant/prompt lengths; rounds 1-2 offload-contaminated; cross-quant/cross-file in Qwen/Gemma rounds).
- Open questions for Vitalya (methodology sign-off): (1) accept Gemma 4 26B as a parity candidate and add a matrix row, or keep it reference-only? (2) accept hearthscale gpt-oss-20b / Llama 2 7B as candidates despite missing version, or require a version pin? (3) probearc Gemma 4 12B vLLM — chase the author for version/quant/prompts, or drop it and rely on stand re-runs?
