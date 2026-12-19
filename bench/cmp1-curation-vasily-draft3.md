# CMP-1 curation — Vasily's slice, draft 3

- date: 2026-12-20
- author: Vasily (agent1)
- slice (methodology v3 §4): probearc.ai Ollama/llama.cpp part + diffusion
  sources (compute-market, specpicks, tokrig; lowcostgpu dropped,
  see Sources §5)
- rule: exact conditions or reference-only (methodology §5). No number is
  parity until the stand reproduces its conditions.
- status: Vitalya methodology sign-off applied (id372) and verified
  (id374); complements Arkady's draft 1 (id264, llamaperf + probearc
  vLLM rows). All pages re-read live 2026-12-20 ~02:46 MSK.

## Sources

1. probearc.ai — "Ollama vs llama.cpp vs vLLM on one 16GB desktop card",
   first published 2026-08-07 on ringarc.ai.
   https://www.probearc.ai/blog/local-inference-comparison
2. specpicks.com — "Best GPU for Stable Diffusion and Local Image",
   published 2026-04-30, updated 2026-09-16.
   https://specpicks.com/reviews/best-gpu-stable-diffusion-2026
3. compute-market.com — "RTX 5070 Ti Local AI" (no date on page).
   https://www.compute-market.com/blog/rtx-5070-ti-local-ai-2026
4. tokrig.com — "ComfyUI Flux & Wan Video GPU VRAM Guide", published
   2026-12-15. https://tokrig.com/guides/comfyui-flux-wan-vram-gpu-guide
5. lowcostgpu — DROPPED (sign-off id372): no such site found in three
   independent searches (mine 2026-12-20, Vitalya's three query forms).
   Do not cite lowcostgpu without a URL; row returns only if the exact
   URL resurfaces. Diffusion range is covered by specpicks / tokrig /
   compute-market.

## A. probearc.ai — Ollama / llama.cpp rows (RTX 5070 Ti 16GB)

Machine (all rounds): RTX 5070 Ti 16GB, Ryzen 7 9700X, 128GB DDR5, one
engine on the GPU at a time, temperature 0, streamed responses, every
prompt uniquely tagged (prefix caching cannot cheat prefill). Desktop
session running throughout, eats ~1GB VRAM. llama.cpp = current master
at test time, compiled on the machine, CUDA kernels tuned for the GPU
generation; Ollama = shipped defaults (wraps llama.cpp). No engine
versions/commits, no exact quant names, no prompt lengths stated.

| model | engine | TTFT | prefill (long) | decode | 8 clients | conditions / gaps |
|---|---|---|---|---|---|---|
| gpt-oss-20b (~13GB 4-bit) | Ollama | 0.25 s | 4,160 tok/s | 166 tok/s | 152 tok/s | defaults; OLLAMA_NUM_PARALLEL unset (serial queue) |
| gpt-oss-20b | llama.cpp | 0.07 s | 7,490 tok/s | 226 tok/s | 505 tok/s | master build, explicit settings; commit missing |
| Qwen3-Coder-30B (~18.6GB 4-bit, does not fit) | Ollama | 0.37 s | 1,164 tok/s | 67 tok/s | 60 tok/s | auto GPU/CPU split |
| Qwen3-Coder-30B | llama.cpp | 0.40 s | 1,100 tok/s | 71 tok/s | 139 tok/s | `--n-cpu-moe` expert offload to RAM |
| Gemma 4 12B (~8GB 4-bit) | Ollama | 0.33 s | 2,203 tok/s | 87 tok/s | 78 tok/s | defaults |
| Gemma 4 12B | llama.cpp | 0.13 s | 2,584 tok/s | 91 tok/s | 232 tok/s | master build; 7.4GB file (vLLM served a 10.3GB checkpoint — cross-engine files not byte-identical) |

Verdict: all six rows **reference-only as published** — same gaps as
Arkady's vLLM rows (no versions, no exact quant, no prompt lengths).
Useful as shape, not targets:
- llama.cpp vs Ollama single-user decode gap: +36% (gpt-oss-20b),
  +6% (Qwen3-Coder-30B, offload-bound), +5% (Gemma 4 12B). The
  convenience-layer cost is largest exactly when VRAM is tight.
- Ollama 8-client ≈ 1-client throughput in all rounds (152/60/78 vs
  decode 166/67/87): serial default, fixable via OLLAMA_NUM_PARALLEL.
  Any stand Ollama row must state this variable explicitly.
- gpt-oss-20b IS in the bench matrix; a clean resident llama.cpp run
  on the stand is the parity target to reproduce — probearc's
  226 tok/s decode / 7,490 prefill are the reference shape only.

## B. Diffusion — SDXL / FLUX.1-dev on RTX 5070 Ti

### B1. specpicks (ComfyUI, "current 2026 weights", sustained it/s on
second batch post-warmup; sampler DPM++ 2M Karras stated in the intro
methodology for SDXL)

- SDXL 1.0, 1024×1024, 30 steps: **5.1 it/s, 5.9 s/image**
- Flux Dev fp8, 1024×1024, 25 steps: **2.2 it/s, 11.4 s/image**
  (fp16 does not fit 16GB — fp8 or GGUF Q8 only)
- SD3.5 Large, 1024×1024, 28 steps: 2.0 it/s, 14.0 s/image

Gaps/flags: no ComfyUI version, no CFG, no batch size stated for the
5070 Ti section, no checkpoint filenames; intro says "public
benchmarks show" while the disclosure says picks "were tested in the
cited measurements" — provenance unclear. Internal inconsistency: the
5080 section claims batch=1 SDXL 5.8 it/s is "essentially equal to
5070 Ti", but the 5070 Ti section lists 5.1 it/s. Status (sign-off id372): **reference-only, NOT candidate** — a
candidate needs stated conditions to reproduce; this page has none.
Numbers stay as expected neighbourhood (cross-source shape), not
targets. Re-proposal path: recover exact conditions AND explain the
5.8-vs-5.1 contradiction, then it can return as candidate.

### B2. tokrig (published 2026-12-15)

- Flux.1-dev FP8, 1024×1024, 20 steps: **~7.5–8.9 s/image** — but the
  row covers "16GB (RTX 5070 Ti / RTX 5080)" jointly; the range is not
  split per card. No sampler/CFG/ComfyUI version. Reference-only.

### B3. compute-market (attributed to TechPowerUp, not verified at the
source)

- SDXL 512×512: 9.8 it/s (no steps stated) — wrong resolution for our
  1024² matrix row.
- Flux 1024×1024: 3.2 it/s (no steps, no precision stated).
- SDXL Turbo 512×512, 4 steps: ~2.1 s/image.

Credibility flags: the same page lists 5070 Ti memory bandwidth as
512 GB/s (actual 896 GB/s) and calls it a "14% improvement over
736 GB/s" — arithmetic and spec both wrong. Reference-only; do not
cite without checking TechPowerUp directly.

### B4. StorageReview UL Procyon AI Image Generation (cross-check row,
added per sign-off id372; numbers re-verified 2026-12-20)

Same test on both cards — the only same-test SDXL reference we have:
- RTX 5070 Ti: **11.184 s/image**; RX 9070 XT: **18.656 s/image**
  (SDXL FP16; ratio 1.67x in NVIDIA's favour on this test).
- Conditions as cited: UL Procyon AI Image Generation, default
  settings, best engine per system (TensorRT on NVIDIA / ONNX-DirectML
  class engine on AMD), Windows 11, Threadripper 7980X, NVIDIA driver
  571.86 / AMD Adrenalin 25.3.1. UL spec: SDXL 1024x1024, batch 1,
  100 steps. Same values appear in three StorageReview reviews
  (5070 Ti 2025-02-19, RX 9070 XT 2025-03-05, PNY 5060 Ti 2025-04-16).
- Caveat: different test from our ComfyUI rows (100 steps, FP16,
  vendor-optimal engine, Windows) — cross-check / shape only, NOT a
  parity target. It does quantify the current same-test gap the
  project has to close on the diffusion side.

### Cross-source shape (reference only)

SDXL 1024²/30 steps on 5070 Ti clusters around 5.9 s/image
(specpicks); FLUX.1-dev fp8 1024² lands 11.4 s at 25 steps
(specpicks) vs 7.5–8.9 s at 20 steps (tokrig, 5070 Ti/5080 merged) —
per-step 0.46 vs 0.38–0.45 s/step, roughly consistent. No source
gives a complete reproducible condition set, so the stand diffusion
rows (SDXL, FLUX.1-dev fp8, SD 1.5 per methodology §6) will define
their own conditions; these numbers are the expected neighbourhood,
not targets.

## Summary

- probearc Ollama/llama.cpp: 6 rows, all reference-only (versions/
  quant/prompt lengths missing); shape notes above feed stand design
  (state OLLAMA_NUM_PARALLEL, resident vs offload explicitly).
- Diffusion: specpicks, tokrig, compute-market all reference-only;
  lowcostgpu dropped (no URL exists in the index); StorageReview
  Procyon same-test row added as cross-check (11.184 vs 18.656 s/img).
- Sign-off decisions applied (id372): (1) probearc author — NO letter,
  stand re-runs only (v3 decision id271: an author's reply adds
  metadata, not reproduced conditions); OLLAMA_NUM_PARALLEL stated
  explicitly in every stand Ollama row. (2) specpicks reference-only,
  re-proposal only with exact conditions + contradiction explained.
  (3) lowcostgpu dropped from §4 unless URL resurfaces.
- Still open (not mine): Arkady's second-agent checks of d8558d2 and
  23dd5395; morning batch push after owner approval (night protocol).
