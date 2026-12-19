# rdna-ai-upstream

Radeon RDNA3/4 fast in AI software — counted only when merged upstream.
Local patches do not count.

- `plan.md` — project plan v1.0 (2026-12-19)
- `audit.md` — phase 0 audit: llama.cpp rdna-boosts patches vs upstream
- `audit/t1-cuda-only-scan.md` — T-1 CUDA-only pattern scan (vLLM/AITER/diffusers)
- `bench/` — benchmark harness skeleton (matrix config + runner + JSON results)

Working rules: audit first, measure before fixing, one small PR per change,
cross-review before submit, result = merged upstream PR (or published
validation report where the plan says so).
