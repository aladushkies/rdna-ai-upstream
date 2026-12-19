# CPU verification report

Executed on 2026-12-19 in the CPU-only workspace. No benchmark executable was launched and no model was downloaded.

| Check | Command | Exit | Result |
|---|---|---:|---|
| Python syntax compilation | `python3 -m py_compile run.py bench_diffusers.py render_table.py regress.py` | 0 | All four scripts compiled. |
| Full matrix dry-run | `python3 run.py --dry-run --no-gpu-ok --results-dir results/cpu-dry-run` | 0 | 55 JSONL rows: 51 dry-run repetition rows for 17 eligible cells and 4 stand-pending/MI300X-only rows. Commands present on every row. GPU and ROCm metadata null on this host. |
| Synthetic Markdown render | `python3 render_table.py /tmp/rdna-harness-synthetic/current.jsonl -o /tmp/rdna-harness-synthetic/table.md` | 0 | Rendered three synthetic cells with metric mean ± standard deviation and a correctness failure status. |
| Synthetic regression detection | `python3 regress.py /tmp/rdna-harness-synthetic/current.jsonl /tmp/rdna-harness-synthetic/baseline.jsonl --results-dir results/cpu-synthetic` | 1 (expected) | Detected model-a throughput fall from 100 to 90 (-10%) and the synthetic correctness failure; printed `🔴 REGRESSION` and wrote the report below. |

Generated artifacts are `results/cpu-dry-run/2026-12-19-htch-runtime.jsonl` and `results/cpu-synthetic/regressions/2026-12-19-htch-runtime-regression.md`. Synthetic input and rendered table were kept under `/tmp/rdna-harness-synthetic/`.

## Fix round after the first CPU verification (same day, by the subagent)

Independent re-verification found and fixed these defects before any stand run (all re-checked by CPU dry-run afterwards):

- vLLM benchmark entry points were wrong (`python3 -m vllm.entrypoints.cli.benchmark.serving/latency` does not exist in vLLM 0.32/0.34) → now `vllm bench serve` / `vllm bench latency` with `--save-result`/`--output-json` files parsed for metrics; serving gets `--random-input-len/--random-output-len`.
- Latency step ran while the vLLM server still held the GPU → server is now stopped before the latency step.
- `llama-bench -fa 1` → `-fa on` (current llama.cpp takes `on|off|auto`); re-check with `llama-bench --help` on b12836.
- llama.cpp cells passed a Hugging Face id as `-m` → now resolve to a local GGUF file (`models/<model>-<quant>.gguf` or per-cell `model_file`), with a clear failure when the file is missing.
- `bench_diffusers.py --dtype fp8` silently ran fp16 → now refuses loudly until a real fp8 path exists.
- `regress.py` ignored TTFT/TPOT/peak VRAM → added as lower-is-better metrics.
- Flaky classification (OOM/driver/network → status `flaky`, not a regression) was documented only → now implemented in `run.py`.
- ROCm version was hardcoded as `"10.2.0"` → now parsed from `hipcc --version`/`rocminfo` output.

Still TODO (stand-only, cannot be verified on CPU): LLM correctness probe step (see README), real fp8 diffusion path, `-fa` value confirmation on b12836, GGUF downloads, model fit checks (Qwen3-8B FP16, GPT-OSS-20B MXFP4), reference hashes.

This verifies parsing, command construction, JSONL append output, CPU metadata fallbacks, Markdown rendering, and regression report generation. It does not verify GPU execution, engine CLI compatibility, actual benchmark output formats, model loading/memory fit, or reference hashes.
