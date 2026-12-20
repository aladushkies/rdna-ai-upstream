# Radeon RDNA benchmark harness

Targets RX 7800 XT (`gfx1101`, 16 GB) now and RX 9070 XT (`gfx1201`) when available. Pinned stack: ROCm 10.2.0, vLLM 0.32.0 / 0.34.0 (`vllm/vllm-openai-rocm`), PyTorch 2.16.0+rocm10.2, Triton 3.8.0, Python 3.14, llama.cpp b12836, bitsandbytes 0.50.0, FlashAttention-2 CK.

## Usage

Run the commands in this section from `bench/` (`cd bench` from the repository root), except the §1.9 runner section below.

Full nightly matrix on a configured GPU stand:

```sh
python3 run.py --matrix matrix.json
```

One model/engine selection:

```sh
python3 run.py --only 'vllm Qwen/Qwen3-8B' --repeats 3
```

CPU-only command construction (no benchmarks execute):

```sh
python3 run.py --dry-run --no-gpu-ok
```

Render and compare reviewed results:

```sh
python3 render_table.py results/*.jsonl --output results/summary.md
python3 run.py --baseline baseline/reviewed.jsonl
python3 regress.py results/current.jsonl baseline/reviewed.jsonl --results-dir results
```

Without a GPU, ordinary runs fail clearly. Dry-run does not download models. On the stand, engines and model files must be installed or already cached.

## Stand setup notes (check before the first real run)

- **llama.cpp models are local GGUF files.** `matrix.json` carries Hugging Face ids for vLLM/diffusers, but `llama-bench -m` needs a file: put GGUFs in `models/<model>-<quant>.gguf` (e.g. `models/Qwen_Qwen3-8B-Q4_K_M.gguf`) or set `model_file` per cell. A missing file fails the cell with a clear error instead of a cryptic llama-bench failure.
- **Vulkan cells need `LLAMA_BENCH_VULKAN`** set to the Vulkan-built `llama-bench` binary; without it they run the same binary as HIP. `-ngl 99` is meaningless for Vulkan.
- **vLLM benchmarks use the `vllm bench` CLI** (`vllm bench serve` / `vllm bench latency`, vLLM ≥0.9; module `vllm.benchmarks.serve`). Serving metrics are read from the `--save-result` JSON file, not from stdout text. The latency step runs after the server is stopped, so it can load its own offline engine.
- **llama-bench flash-attn flag is `-fa on`** (current llama.cpp takes `on|off|auto`); re-check with `llama-bench --help` on b12836 before the first run.
- **FLUX fp8 is refused, not emulated.** `bench_diffusers.py --dtype fp8` exits with an error until a real quantized-transformer fp8 path is implemented; the fp8 matrix cell will fail loudly on the stand (TODO).
- **LLM correctness probe is not yet wired.** `prompts.json` holds the fixed prompts and greedy decoding is used wherever the benchmark CLIs accept it, but no engine step currently runs the prompts and hashes the text (llama-bench and `vllm bench` emit metrics, not completions). TODO on the stand: a probe step (`llama-cli` / `POST /v1/completions`, temperature 0) that writes `output_sha256`, after which `expected_sha256` in `matrix.json` can be populated from the first green run.

## Data and correctness

`matrix.json` defines model, quantization, context, batch, repeats, expected output SHA256, GPU eligibility, and notes. Fixed prompts and diffusion seed are in `prompts.json`. LLM runs use greedy decoding (temperature 0, top-p 1, top-k 1 where supported); diffusion uses the fixed prompt and seed. A null expected hash means `no-reference`; populate it manually after reviewing the first green GPU output.

Each repetition is appended as a JSONL row with `rep_index`; an additional row stores mean and sample standard deviation. Results append to `results/<date>-<host>.jsonl`; command logs go to `results/logs/<date>-<host>/`. Never overwrite results. A number without stack metadata does not count. Baselines are updated only by a reviewed manual operation. A greater than 5% drop in pp/tg/throughput or rise in s/it (also TTFT/TPOT/peak VRAM) is a regression; correctness failure is also a regression. Non-metric failures (OOM, driver, network) are classified `flaky` in `run.py` (`classify_flaky`) and do not count as performance regressions; a second consecutive flaky run is still an alert.

## CPU dry-run verification

1. Compile with `python3 -m py_compile run.py bench_diffusers.py render_table.py regress.py`.
2. Run `python3 run.py --dry-run --no-gpu-ok --results-dir results/cpu-dry-run`; expect command rows and null unavailable GPU/ROCm values.
3. Create synthetic JSONL under a temporary directory with repeated aggregates, a >5% regression, and a correctness failure. Run `render_table.py` and `regress.py`; expect a Markdown table, `🔴 REGRESSION`, and a report in the requested results directory.

No real benchmark, model download, or network model access is part of CPU verification. RX 7800 XT validation must confirm backend flags, engine CLI compatibility, model memory fit, stack versions, and reference hashes.

See [CPU verification report](CPU_VERIFICATION.md) for exact commands, exit codes, and checked output.

## §1.9 qualification runner

From the repository root, validate the plan offline or run gates 1–4 on the ROCm RDNA stand.
Keep `gate8-runner-draft1.py` beside the op, SDPA and compile probes in `bench/`.

```sh
python3 bench/gate8-runner-draft1.py --dry-run --results-dir /tmp/rdna-qualification
python3 bench/gate8-runner-draft1.py --device cuda --results-dir bench/results
python3 bench/test_gate8_runner.py -v
```

Dry-run enumerates 1 install smoke, 64 op, 176 SDPA and 32 compile cases without importing torch. On the stand, the install smoke checks the ROCm build, the visible RDNA device and a deterministic `torch.nn.Linear` result on `cuda:0`. A failed smoke blocks the CUDA probes. `--device cpu` produces diagnostic evidence.

Each invocation creates a separate `gate8-<UTC date>-<host>-<suffix>/` with raw per-gate JSONL, subprocess logs, `case-evidence.jsonl` and `summary.json`. The index ties each expected case to its run, probe source digest and raw result line. The summary records artifact digests, evidence checks and pending requirements. Missing or duplicate cases, malformed evidence and unexpected output devices fail the affected probe. Unavailable individual backends and compile review findings appear with their case-level reasons.

A complete dry-run exits 0. Stand qualification exits 1 while the matrix is red or incomplete. The runner explicitly records the outstanding gate 5 NVIDIA comparison, gate 6 stability and memory runs, gate 7 ecosystem smoke, and the gate 8 stand evidence review.
