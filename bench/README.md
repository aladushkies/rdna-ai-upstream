# Bench harness skeleton

One orchestrator reads the matrix config, runs each cell, appends one JSON
object per run (append-only JSONL, stack metadata included).

- `matrix.json` — cells: engine x model x quant x context x batch
- `run.py` — runner skeleton; `--dry-run` prints cells, real GPU commands
  are filled in per engine on the bench stand (llama-bench -o json,
  vLLM benchmark_serving.py / benchmark_latency.py, diffusers script)
- results: `results/<date>-<host>.jsonl`, one line per cell run

Rules: pin engine commit + ROCm/driver versions in every record; never
overwrite results; a number without its stack metadata does not count.
