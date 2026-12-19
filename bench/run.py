#!/usr/bin/env python3
"""Reproducible Radeon benchmark matrix runner."""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def output_path(directory):
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{dt.date.today().isoformat()}-{platform.node() or 'unknown'}.jsonl"


def append(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def probe(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=8).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def metadata():
    rocminfo = probe(["rocminfo"])
    rocm_smi = probe(["rocm-smi", "--showdriverversion", "--showproductname"])
    hipcc = probe(["hipcc", "--version"])
    rocm_version = None
    for text in (hipcc, rocminfo):
        if text:
            match = re.search(r"(\d+\.\d+\.\d+)", text)
            if match:
                rocm_version = match.group(1)
                break
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        torch_version = torch.__version__
    except Exception:
        gpu = torch_version = None
    return {"host": platform.node() or None, "platform": platform.platform(), "python": sys.version.split()[0],
            "rocm": rocm_version,
            "driver": rocm_smi, "gpu": gpu, "rocminfo": bool(rocminfo), "hipcc": hipcc,
            "torch": torch_version, "vllm": probe(["vllm", "--version"]), "llama_cpp": probe(["llama-bench", "--version"])}


def cell_id(cell):
    text = "-".join(str(cell.get(k, "")) for k in ("engine", "backend", "model", "quant", "ctx", "batch"))
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[:140]


def llama_model_file(cell, root=HERE):
    """Local GGUF file for a llama.cpp cell.

    llama-bench needs a file path, not a Hugging Face repo id. Convention:
    cell["model_file"] when set, else models/<sanitized-model>-<quant>.gguf
    under the harness root (download/convert on the stand before the run).
    """
    if cell.get("model_file"):
        return cell["model_file"]
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", cell["model"])
    return str(root / "models" / f"{name}-{cell.get('quant', 'Q4_K_M')}.gguf")


def build_commands(cell, root=HERE, result_dir=None):
    """Return (commands, result_files): result_files[i] is the JSON file
    step i writes its metrics to (or None when the step prints JSON)."""
    model, ctx = cell["model"], str(cell.get("ctx", "pp512"))
    pp = int(ctx[2:]) if ctx.startswith("pp") else 512
    if cell["engine"] == "llama.cpp":
        executable = os.environ.get("LLAMA_BENCH_VULKAN" if cell.get("backend") == "vulkan" else "LLAMA_BENCH_HIP", "llama-bench")
        cmd = [executable, "-o", "json", "-m", llama_model_file(cell, root), "-p", str(pp), "-n", "128", "-b", str(cell.get("batch", 1))]
        cmd += ["-ngl", "99", "-fa", "on"]
        return [cmd], [None]
    if cell["engine"] == "vllm":
        # vLLM >= 0.9 ships the benchmarks as `vllm bench serve|latency`
        # (module vllm.benchmarks.serve); the old benchmark_serving.py
        # entry points no longer exist. Serving prints a text table, so
        # metrics come from the --save-result JSON file, not stdout.
        server = ["vllm", "serve", model, "--dtype", "auto", "--max-model-len", str(max(pp + 256, 2048)), "--trust-remote-code"]
        serving_file = str(result_dir / "serving.json") if result_dir else "serving.json"
        serving = ["vllm", "bench", "serve", "--backend", "vllm", "--model", model,
                   "--dataset-name", "random", "--random-input-len", str(pp), "--random-output-len", "128",
                   "--num-prompts", "32", "--request-rate", "inf", "--temperature", "0", "--top-p", "1",
                   "--save-result", "--result-filename", serving_file]
        latency_file = str(result_dir / "latency.json") if result_dir else "latency.json"
        latency = ["vllm", "bench", "latency", "--model", model, "--input-len", str(pp), "--output-len", "128",
                   "--temperature", "0", "--output-json", latency_file]
        return [server, serving, latency], [None, serving_file, latency_file]
    if cell["engine"] == "diffusers":
        return [[sys.executable, str(root / "bench_diffusers.py"), "--model", model, "--steps", str(cell.get("steps", 30)),
                 "--resolution", str(cell.get("resolution", "1024x1024")), "--seed", "20261219", "--dtype", cell["quant"].lower(), "--prompt-file", str(root / "prompts.json")]], [None]
    raise ValueError(f"Unsupported engine: {cell['engine']}")


def parse_json(stdout):
    for line in reversed(stdout.splitlines()):
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                return value.get("metrics", value)
            if isinstance(value, list) and value and isinstance(value[-1], dict):
                return value[-1]
        except json.JSONDecodeError:
            continue
    return {}


def metric_values(metrics):
    aliases = {"pp_tok_s": ("pp_tok_s", "pp", "prefill_tok_s"), "tg_tok_s": ("tg_tok_s", "tg", "decode_tok_s"),
               "throughput": ("throughput", "request_throughput", "output_throughput"), "ttft": ("ttft", "mean_ttft_ms"),
               "tpot": ("tpot", "mean_tpot_ms"), "s_it": ("s_it", "seconds_per_iteration"), "peak_vram_gb": ("peak_vram_gb", "peak_vram")}
    out = {}
    for target, names in aliases.items():
        for name in names:
            val = metrics.get(name)
            if isinstance(val, (int, float)):
                out[target] = float(val); break
    return out


def run_subprocess(cmd, timeout, log_path, env=None):
    start = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        log_path.write_text(f"COMMAND: {cmd!r}\nEXIT: {proc.returncode}\n\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}", encoding="utf-8")
        return proc.returncode, proc.stdout, proc.stderr, time.monotonic() - start
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        log_path.write_text(f"COMMAND: {cmd!r}\nTIMEOUT after {timeout}s\n{stdout}\n{stderr}", encoding="utf-8")
        return 124, stdout, stderr + " timeout", time.monotonic() - start
    except OSError as exc:
        log_path.write_text(f"COMMAND: {cmd!r}\nERROR: {exc}\n", encoding="utf-8")
        return 127, "", str(exc), time.monotonic() - start


FLAKY_PATTERNS = (
    "out of memory", "out-of-memory", "hip out of memory", "cuda out of memory",
    "amdgpu", "ring gfx timeout", "gpu hang", "device lost",
    "connectionerror", "failed to download", "connection reset", "timed out",
    "http 429", "http 500", "http 502", "http 503", "huggingface.co",
)


def classify_flaky(text):
    """Non-metric failure (OOM / driver / network) -> flaky, not a perf regression."""
    low = (text or "").lower()
    return any(p in low for p in FLAKY_PATTERNS)


def stop_server(server):
    if server is None:
        return
    server.terminate()
    try:
        server.wait(timeout=20)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=str(HERE / "matrix.json")); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only"); ap.add_argument("--repeats", type=int); ap.add_argument("--results-dir", default=str(HERE / "results"))
    ap.add_argument("--baseline"); ap.add_argument("--no-gpu-ok", action="store_true"); ap.add_argument("--promote-baseline", action="store_true")
    args = ap.parse_args()
    matrix = json.loads(Path(args.matrix).read_text(encoding="utf-8")); stack = metadata()
    gpu_present = Path("/dev/kfd").exists() or stack["gpu"] is not None
    if not gpu_present and not args.no_gpu_ok:
        print("ERROR: GPU/ROCm unavailable; use --no-gpu-ok only for CPU dry-run.", file=sys.stderr); return 2
    outdir = Path(args.results_dir); outpath = output_path(outdir)
    logdir = outdir / "logs" / f"{dt.date.today().isoformat()}-{platform.node() or 'unknown'}"; logdir.mkdir(parents=True, exist_ok=True)
    prompts = json.loads((HERE / "prompts.json").read_text(encoding="utf-8"))
    failures = 0
    for cell in matrix["cells"]:
        if args.only and args.only.lower() not in (cell.get("engine", "") + " " + cell.get("model", "")).lower(): continue
        reps = args.repeats or cell.get("repeats", matrix.get("defaults", {}).get("repeats", 3))
        if cell.get("status") in ("stand-pending", "mi300x-only"):
            status = cell["status"]
            commands, _ = build_commands(cell)
            append(outpath, {"ts":utcnow(),"cell":cell,"stack":stack,"command":"; ".join(" ".join(map(str, c)) for c in commands),"status":status,"metrics":{},"correctness":{"status":"not-run"},"duration_s":0})
            continue
        repeated = []
        for rep in range(1, reps + 1):
            rep_dir = logdir / f"{cell_id(cell)}-rep{rep}"; rep_dir.mkdir(parents=True, exist_ok=True)
            commands, result_files = build_commands(cell, result_dir=rep_dir)
            command_text = " && ".join(" ".join(map(str, c)) for c in commands)
            base = {"ts":utcnow(),"cell":cell,"stack":stack,"command":command_text,"rep_index":rep,"duration_s":0}
            if args.dry_run:
                row = {**base,"status":"dry-run","metrics":{},"correctness":{"status":"no-reference"}}
                append(outpath,row); print(json.dumps(row,ensure_ascii=False)); continue
            if cell["engine"] == "llama.cpp":
                gguf = Path(llama_model_file(cell))
                if not gguf.is_file():
                    row = {**base,"status":"fail","metrics":{},"correctness":{"status":"no-reference"},
                           "duration_s":0,"error":f"GGUF model file not found: {gguf} (download/convert on the stand; see README)"}
                    append(outpath,row); print(json.dumps(row,ensure_ascii=False)); failures += 1; continue
            env = os.environ.copy()
            if cell["engine"] == "vllm": env.update({k:str(v) for k,v in matrix.get("vllm_env",{}).items() if k != "comment"})
            start = time.monotonic(); status = "ok"; stdout_all = ""; stderr_all = ""; codes=[]; server = None
            file_metrics = {}
            for index, cmd in enumerate(commands):
                log = rep_dir / f"step{index+1}.log"
                if cell["engine"] == "vllm" and index == 0:
                    try:
                        server = subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT, env=env)
                        ready = False; until = time.monotonic() + min(600, matrix.get("defaults",{}).get("timeout_s",21600))
                        while time.monotonic() < until and server.poll() is None:
                            try:
                                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2): ready=True; break
                            except Exception: time.sleep(2)
                        if not ready: status="fail"; stderr_all += "vLLM server readiness timeout or exit\n"
                    except OSError as exc: status="fail"; stderr_all += str(exc)
                    continue
                if cell["engine"] == "vllm" and index == 2 and server is not None:
                    # Latency runs its own offline engine: free the GPU first.
                    stop_server(server); server = None
                code, stdout, stderr, _ = run_subprocess(cmd, matrix.get("defaults",{}).get("timeout_s",21600), log, env)
                codes.append(code); stdout_all += stdout+"\n"; stderr_all += stderr+"\n"
                result_file = result_files[index] if index < len(result_files) else None
                if result_file:
                    try: file_metrics.update(json.loads(Path(result_file).read_text(encoding="utf-8")))
                    except (OSError, json.JSONDecodeError): pass
                if code: status="fail"; break
            stop_server(server)
            raw = {**parse_json(stdout_all), **file_metrics}; metrics = metric_values(raw)
            text = str(raw.get("output", raw.get("text", ""))).strip()
            expected = cell.get("expected_sha256")
            digest = raw.get("output_sha256") or (hashlib.sha256(text.encode()).hexdigest() if text else None)
            correctness_status = "no-reference" if expected is None else ("pass" if digest == expected else "fail")
            if correctness_status == "fail": status = "correctness-fail"
            elif status == "fail" and classify_flaky(stderr_all):
                # Non-metric failure (OOM / driver / network): flaky, not a
                # performance regression; needs one retry, then an alert.
                status = "flaky"
            row = {**base,"status":status,"metrics":metrics,"correctness":{"status":correctness_status,"output_sha256":digest},"duration_s":time.monotonic()-start,"exit_codes":codes}
            append(outpath,row); repeated.append(row); print(json.dumps(row,ensure_ascii=False))
            if status != "ok": failures += 1
        if not args.dry_run and repeated:
            keys=set().union(*(r["metrics"].keys() for r in repeated)); means={}; std={}
            for key in keys:
                values=[r["metrics"][key] for r in repeated if key in r["metrics"]]
                if values: means[key]=statistics.mean(values); std[key]=statistics.stdev(values) if len(values)>=2 else None
            append(outpath,{"ts":utcnow(),"cell":cell,"stack":stack,"command":"aggregate repeats","status":"ok" if all(r["status"]=="ok" for r in repeated) else ("flaky" if all(r["status"] in ("ok","flaky") for r in repeated) else "fail"),"metrics_mean":means,"metrics_stddev":std,"correctness":{"status":"pass" if all(r['correctness']['status'] in ('pass','no-reference') for r in repeated) else 'fail'},"repeats":len(repeated)})
    if args.baseline and not args.dry_run:
        from regress import compare_files
        if compare_files(outpath, Path(args.baseline), outdir): failures += 1
    if args.promote_baseline:
        green = [r for r in (json.loads(line) for line in outpath.read_text(encoding="utf-8").splitlines())
                 if r.get("metrics_mean") and r.get("status") == "ok" and r.get("correctness", {}).get("status") in ("pass", "no-reference")]
        if not green:
            print("Baseline promotion refused: no green aggregate rows in this results file.", file=sys.stderr)
            return 2
        baseline_dir = HERE / "baseline"
        baseline_dir.mkdir(parents=True, exist_ok=True)
        target = baseline_dir / outpath.name
        shutil.copyfile(outpath, target)
        print(f"Manually requested baseline promotion: copied green result JSONL to {target}")
    return 1 if failures else 0

if __name__ == "__main__": raise SystemExit(main())
