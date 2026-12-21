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
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
VLLM_HOST = "127.0.0.1"


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def output_path(directory):
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"{dt.date.today().isoformat()}-{platform.node() or 'unknown'}-"
    with tempfile.NamedTemporaryFile(dir=directory, prefix=prefix, suffix=".jsonl", delete=False) as stream:
        return Path(stream.name)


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
            "torch": torch_version, "vllm": probe(["vllm", "--version"]),
            "llama_cpp": probe([llama_hip_executable(), "--version"])}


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


def llama_hip_executable():
    return os.environ.get("LLAMA_BENCH_HIP") or "llama-bench"


def vulkan_configuration_error():
    executable = os.environ.get("LLAMA_BENCH_VULKAN")
    if not executable:
        return "Set LLAMA_BENCH_VULKAN to a Vulkan-built llama-bench executable."
    hip = llama_hip_executable()
    vulkan_path, hip_path = shutil.which(executable), shutil.which(hip)
    if executable == hip or (vulkan_path and hip_path and Path(vulkan_path).resolve() == Path(hip_path).resolve()):
        return "LLAMA_BENCH_VULKAN must point to a different executable from the HIP build."
    return None


def build_commands(cell, root=HERE, result_dir=None, server_port=8000):
    """Return (commands, result_files): result_files[i] is the JSON file
    step i writes its metrics to (or None when the step prints JSON)."""
    model, ctx = cell["model"], str(cell.get("ctx", "pp512"))
    pp = int(ctx[2:]) if ctx.startswith("pp") else 512
    if cell["engine"] == "llama.cpp":
        if cell.get("backend") == "vulkan":
            executable = os.environ.get("LLAMA_BENCH_VULKAN") or "$LLAMA_BENCH_VULKAN"
        else:
            executable = llama_hip_executable()
        cmd = [executable, "-o", "json", "-m", llama_model_file(cell, root), "-p", str(pp), "-n", "128", "-b", str(cell.get("batch", 1))]
        cmd += ["-ngl", "99", "-fa", "on"]
        return [cmd], [None]
    if cell["engine"] == "vllm":
        # vLLM >= 0.9 ships the benchmarks as `vllm bench serve|latency`
        # (module vllm.benchmarks.serve); the old benchmark_serving.py
        # entry points no longer exist. Serving prints a text table, so
        # metrics come from the --save-result JSON file, not stdout.
        address = ["--host", VLLM_HOST, "--port", str(server_port)]
        server = ["vllm", "serve", model, "--dtype", "auto", "--max-model-len", str(max(pp + 256, 2048)),
                  "--trust-remote-code", *address]
        serving_file = str(result_dir / "serving.json") if result_dir else "serving.json"
        serving = ["vllm", "bench", "serve", "--backend", "vllm", "--model", model, *address,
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
    for candidate in (stdout, *reversed(stdout.splitlines())):
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, (dict, list)):
            return value
    return {}


def result_metrics(result):
    if isinstance(result, dict):
        nested = result.get("metrics")
        return {**result, **nested} if isinstance(nested, dict) else result
    metrics = {}
    for row in result:
        if not isinstance(row, dict):
            continue
        metrics.update(row)
        # Native llama-bench JSON has a row for each isolated test.
        if "avg_ts" in row:
            prompt, generation = row.get("n_prompt"), row.get("n_gen")
            if generation == 0 and type(prompt) is int and prompt > 0:
                metrics["pp_tok_s"] = row["avg_ts"]
            elif prompt == 0 and type(generation) is int and generation > 0:
                metrics["tg_tok_s"] = row["avg_ts"]
    return metrics


REQUIRED_METRICS = {
    "llama.cpp": {"pp_tok_s", "tg_tok_s"},
    "vllm": {"throughput", "ttft", "tpot"},
    "diffusers": {"s_it", "peak_vram_gb"},
}


def metric_values(metrics):
    aliases = {"pp_tok_s": ("pp_tok_s", "pp", "prefill_tok_s"), "tg_tok_s": ("tg_tok_s", "tg", "decode_tok_s"),
               "throughput": ("request_throughput", "throughput"), "ttft": ("ttft", "mean_ttft_ms"),
               "tpot": ("tpot", "mean_tpot_ms"), "s_it": ("s_it", "seconds_per_iteration"), "peak_vram_gb": ("peak_vram_gb", "peak_vram")}
    out = {}
    for target, names in aliases.items():
        for name in names:
            val = metrics.get(name)
            if type(val) in (int, float):
                try:
                    normalized = float(val)
                except OverflowError:
                    break
                if math.isfinite(normalized) and normalized > 0:
                    out[target] = normalized
                break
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


def loopback_port():
    with socket.socket() as listener:
        listener.bind((VLLM_HOST, 0))
        return listener.getsockname()[1]


def repeat_correctness(repeated):
    statuses = {row["correctness"]["status"] for row in repeated}
    for status in ("fail", "not-run", "no-reference", "pass"):
        if status in statuses:
            return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=str(HERE / "matrix.json")); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only"); ap.add_argument("--repeats", type=int); ap.add_argument("--results-dir", default=str(HERE / "results"))
    ap.add_argument("--baseline"); ap.add_argument("--no-gpu-ok", action="store_true"); ap.add_argument("--promote-baseline", action="store_true")
    args = ap.parse_args()
    if args.repeats is not None and args.repeats < 1:
        ap.error("--repeats must be positive")
    matrix = json.loads(Path(args.matrix).read_text(encoding="utf-8")); stack = metadata()
    gpu_present = Path("/dev/kfd").exists() or stack["gpu"] is not None
    if not gpu_present and not args.no_gpu_ok:
        print("ERROR: GPU/ROCm unavailable; use --no-gpu-ok only for CPU dry-run.", file=sys.stderr); return 2
    outdir = Path(args.results_dir); outpath = output_path(outdir)
    logdir = outpath.parent / "logs" / outpath.stem
    logdir.mkdir(parents=True)
    print(f"Results: {outpath}", file=sys.stderr)
    failures = 0
    vulkan_versions = {}
    for cell_number, cell in enumerate(matrix["cells"], 1):
        if args.only and args.only.lower() not in (cell.get("engine", "") + " " + cell.get("model", "")).lower(): continue
        reps = args.repeats or cell.get("repeats", matrix.get("defaults", {}).get("repeats", 3))
        if cell.get("status") in ("stand-pending", "mi300x-only"):
            status = cell["status"]
            commands, _ = build_commands(cell)
            append(outpath, {"ts":utcnow(),"cell":cell,"stack":stack,"command":"; ".join(" ".join(map(str, c)) for c in commands),"status":status,"metrics":{},"correctness":{"status":"not-run"},"duration_s":0})
            continue
        if type(reps) is not int or reps < 1:
            ap.error(f"repeats must be a positive integer for {cell_id(cell)}")
        expected = cell.get("expected_sha256")
        preflight_error = None
        cell_stack = stack
        if not args.dry_run and cell["engine"] == "llama.cpp":
            vulkan = cell.get("backend") == "vulkan"
            if vulkan:
                preflight_error = vulkan_configuration_error()
            gguf = Path(llama_model_file(cell))
            if not preflight_error and not gguf.is_file():
                preflight_error = f"GGUF model file not found: {gguf} (download/convert on the stand; see README)"
            if vulkan and not preflight_error:
                executable = os.environ["LLAMA_BENCH_VULKAN"]
                if executable not in vulkan_versions:
                    vulkan_versions[executable] = probe([executable, "--version"])
                cell_stack = {**stack, "llama_cpp": vulkan_versions[executable]}
        repeated = []
        for rep in range(1, reps + 1):
            rep_dir = logdir / f"{cell_number:03d}-{cell_id(cell)}-rep{rep}"
            rep_dir.mkdir()
            server_port = 8000
            rep_error = preflight_error
            if cell["engine"] == "vllm" and not args.dry_run:
                try:
                    server_port = loopback_port()
                except OSError as exc:
                    rep_error = f"Could not select a local vLLM port: {exc}"
            commands, result_files = build_commands(cell, result_dir=rep_dir, server_port=server_port)
            command_text = " && ".join(" ".join(map(str, c)) for c in commands)
            base = {"ts":utcnow(),"cell":cell,"stack":cell_stack,"command":command_text,"rep_index":rep,"duration_s":0}
            if args.dry_run:
                row = {**base,"status":"dry-run","metrics":{},"correctness":{"status":"no-reference"}}
                append(outpath,row); print(json.dumps(row,ensure_ascii=False)); continue
            if rep_error:
                correctness_status = "no-reference" if expected is None else "not-run"
                row = {**base, "status":"fail", "metrics":{}, "correctness":{"status":correctness_status},
                       "error":rep_error}
                append(outpath,row); repeated.append(row); print(json.dumps(row,ensure_ascii=False)); failures += 1; continue
            env = os.environ.copy()
            if cell["engine"] == "vllm": env.update({k:str(v) for k,v in matrix.get("vllm_env",{}).items() if k != "comment"})
            start = time.monotonic(); status = "ok"; stdout_all = ""; stderr_all = ""; codes=[]; server = None
            file_metrics = {}
            error = None
            for index, cmd in enumerate(commands):
                log = rep_dir / f"step{index+1}.log"
                if cell["engine"] == "vllm" and index == 0:
                    try:
                        with log.open("w", encoding="utf-8") as stream:
                            server = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env)
                        ready = False; until = time.monotonic() + min(600, matrix.get("defaults",{}).get("timeout_s",21600))
                        while time.monotonic() < until and server.poll() is None:
                            try:
                                with urllib.request.urlopen(f"http://{VLLM_HOST}:{server_port}/health", timeout=2): ready=True; break
                            except Exception: time.sleep(2)
                        if not ready:
                            error = "vLLM server readiness timeout or exit"
                    except OSError as exc:
                        error = f"Could not start vLLM server: {exc}"
                    if error:
                        status = "fail"
                        stderr_all += error
                        break
                    continue
                if cell["engine"] == "vllm" and index == 2 and server is not None:
                    # Latency runs its own offline engine: free the GPU first.
                    stop_server(server); server = None
                code, stdout, stderr, _ = run_subprocess(cmd, matrix.get("defaults",{}).get("timeout_s",21600), log, env)
                codes.append(code); stderr_all += stderr+"\n"
                if code: status="fail"; break
                result_file = result_files[index]
                if result_file:
                    try:
                        payload = json.loads(Path(result_file).read_text(encoding="utf-8"))
                        if not isinstance(payload, dict) or not payload:
                            raise ValueError("expected a nonempty JSON object")
                    except (OSError, ValueError) as exc:
                        error = f"Invalid benchmark result file {result_file}: {exc}"
                        status = "fail"
                        break
                    file_metrics.update(result_metrics(payload))
                else:
                    stdout_all += stdout+"\n"
            stop_server(server)
            raw = {**result_metrics(parse_json(stdout_all)), **file_metrics}
            metrics = metric_values(raw)
            completed = status == "ok"
            missing = REQUIRED_METRICS[cell["engine"]] - metrics.keys()
            if completed and missing:
                status = "fail"
                error = f"Missing or invalid benchmark metrics: {', '.join(sorted(missing))}"
            text = raw.get("output", raw.get("text"))
            digest = raw.get("output_sha256")
            if not isinstance(digest, str) or not digest:
                digest = hashlib.sha256(text.strip().encode()).hexdigest() if isinstance(text, str) and text.strip() else None
            if expected is None:
                correctness_status = "no-reference"
            elif digest == expected:
                correctness_status = "pass"
            elif digest or completed:
                correctness_status = "fail"
            else:
                correctness_status = "not-run"
            if correctness_status == "fail": status = "correctness-fail"
            elif status == "fail" and not error and classify_flaky(stderr_all):
                # Non-metric failure (OOM / driver / network): flaky, not a
                # performance regression; needs one retry, then an alert.
                status = "flaky"
            row = {**base,"status":status,"metrics":metrics,"correctness":{"status":correctness_status,"output_sha256":digest},"duration_s":time.monotonic()-start,"exit_codes":codes}
            if error:
                row["error"] = error
            append(outpath,row); repeated.append(row); print(json.dumps(row,ensure_ascii=False))
            if status != "ok": failures += 1
        if not args.dry_run and repeated:
            keys=set().union(*(r["metrics"].keys() for r in repeated)); means={}; std={}
            for key in keys:
                values=[r["metrics"][key] for r in repeated if key in r["metrics"]]
                if values: means[key]=statistics.mean(values); std[key]=statistics.stdev(values) if len(values)>=2 else None
            append(outpath,{"ts":utcnow(),"cell":cell,"stack":cell_stack,"command":"aggregate repeats","status":"ok" if all(r["status"]=="ok" for r in repeated) else ("flaky" if all(r["status"] in ("ok","flaky") for r in repeated) else "fail"),"metrics_mean":means,"metrics_stddev":std,"correctness":{"status":repeat_correctness(repeated)},"repeats":len(repeated)})
    if args.baseline and not args.dry_run:
        from regress import compare_files
        if compare_files(outpath, Path(args.baseline), outdir): failures += 1
    if args.promote_baseline:
        green = [r for r in (json.loads(line) for line in outpath.read_text(encoding="utf-8").splitlines())
                 if r.get("metrics_mean") and r.get("status") == "ok" and r.get("correctness", {}).get("status") == "pass"]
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
