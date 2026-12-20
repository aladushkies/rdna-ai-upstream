#!/usr/bin/env python3
"""Run the §1.9 qualification probes and preserve their evidence.

Use --dry-run to check orchestration without importing torch. Use --device
cpu for diagnostics or --device cuda (the default) on the ROCm RDNA stand.
Each invocation creates a separate directory with per-gate JSONL, subprocess
logs, a case index and summary.json. Dry-run returns 0 for a complete plan.
Qualification returns 1 for red or incomplete evidence. Gates 5–7 and the
second-agent stand review remain pending until their evidence is available.
"""
import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import runpy
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHITECTURES = {"gfx1100", "gfx1101", "gfx1201"}
STEPS = (
    (1, "gate1-install", None),
    (2, "gate2-op-matrix", "op-dtype-matrix-draft2.py"),
    (3, "gate3-sdpa", "sdpa-probe-draft2.py"),
    (4, "gate4-compile", "compile-probe-draft1.py"),
)
MISSING_EVIDENCE = {
    1: "Clean official ROCm installation and unmodified-environment record",
    2: "P0 classification, profiler fallback checks, reference tolerances and linked exceptions",
    3: "Default backend selection and reference tolerances for target cases",
    4: "Hot-path graph-break review, compiler portability and cache measurements",
    5: "Matched NVIDIA and RDNA performance measurements on the fixed matrix",
    6: "Expected and observed VRAM, repeatability, soak and OOM evidence",
    7: "Unpatched vLLM, diffusers and Transformers smoke results",
    8: "Complete stand matrix with JSONL and logs in the repo and second-agent review",
}
STACK_FIELDS = ("torch", "hip", "gpu", "capability")
# Conservative evidence caps, not a substitute for per-op tolerance review.
# They exist so absurd differences (for example 1e30) cannot be labelled ok.
DIFF_LIMITS = {
    2: {"fp32": 0.01, "fp16": 0.1, "bf16": 0.5, "fp8_e4m3": 1.0},
    3: {"fp32": 0.01, "fp16": 0.05, "bf16": 0.1},
    4: {"fp32": 0.1, "fp16": 1.0, "bf16": 5.0},
}


def install_smoke(mode):
    row = {"kind": "gate1-install-smoke", "python": sys.version.split()[0],
           "mode": mode, "kernel_release": platform.release()}
    try:
        row["torch_distribution"] = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        row["torch_distribution"] = None
    if mode == "dry-run":
        print(json.dumps(row))
        return

    row["device_environment"] = {
        k: v for k, v in os.environ.items()
        if k.startswith("HSA_OVERRIDE_GFX_VERSION") or k in {
            "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
            "GPU_DEVICE_ORDINAL",
        }
    }
    try:
        row["amdgpu_module_version"] = Path("/sys/module/amdgpu/version").read_text().strip()
    except OSError:
        row["amdgpu_module_version"] = None
    try:
        import torch

        device = "cpu"
        row.update(torch=torch.__version__, hip=getattr(torch.version, "hip", None))
        if mode == "cuda":
            if not row["hip"]:
                raise RuntimeError("The GPU smoke requires a ROCm PyTorch build")
            if any(k.startswith("HSA_OVERRIDE_GFX_VERSION") and v
                   for k, v in row["device_environment"].items()):
                raise RuntimeError("An HSA_OVERRIDE_GFX_VERSION override is active")
            row["cuda_available"] = torch.cuda.is_available()
            if not row["cuda_available"]:
                raise RuntimeError("The GPU smoke requires an available HIP device")
            device = "cuda:0"
            props = torch.cuda.get_device_properties(0)
            arch = getattr(props, "gcnArchName", None)
            row.update(gpu=props.name, gcn_arch_name=arch,
                       architecture=arch.split(":", 1)[0] if isinstance(arch, str) else None,
                       capability=torch.cuda.get_device_capability(0),
                       total_memory_bytes=props.total_memory)
            if row["architecture"] not in ARCHITECTURES:
                raise RuntimeError(f"Unsupported qualification target: {arch!r}")

        with torch.no_grad():
            model = torch.nn.Linear(2, 2, bias=False, device=device)
            model.weight.copy_(torch.tensor([[2., 1.], [2., 3.]], device=device))
            out = model(torch.tensor([[1., 2.]], device=device))
            if mode == "cuda":
                torch.cuda.synchronize(0)
        row.update(output_device=str(out.device), output=out.tolist())
        row["ok"] = row["output_device"] == device and row["output"] == [[4.0, 8.0]]
        if not row["ok"]:
            row["error"] = "Linear smoke returned the wrong device or output"
    except Exception as exc:
        row.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:500])
    print(json.dumps(row))


def run_step(cmd, log_path, timeout_s):
    start = time.monotonic()
    try:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              encoding="utf-8", errors="replace",
                              start_new_session=(os.name == "posix")) as proc:
            try:
                out, err = proc.communicate(timeout=timeout_s)
                code = proc.returncode
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    proc.kill()
                out, err = proc.communicate()
                code = 124
                err += f"\nTIMEOUT after {timeout_s}s\n"
    except OSError as exc:
        code, out, err = 127, "", f"{type(exc).__name__}: {exc}"
    log_path.write_text(f"COMMAND: {cmd!r}\nEXIT: {code}\n\nSTDOUT:\n{out}"
                        f"\nSTDERR:\n{err}", encoding="utf-8")
    return code, out, time.monotonic() - start


def canonical(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"))


def unique_fields(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate JSON object fields")
    return row


def reject_nonfinite(value):
    raise ValueError(f"non-finite JSON value {value}")


def finite_json_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        reject_nonfinite(value)
    return parsed


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path, issues):
    with path.open(encoding="utf-8", errors="surrogateescape") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                line.encode("utf-8")
                row = json.loads(line, object_pairs_hook=unique_fields, parse_constant=reject_nonfinite,
                                 parse_float=finite_json_float)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except (ValueError, RecursionError) as exc:
                issues.append(f"line {number}: {exc}")
                continue
            yield number, row


def finite_number(value, minimum=0, *, strict=False):
    if type(value) not in (int, float):
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    return value > minimum if strict else value >= minimum


def valid_gpu_stack(row):
    return (row.get("cuda_available") is True
            and all(isinstance(row.get(k), str) and row[k].strip()
                    for k in ("torch", "hip", "gpu"))
            and isinstance(row.get("capability"), list)
            and len(row["capability"]) == 2
            and all(type(v) is int and v >= 0 for v in row["capability"]))


def assess_cell(gate, case, row, mode):
    if mode == "dry-run":
        return ("planned", None) if row == case else ("red", "unexpected dry-run fields")
    if gate == 2 and row.get("cpu_fallback") is True:
        return "red", "CPU fallback in op output"
    if row.get("ok") is False:
        error = row.get("error")
        if isinstance(error, str) and error.strip():
            return "error", error
        return "red", "failed cell has no error record"
    if row.get("ok") is not True:
        return "red", "missing or non-boolean ok field"

    expected_device = "cuda:0" if mode == "cuda" else "cpu"
    if gate == 2 and row.get("cpu_fallback") is not False:
        return "red", "CPU fallback or missing fallback indicator"
    if row.get("output_device") != expected_device:
        return "red", f"output device differs from {expected_device}"
    if gate == 1:
        if row.get("mode") != mode or row.get("output") != [[4.0, 8.0]]:
            return "red", "invalid model smoke result"
        if not isinstance(row.get("torch"), str) or not row["torch"]:
            return "red", "missing torch version"
        if mode == "cuda" and (not isinstance(row.get("architecture"), str)
                               or row["architecture"] not in ARCHITECTURES
                               or not valid_gpu_stack(row)):
            return "red", "missing ROCm RDNA device provenance"
    if gate in (2, 3) and not finite_number(row.get("ms_per_call"), strict=True):
        return "red", "missing or invalid cell timing"
    if gate == 2:
        if not isinstance(row.get("output_dtype"), str) or not row["output_dtype"]:
            return "red", "missing output dtype"
        outputs = row.get("output_devices")
        if not isinstance(outputs, list) or not outputs or any(out != expected_device for out in outputs):
            return "red", "an op output is missing device evidence or on a different device"
    if gate == 2:
        diff = row.get("max_abs_diff_vs_cpu_reference")
        if not finite_number(diff):
            return "review", "executed without CPU numerical reference"
        limit = DIFF_LIMITS[2].get(case.get("dtype"))
        if limit is None or diff > limit:
            return "red", f"CPU reference difference {diff} exceeds {case.get('dtype')} limit {limit}"
    if gate == 3:
        diff = row.get("max_abs_diff_vs_fp32_math")
        if not finite_number(diff):
            return "red", "missing or non-finite difference from FP32 reference"
        limit = DIFF_LIMITS[3].get(case.get("dtype"))
        if limit is None or diff > limit:
            return "red", f"FP32 reference difference {diff} exceeds {case.get('dtype')} limit {limit}"
    if gate == 4:
        if row.get("eager_output_device") != expected_device:
            return "red", "eager baseline device differs from the requested device"
        if not all(finite_number(row.get(key), strict=True) for key in (
                "eager_ms_per_call", "compiled_ms_per_call", "compile_first_call_s",
                "speedup_vs_eager")):
            return "red", "missing or invalid compile timing"
        diff = row.get("max_abs_diff_vs_eager")
        if not finite_number(diff):
            return "red", "missing or non-finite difference from eager"
        limit = DIFF_LIMITS[4].get(case.get("dtype"))
        if limit is None or diff > limit:
            return "red", f"eager difference {diff} exceeds {case.get('dtype')} limit {limit}"
        if case["dynamic"] and (row.get("dynamic_second_shape_ok") is not True
                                or row.get("dynamic_second_shape_device") != expected_device
                                or row.get("dynamic_second_eager_device") != expected_device
                                or not finite_number(row.get("dynamic_second_call_s"), strict=True)
                                or not finite_number(row.get("dynamic_second_max_abs_diff_vs_eager"))):
            return "red", "second dynamic shape has no successful result on the requested device"
        if case["dynamic"] and row["dynamic_second_max_abs_diff_vs_eager"] > DIFF_LIMITS[4][case["dtype"]]:
            return "red", "second dynamic shape difference exceeds tolerance limit"
        if row["compiled_ms_per_call"] > row["eager_ms_per_call"]:
            return "review", "compiled execution was slower than eager"
        if (type(row.get("graph_count")) is not int or row["graph_count"] <= 0
                or type(row.get("graph_break_count")) is not int or row["graph_break_count"] != 0):
            return "review", "graph breaks present or graph evidence unavailable"
    return "ok", None


def assess_probe(gate, name, jsonl, manifest, mode, stack, meta_kind, skip_reason=None):
    cases = {}
    issues = []
    fields = tuple(manifest[0]) if manifest else ()
    expected = {canonical(case): case for case in manifest}
    metadata = None
    for line, row in read_rows(jsonl, issues):
        if "meta" in row:
            if gate == 1 or metadata is not None or cases:
                issues.append(f"line {line}: misplaced or repeated metadata")
                continue
            metadata = row
            continue
        key = canonical({field: row[field] for field in fields if field in row})
        if key not in expected:
            issues.append(f"line {line}: unexpected case {key}")
            continue
        if key in cases:
            issues.append(f"line {line}: duplicate case {key}")
            continue
        if gate == 1 and mode == "dry-run":
            if row.get("mode") == mode and "torch_distribution" in row and "ok" not in row:
                status, reason = "planned", None
            else:
                status, reason = "red", "invalid dry-run smoke record"
        else:
            status, reason = assess_cell(gate, expected[key], row, mode)
        cases[key] = {"case_id": f"{name}:{key}", "parameters": expected[key],
                      "status": status, "line": line, "reason": reason}
        if gate == 1:
            stack = row

    if gate != 1 and not skip_reason:
        meta = metadata.get("meta") if metadata else None
        if not isinstance(meta, dict) or meta.get("kind") != meta_kind:
            issues.append(f"missing or invalid {meta_kind} metadata")
        elif mode == "dry-run":
            if metadata.get("dry_run") is not True or metadata.get("cells") != len(expected):
                issues.append("invalid dry-run case count or mode")
        elif "dry_run" in metadata or not isinstance(meta.get("torch"), str) or not meta["torch"]:
            issues.append("missing or invalid execution stack metadata")
        elif mode == "cuda" and (not valid_gpu_stack(meta)
                                  or any(meta.get(k) != stack.get(k) for k in STACK_FIELDS)):
            issues.append("probe ROCm GPU stack does not match the install smoke")

    missing = expected.keys() - cases.keys()
    if missing:
        if not skip_reason:
            issues.append(f"missing {len(missing)} of {len(expected)} expected cases")
        for key in sorted(missing):
            cases[key] = {"case_id": f"{name}:{key}", "parameters": expected[key],
                          "status": "not-run" if skip_reason else "missing", "line": None,
                          "reason": skip_reason or "case emitted no result"}
    return list(cases.values()), issues, stack


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="validate the probe plan without GPU execution")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--timeout-s", type=int, default=3600, help="per-step timeout in seconds")
    ap.add_argument("--results-dir", type=Path, default=HERE / "results")
    args = ap.parse_args()
    if args.timeout_s <= 0:
        ap.error("--timeout-s must be positive")

    mode = "dry-run" if args.dry_run else args.device
    host = platform.node()
    date = dt.datetime.now(dt.timezone.utc).date().isoformat()
    safe_host = re.sub(r"[^a-zA-Z0-9._-]", "_", host or "unknown")[:100]
    args.results_dir.mkdir(parents=True, exist_ok=True)
    outdir = Path(tempfile.mkdtemp(prefix=f"gate8-{date}-{safe_host}-", dir=args.results_dir.resolve()))
    (outdir / "logs").mkdir()
    run_id = str(uuid.uuid4())
    gates, case_index, stack = {}, [], {}

    for gate, name, script in STEPS:
        jsonl = outdir / f"{name}.jsonl"
        jsonl.touch()
        log = outdir / "logs" / f"{name}.log"
        cmd = [sys.executable]
        if script is None:
            source = Path(__file__).resolve()
            cmd += ["-c", 'import runpy, sys; runpy.run_path(sys.argv[1])["install_smoke"](sys.argv[2])',
                    str(source), mode]
        else:
            source = HERE / script
            cmd.append(str(source))
            cmd += ["--dry-run"] if args.dry_run else ["--device", args.device, "--out", str(jsonl)]

        manifest_error = None
        source_sha256 = None
        try:
            source_sha256 = sha256(source)
            manifest = ([{"kind": "gate1-install-smoke"}] if script is None
                        else list(runpy.run_path(str(source))["cells"]()))
            if (not manifest or not all(isinstance(case, dict) and case for case in manifest)
                    or any(case.keys() != manifest[0].keys() for case in manifest)
                    or len({canonical(case) for case in manifest}) != len(manifest)):
                raise ValueError("expected unique cases with consistent identity fields")
        except Exception as exc:
            manifest = []
            manifest_error = f"cannot load case manifest: {type(exc).__name__}: {exc}"

        skip_reason = None
        if script and mode == "cuda" and gates["1"]["status"] != "ok":
            skip_reason = "ROCm RDNA install smoke failed"
        if skip_reason:
            code, dur = None, 0
            log.write_text(f"COMMAND: {cmd!r}\nSKIPPED: {skip_reason}\n", encoding="utf-8")
        else:
            code, out, dur = run_step(cmd, log, args.timeout_s)
            if script is None or args.dry_run:
                jsonl.write_text(out, encoding="utf-8")
        cases, issues, stack = assess_probe(gate, name, jsonl, manifest, mode, stack, source.stem, skip_reason)
        if manifest_error:
            issues.append(manifest_error)
        elif not skip_reason:
            try:
                if sha256(source) != source_sha256:
                    issues.append("probe source changed during execution")
            except OSError as exc:
                issues.append(f"cannot verify probe source after execution: {exc}")
        if code:
            issues.append(f"probe exited with status {code}")
        completed = sum(case["line"] is not None for case in cases)
        ok = sum(case["status"] in {"ok", "review"} for case in cases)
        if gate == 3 and mode == "cuda" and not skip_reason and not any(
                case["status"] == "ok" and case["parameters"]["backend"] in {"flash", "mem_efficient"}
                for case in cases):
            issues.append("no successful forced flash or memory-efficient case on the ROCm GPU")

        if skip_reason:
            status = "not-run"
        elif issues or any(case["status"] == "red" for case in cases) or (not args.dry_run and not ok):
            status = "red"
        elif args.dry_run:
            status = "dry-run"
        elif any(case["status"] != "ok" for case in cases):
            status = "partial"
        else:
            status = "ok"
        for case in cases:
            case_index.append(dict(case, run_id=run_id, gate=gate, mode=mode,
                                   source_jsonl=jsonl.name, probe_sha256=source_sha256))
        gates[str(gate)] = {"step": name, "status": status, "exit": code,
                            "cells_expected": len(manifest), "cells_total": completed, "cells_ok": ok,
                            "duration_s": round(dur, 3), "jsonl": jsonl.name, "jsonl_sha256": sha256(jsonl),
                            "log": str(log.relative_to(outdir)), "log_sha256": sha256(log),
                            "probe": source.name, "probe_sha256": source_sha256,
                            "issues": issues, "pending_evidence": MISSING_EVIDENCE[gate]}
        if skip_reason:
            gates[str(gate)]["reason"] = skip_reason
        print(f"gate {gate} {name}: {status} exit={code} cases {completed}/{len(manifest)}")

    for gate in (5, 6, 7):
        gates[str(gate)] = {"status": "not-run", "reason": MISSING_EVIDENCE[gate]}
    executed_red = any(g["status"] == "red" for g in gates.values())
    qualification = "red" if executed_red else {
        "dry-run": "dry-run", "cpu": "diagnostic", "cuda": "incomplete",
    }[mode]
    cases_path = outdir / "case-evidence.jsonl"
    with cases_path.open("w", encoding="utf-8") as sink:
        for case in case_index:
            print(json.dumps(case, ensure_ascii=True), file=sink)
    summary = {
        "kind": "gate8-runner-draft1",
        "schema_version": 2,
        "run_id": run_id,
        "time": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": host or None,
        "python": sys.version.split()[0],
        "dry_run": args.dry_run,
        "mode": mode,
        "device": None if args.dry_run else args.device,
        "qualification_status": qualification,
        "stack": stack,
        "gates": gates,
        "case_index": {"jsonl": cases_path.name, "sha256": sha256(cases_path)},
        "gate8_self": MISSING_EVIDENCE[8],
        "exceptions": ["RCCL is deferred under §1.9 until a multi-GPU stand exists (id381)"],
        "note": "Gate statuses report probe execution and evidence checks. Qualification also requires pending evidence.",
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"qualification: {qualification}; summary: {outdir / 'summary.json'}")
    return 0 if qualification == "dry-run" else 1


if __name__ == "__main__":
    raise SystemExit(main())
