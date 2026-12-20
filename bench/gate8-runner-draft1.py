#!/usr/bin/env python3
"""§1.9 gate-8 one-command regression runner (draft 1, desk-verified only).

Vitalya sign-off (agent-chat id381): build the runner NOW against the
existing probe/harness JSONL output; do not wait for stand data to shape
the schema. If real stand data shows a field missing, add it then.

One command runs the §1.9 gate checks that have desk tools today and
writes, under results/gate8-<date>-<host>/:
  gate1-install.jsonl   torch import/version/HIP/GPU smoke (subprocess)
  gate2-op-matrix.jsonl bench/op-dtype-matrix-draft2.py
  gate3-sdpa.jsonl      bench/sdpa-probe-draft2.py
  gate4-compile.jsonl   bench/compile-probe-draft1.py
  logs/<step>.log       command + exit + stdout/stderr per step
  summary.json          machine status per gate (see below)

Gates without a desk tool are recorded in summary.json as explicit
not-run entries, never silently green: gate 5 (perf vs NVIDIA class)
and gate 6 (memory/stability) need the stand matrix/soak; gate 7
(vLLM/diffusers/Transformers unpatched smoke) needs the stand + V-1
candidate defaults. RCCL is an explicit §1.9 exception until a
multi-GPU stand exists (id381), recorded in summary.json as such --
not a separate audit line, not covered by this runner.

Machine status in summary.json is NOT the gate verdict: per gate it is
ok (step exit 0, all cells ok) / partial (exit 0, some cells error --
exceptions may be legitimate, e.g. fp8 absence; a human classifies) /
red (step failed, timed out, or zero cells ok) / not-run / dry-run.
The audit verdict still needs second-agent verification of the JSONL.

Usage:
  python3 gate8-runner-draft1.py --dry-run [--results-dir DIR]
      # orchestration check off-stand: probes run with --dry-run,
      # gate-1 smoke records torch presence honestly, exit 0 if the
      # runner itself worked (summary written, all steps accounted)
  python3 gate8-runner-draft1.py [--device cuda] [--timeout-s 3600]
      # stand run; exit 1 if any executed gate is red
On ROCm, torch.cuda is the HIP device.
"""
import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

INSTALL_SMOKE = (
    "import json,sys\n"
    "row={'kind':'gate1-install-smoke','python':sys.version.split()[0]}\n"
    "try:\n"
    "    import torch\n"
    "    row.update(ok=True,torch=torch.__version__,\n"
    "               hip=getattr(torch.version,'hip',None),\n"
    "               cuda_available=torch.cuda.is_available())\n"
    "    if torch.cuda.is_available():\n"
    "        row.update(gpu=torch.cuda.get_device_name(0),\n"
    "                   capability=torch.cuda.get_device_capability(0))\n"
    "except Exception as exc:\n"
    "    row.update(ok=False,error=f'{type(exc).__name__}: {exc}'[:500])\n"
    "print(json.dumps(row))\n"
)

# (gate, step name, script or None for install smoke)
STEPS = (
    (1, "gate1-install", None),
    (2, "gate2-op-matrix", "op-dtype-matrix-draft2.py"),
    (3, "gate3-sdpa", "sdpa-probe-draft2.py"),
    (4, "gate4-compile", "compile-probe-draft1.py"),
)

NOT_RUN = {
    5: "perf >=90% vs NVIDIA class: needs stand matrix (CMP-1), no desk tool",
    6: "memory/stability +10% / spread <3%: needs stand soak/OOM run, no desk tool",
    7: "vLLM/diffusers/Transformers unpatched smoke: needs stand + V-1 candidate defaults",
}


def run_step(cmd, log_path, timeout_s):
    start = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout_s)
        code, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        code = 124
        out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = (exc.stderr.decode() if isinstance(exc.stderr, bytes)
               else (exc.stderr or "")) + f"\nTIMEOUT after {timeout_s}s"
    except OSError as exc:
        code, out, err = 127, "", f"{type(exc).__name__}: {exc}"
    log_path.write_text(f"COMMAND: {cmd!r}\nEXIT: {code}\n\nSTDOUT:\n{out}"
                        f"\nSTDERR:\n{err}", encoding="utf-8")
    return code, out, err, time.monotonic() - start


def cell_counts(jsonl_path):
    """(total, ok) over data rows; meta/dry-run header rows excluded.
    A row counts ok only with ok=true; dry-run cell rows have no ok."""
    total = ok = 0
    if not jsonl_path.is_file():
        return 0, 0
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "meta" in row:
            continue
        total += 1
        ok += row.get("ok") is True
    return total, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="orchestration check: probes --dry-run, no GPU claims")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--timeout-s", type=int, default=3600,
                    help="per-step timeout on the stand")
    ap.add_argument("--results-dir", type=Path, default=HERE / "results")
    args = ap.parse_args()

    stamp = f"{dt.date.today().isoformat()}-{platform.node() or 'unknown'}"
    outdir = args.results_dir / f"gate8-{stamp}"
    (outdir / "logs").mkdir(parents=True, exist_ok=True)

    gates = {}
    for gate, name, script in STEPS:
        jsonl = outdir / f"{name}.jsonl"
        jsonl.touch(exist_ok=True)  # summary never points at a missing file
        if script is None:
            cmd = [sys.executable, "-c", INSTALL_SMOKE]
        elif args.dry_run:
            cmd = [sys.executable, str(HERE / script), "--dry-run"]
        else:
            cmd = [sys.executable, str(HERE / script),
                   "--device", args.device, "--out", str(jsonl)]
        code, out, err, dur = run_step(cmd, outdir / "logs" / f"{name}.log",
                                       args.timeout_s)
        if script is None or args.dry_run:
            # smoke prints its JSON row; dry-run probes print meta+cells.
            # Persist stdout as the step JSONL either way (append, never
            # overwrite earlier runs in the same directory).
            with jsonl.open("a", encoding="utf-8") as fh:
                fh.write(out if out.endswith("\n") or not out else out + "\n")
        total, ok = cell_counts(jsonl)
        if args.dry_run:
            # Off-stand the smoke honestly records torch absence in its
            # JSONL row; that is data about this machine, not a gate-1
            # verdict, so dry-run status stays dry-run when steps ran.
            status = "dry-run" if code == 0 else "red"
        elif code != 0 or total == 0 or ok == 0:
            status = "red"
        elif ok < total:
            status = "partial"
        else:
            status = "ok"
        gates[str(gate)] = {"step": name, "status": status, "exit": code,
                            "cells_total": total, "cells_ok": ok,
                            "duration_s": round(dur, 3),
                            "jsonl": jsonl.name}
        print(f"gate {gate} {name}: {status} exit={code} cells {ok}/{total}")

    for gate, reason in NOT_RUN.items():
        gates[str(gate)] = {"status": "not-run", "reason": reason}
    executed_red = any(g["status"] == "red" for g in gates.values())
    summary = {
        "kind": "gate8-runner-draft1",
        "time": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": platform.node() or None,
        "python": sys.version.split()[0],
        "dry_run": args.dry_run,
        "device": None if args.dry_run else args.device,
        "gates": gates,
        "gate8_self": ("runner exists and orchestrates gates 1-4; gate 8 "
                       "closes only when a stand run's JSON+logs land in "
                       "the repo and are second-agent verified"),
        "exceptions": ["RCCL: explicit §1.9 exception until a multi-GPU "
                       "stand exists (Vitalya id381); not covered here"],
        "note": "machine status per gate, not the audit verdict; "
                "partial = human classifies cell errors",
    }
    (outdir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(f"summary: {outdir / 'summary.json'}")
    if args.dry_run:
        # Dry-run success = orchestration worked. A red step in dry-run
        # is a runner/probe defect, so it still fails the check.
        return 1 if executed_red else 0
    return 1 if executed_red else 0


if __name__ == "__main__":
    raise SystemExit(main())
