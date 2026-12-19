#!/usr/bin/env python3
"""Bench matrix runner skeleton.

Reads matrix.json, runs each cell command, appends JSONL records with
stack metadata. Fill in per-engine command construction on the stand.
"""
import argparse
import datetime
import json
import pathlib
import platform
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def stack_metadata() -> dict:
    return {
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        # TODO on stand: rocm version, driver, gpu model, engine commits
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=str(HERE / "matrix.json"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    matrix = json.loads(pathlib.Path(args.matrix).read_text())
    engines = {e["name"]: e["command"] for e in matrix["engines"]}
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.date.today().isoformat()
    out_path = out_dir / f"{stamp}-{platform.node()}.jsonl"

    for cell in matrix["cells"]:
        record = {
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "cell": cell,
            "stack": stack_metadata(),
            "command": engines.get(cell["engine"], ""),
            "status": "dry-run" if args.dry_run else "not-implemented",
        }
        print(json.dumps(record, ensure_ascii=False))
        if not args.dry_run:
            # TODO: subprocess.run(cell command, capture JSON, merge metrics)
            with out_path.open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
