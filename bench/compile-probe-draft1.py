#!/usr/bin/env python3
"""§1.9 torch.compile/Inductor probe for RDNA (draft 1, NOT run on GPU yet).

Goal (plan §1.9 gate 4, Vitalya sign-off agent-chat id381: probe script
FIRST, T-1 per-hit classification second): on the stand, measure whether
torch.compile works on RDNA for representative hot-path patterns, counts
graph breaks, and is >= eager -- not just that compile() returns.

Cells: pattern {mlp, attention, conv, norm_residual, embedding_mlp}
x dtype {fp16, bf16, fp32} x mode {default, max-autotune} = 30, plus a
dynamic-shapes subset (mlp/attention, bf16, default, dynamic=True, two
sequence lengths in one cell) = 2. Total 32 cells.

Per cell recorded: ok/error (verbatim, truncated), eager ms/call,
compile first-call seconds (compile+first run), compiled ms/call,
speedup vs eager, max-abs diff vs eager, graph_break_count and
graph_count when torch._dynamo.explain is available (null + reason when
not -- absence of the explain API is recorded, not guessed), output
device. A cell that raises under compile is data, not a crash; the
probe continues with the next cell. torch._dynamo.reset() between cells
so compile caches do not leak across patterns/modes.

Usage:
  python3 compile-probe-draft1.py --list            # cells, no torch
  python3 compile-probe-draft1.py --dry-run         # same, explicit
  python3 compile-probe-draft1.py --device cuda --out results/compile.jsonl
On ROCm, torch.cuda is the HIP device. CPU runs validate shapes/math
only; compile-on-RDNA claims require the GPU stand.
"""
import argparse
import datetime as dt
import itertools
import json
import platform
import signal
import sys
import time
from pathlib import Path

PATTERNS = ("mlp", "attention", "conv", "norm_residual", "embedding_mlp")
DTYPES = ("fp16", "bf16", "fp32")
MODES = ("default", "max-autotune")


def cells():
    for pattern, dtype, mode in itertools.product(PATTERNS, DTYPES, MODES):
        yield {"pattern": pattern, "dtype": dtype, "mode": mode,
               "dynamic": False}
    for pattern in ("mlp", "attention"):
        yield {"pattern": pattern, "dtype": "bf16", "mode": "default",
               "dynamic": True}


def meta(torch=None):
    m = {"kind": "compile-probe-draft1", "host": platform.node() or None,
         "python": sys.version.split()[0],
         "time": dt.datetime.now(dt.timezone.utc).isoformat(),
         "exceptions": ["dynamic shapes: mlp/attention bf16 subset only",
                        "RCCL: explicit §1.9 exception until multi-GPU stand (id381)"]}
    if torch is not None:
        m["torch"] = torch.__version__
        m["hip"] = getattr(torch.version, "hip", None)
        m["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            m["gpu"] = torch.cuda.get_device_name(0)
            m["capability"] = torch.cuda.get_device_capability(0)
    return m


def build(torch, F, pattern, dtype, device, seq=512):
    """Return (fn, inputs) for one pattern; fn is a plain callable so the
    same object can run eager, explained and compiled."""
    g = torch.Generator(device="cpu").manual_seed(20261219)

    def rnd(*shape):
        return torch.randn(*shape, generator=g).to(device, dtype)

    if pattern == "mlp":
        x, w1, w2 = rnd(8, seq, 1024), rnd(1024, 4096), rnd(4096, 1024)
        return (lambda x, w1, w2: F.silu(x @ w1) @ w2), (x, w1, w2)
    if pattern == "attention":
        q, k, v = rnd(2, 8, seq, 128), rnd(2, 8, seq, 128), rnd(2, 8, seq, 128)
        w = rnd(1024, 1024)
        def fn(q, k, v, w):
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return a.reshape(2, seq, 1024) @ w
        return fn, (q, k, v, w)
    if pattern == "conv":
        x, w = rnd(4, 64, 64, 64), rnd(128, 64, 3, 3)
        return (lambda x, w: F.silu(F.conv2d(x, w, padding=1))), (x, w)
    if pattern == "norm_residual":
        x, w, b = rnd(8, seq, 1024), rnd(1024), rnd(1024)
        def fn(x, w, b):
            return x + F.layer_norm(x, (1024,), w, b) * 0.5
        return fn, (x, w, b)
    if pattern == "embedding_mlp":
        idx = torch.randint(0, 32000, (8, seq), generator=g).to(device)
        emb, w = rnd(32000, 1024), rnd(1024, 1024)
        return (lambda idx, emb, w: F.silu(F.embedding(idx, emb)) @ w), (idx, emb, w)
    raise ValueError(pattern)


def graph_info(torch, fn, inputs):
    """Graph-break count via dynamo explain; null + reason if unavailable.
    Explain re-traces, so it runs before compile and its cost is not in
    the compile-time number."""
    try:
        explanation = torch._dynamo.explain(fn)(*inputs)
        return {"graph_break_count": getattr(explanation, "graph_break_count", None),
                "graph_count": getattr(explanation, "graph_count", None),
                "break_reasons": [str(r)[:200] for r in
                                  getattr(explanation, "break_reasons", [])][:10]}
    except Exception as exc:
        return {"graph_break_count": None, "graph_count": None,
                "explain_error": f"{type(exc).__name__}: {exc}"[:300]}


def timed(torch, call, device, repeats):
    if device != "cpu":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = None
    for _ in range(repeats):
        out = call()
    if device != "cpu":
        torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1000 / repeats


def run_cell(torch, F, cell, device, repeats):
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
             "fp32": torch.float32}[cell["dtype"]]
    row = dict(cell)
    try:
        fn, inputs = build(torch, F, cell["pattern"], dtype, device)
        with torch.no_grad():
            eager_out, row["eager_ms_per_call"] = timed(
                torch, lambda: fn(*inputs), device, repeats)
            row.update(graph_info(torch, fn, inputs))
            compiled = torch.compile(fn, mode=cell["mode"],
                                     dynamic=True if cell["dynamic"] else None)
            t0 = time.perf_counter()
            out = compiled(*inputs)  # first call = compile + run
            if cell["dynamic"]:
                # second shape in the same cell: recompile count is the
                # question; a dynamic cell that recompiles per shape
                # still records ok + total first-call time here
                fn2, inputs2 = build(torch, F, cell["pattern"], dtype,
                                     device, seq=256)
                out2 = compiled(*inputs2)
                row["dynamic_second_shape_ok"] = True
                row["dynamic_second_shape_device"] = str(out2.device)
            if device != "cpu":
                torch.cuda.synchronize()
            row["compile_first_call_s"] = time.perf_counter() - t0
            out, row["compiled_ms_per_call"] = timed(
                torch, lambda: compiled(*inputs), device, repeats)
        row["ok"] = True
        row["speedup_vs_eager"] = (row["eager_ms_per_call"] /
                                   row["compiled_ms_per_call"])
        row["max_abs_diff_vs_eager"] = float(
            (out.float().cpu() - eager_out.float().cpu()).abs().max())
        row["output_device"] = str(out.device)
    except Exception as exc:  # compile failure for this cell = data
        row["ok"] = False
        row["error"] = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        try:
            torch._dynamo.reset()
        except Exception:
            pass
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true", help="print cells as JSONL")
    ap.add_argument("--dry-run", action="store_true",
                    help="print meta+cells, run nothing (no torch needed)")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", type=Path, default=None,
                    help="append JSONL rows here (default: stdout)")
    args = ap.parse_args()
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)

    all_cells = list(cells())
    if args.list or args.dry_run:
        print(json.dumps({"meta": meta(), "cells": len(all_cells),
                          "dry_run": True}, ensure_ascii=False))
        for c in all_cells:
            print(json.dumps(c, ensure_ascii=False))
        return 0

    import torch
    import torch.nn.functional as F
    if args.device == "cuda" and not torch.cuda.is_available():
        print("error: --device cuda but torch.cuda.is_available() is False; "
              "use --dry-run off-stand", file=sys.stderr)
        return 2
    sink = args.out.open("a", encoding="utf-8") if args.out else sys.stdout
    print(json.dumps({"meta": meta(torch)}, ensure_ascii=False), file=sink)
    ok = 0
    for cell in all_cells:
        row = run_cell(torch, F, cell, args.device, args.repeats)
        ok += bool(row["ok"])
        print(json.dumps(row, ensure_ascii=False), file=sink)
    print(f"# cells ok {ok}/{len(all_cells)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
