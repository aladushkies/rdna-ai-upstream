#!/usr/bin/env python3
"""§1.9 op x dtype coverage matrix for RDNA (draft 2, NOT run on GPU yet).

Goal (plan §1.9): for each core op and dtype, record whether it runs on
the HIP device, errors, or silently lands on CPU -- the fallback class
that blocks vLLM/diffusers/Triton above PyTorch. Every cell is data:
ok / error (verbatim, truncated) / output device / ms per call.

Ops: matmul, linear, conv2d, layer_norm, rms_norm, softmax, silu, gelu,
embedding, scaled_dot_product_attention, topk, sort, cumsum, fft_rfft,
index_select, scatter_add. Dtypes: fp32, fp16, bf16, fp8_e4m3 (where the
torch build exposes it; absence is recorded, not assumed).

Usage:
  python3 op-dtype-matrix-draft2.py --list
  python3 op-dtype-matrix-draft2.py --dry-run
  python3 op-dtype-matrix-draft2.py --device cuda --out results/ops.jsonl
On ROCm, torch.cuda is the HIP device. CPU runs validate shapes only;
coverage claims require the GPU stand. torch.compile/Inductor and RCCL
are separate §1.9 probes, not this script.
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

DTYPES = ("fp32", "fp16", "bf16", "fp8_e4m3")
OPS = ("matmul", "linear", "conv2d", "layer_norm", "rms_norm", "softmax",
       "silu", "gelu", "embedding", "scaled_dot_product_attention",
       "topk", "sort", "cumsum", "fft_rfft", "index_select", "scatter_add")


def cells():
    for op, dtype in itertools.product(OPS, DTYPES):
        yield {"op": op, "dtype": dtype}


def meta(torch=None):
    m = {"kind": "op-dtype-matrix-draft2", "host": platform.node() or None,
         "python": sys.version.split()[0],
         "time": dt.datetime.now(dt.timezone.utc).isoformat(),
         "exceptions": ["torch.compile/Inductor: separate probe",
                        "RCCL: separate probe (multi-GPU)"]}
    if torch is not None:
        m["torch"] = torch.__version__
        m["hip"] = getattr(torch.version, "hip", None)
        m["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            m["gpu"] = torch.cuda.get_device_name(0)
            m["capability"] = torch.cuda.get_device_capability(0)
    return m


def build(torch, F, op, dtype, device):
    """Return a zero-arg callable for one cell (inputs pre-made)."""
    g = torch.Generator(device="cpu").manual_seed(20261219)
    def rnd(*shape):
        return torch.randn(*shape, generator=g).to(device, dtype)
    if op == "matmul":
        a, b = rnd(512, 1024), rnd(1024, 512)
        return lambda: a @ b
    if op == "linear":
        x, w = rnd(256, 1024), rnd(512, 1024)
        return lambda: F.linear(x, w)
    if op == "conv2d":
        x, w = rnd(8, 64, 56, 56), rnd(128, 64, 3, 3)
        return lambda: F.conv2d(x, w, padding=1)
    if op == "layer_norm":
        x = rnd(256, 1024)
        return lambda: F.layer_norm(x, (1024,))
    if op == "rms_norm":
        x = rnd(256, 1024)
        if hasattr(F, "rms_norm"):
            return lambda: F.rms_norm(x, (1024,))
        raise RuntimeError("F.rms_norm absent in this torch build")
    if op == "softmax":
        x = rnd(256, 4096)
        return lambda: F.softmax(x, dim=-1)
    if op == "silu":
        x = rnd(256, 4096)
        return lambda: F.silu(x)
    if op == "gelu":
        x = rnd(256, 4096)
        return lambda: F.gelu(x)
    if op == "embedding":
        w = rnd(32000, 1024)
        idx = torch.randint(0, 32000, (256, 128), generator=g).to(device)
        return lambda: F.embedding(idx, w)
    if op == "scaled_dot_product_attention":
        q, k, v = rnd(2, 8, 512, 128), rnd(2, 8, 512, 128), rnd(2, 8, 512, 128)
        return lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if op == "topk":
        x = rnd(256, 4096)
        return lambda: torch.topk(x, 32, dim=-1)
    if op == "sort":
        x = rnd(256, 4096)
        return lambda: torch.sort(x, dim=-1)
    if op == "cumsum":
        x = rnd(256, 4096)
        return lambda: torch.cumsum(x, dim=-1)
    if op == "fft_rfft":
        x = rnd(64, 4096)
        # no dtype cast (Arkady id344): draft1 cast fp16->fp32 but not
        # bf16, masking real per-dtype FFT support; unsupported dtype
        # must surface as an error row, output_dtype tells the story
        return lambda: torch.fft.rfft(x, dim=-1)
    if op == "index_select":
        x = rnd(4096, 1024)
        idx = torch.randint(0, 4096, (512,), generator=g).to(device)
        return lambda: torch.index_select(x, 0, idx)
    if op == "scatter_add":
        x = torch.zeros(1024, 256, device=device, dtype=dtype)
        idx = torch.randint(0, 1024, (4096, 256), generator=g).to(device)
        src = rnd(4096, 256)
        return lambda: x.scatter_add(0, idx, src)
    raise ValueError(op)


def run_cell(torch, F, cell, device, repeats):
    row = dict(cell)
    dtype = {"fp32": torch.float32, "fp16": torch.float16,
             "bf16": torch.bfloat16}.get(cell["dtype"])
    if dtype is None:  # fp8_e4m3
        dtype = getattr(torch, "float8_e4m3fn", None)
        if dtype is None:
            row.update(ok=False,
                       error="torch.float8_e4m3fn absent in this build")
            return row
    try:
        fn = build(torch, F, cell["op"], dtype, device)
        with torch.no_grad():
            out = fn()
            if device != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(repeats):
                out = fn()
            if device != "cpu":
                torch.cuda.synchronize()
            row["ms_per_call"] = (time.perf_counter() - t0) * 1000 / repeats
        outputs = out if isinstance(out, (tuple, list)) else (out,)
        first = outputs[0]
        row["output_device"] = str(first.device)
        row["output_dtype"] = str(first.dtype)
        row["output_devices"] = [str(tensor.device) for tensor in outputs]
        row["cpu_fallback"] = device != "cpu" and any(
            tensor.device.type == "cpu" for tensor in outputs)
        for tensor in outputs:
            if tensor.is_floating_point() or tensor.is_complex():
                values = tensor.cpu()
                if values.dtype == getattr(torch, "float8_e4m3fn", None):
                    values = values.float()
                if not torch.isfinite(values).all().item():
                    raise RuntimeError("Op output contains non-finite values")
        # Numerical reference: rebuild the same seeded inputs on CPU.  This
        # is not a profiler/fallback proof, but it prevents an executed op
        # with meaningless output from being recorded as numerically ok.
        try:
            with torch.no_grad():
                reference = build(torch, F, cell["op"], dtype, "cpu")()
            reference_outputs = reference if isinstance(reference, (tuple, list)) else (reference,)
            if len(reference_outputs) != len(outputs):
                raise RuntimeError("CPU reference output count differs")
            diffs = []
            for actual, expected in zip(outputs, reference_outputs):
                if actual.shape != expected.shape:
                    raise RuntimeError("CPU reference output shape differs")
                a = actual.detach().cpu()
                e = expected.detach().cpu()
                if a.dtype == getattr(torch, "float8_e4m3fn", None):
                    a = a.float()
                if e.dtype == getattr(torch, "float8_e4m3fn", None):
                    e = e.float()
                if a.is_complex() or e.is_complex():
                    diff = (a - e).abs().max().item() if a.numel() else 0.0
                elif a.is_floating_point() or e.is_floating_point():
                    diff = (a.float() - e.float()).abs().max().item() if a.numel() else 0.0
                else:
                    diff = (a.long() - e.long()).abs().max().item() if a.numel() else 0
                diffs.append(float(diff))
            row["reference_device"] = "cpu"
            row["max_abs_diff_vs_cpu_reference"] = max(diffs, default=0.0)
        except Exception as ref_exc:
            row["reference_device"] = None
            row["reference_error"] = f"{type(ref_exc).__name__}: {ref_exc}"[:500]
        row["ok"] = True
    except Exception as exc:
        row["ok"] = False
        row["error"] = f"{type(exc).__name__}: {exc}"[:500]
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
