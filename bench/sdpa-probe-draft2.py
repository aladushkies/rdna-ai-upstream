#!/usr/bin/env python3
"""§1.9 SDPA backend probe for RDNA (draft 2, NOT run on GPU yet).

Goal (plan §1.9 gate 3): prove which SDPA backend is *actually selected*
on RDNA for target head_dim/dtype -- flash / mem-efficient / math -- not
just that SDPA returns a result via the math fallback.

Method: force each backend in turn (torch.nn.attention.sdpa_kernel when
available, else the legacy torch.backends.cuda.sdp_kernel flags), run
F.scaled_dot_product_attention, and record ok/error, timing and max-abs
diff vs a float32 math reference. A backend that raises under forcing is
recorded as unavailable for that cell -- that is a result, not a crash.

Cells: head_dim {64,128,256} x dtype {fp16,bf16,fp32} x causal {F,T}
x GQA {off,on} x backend {flash,mem_efficient,math,cudnn} = 144, plus
a sliding-window subset (draft 2): head_dim {64,128} x dtype {fp16,bf16}
x causal x GQA {off,on} x backend x window=128 = 32, total 176. SDPA has
no window parameter, so the subset passes an explicit float attn_mask
(0 allowed / -inf blocked, is_causal off); a backend that rejects
attn_mask under forcing is recorded as unavailable -- that is the data.

Usage:
  python3 sdpa-probe-draft2.py --list            # print cells, no torch
  python3 sdpa-probe-draft2.py --dry-run         # same, explicit no-run
  python3 sdpa-probe-draft2.py --device cuda --out results/sdpa.jsonl
On ROCm, torch.cuda is the HIP device. CPU runs only validate the math
path; backend availability claims require the GPU stand.
"""
import argparse
import datetime as dt
import inspect
import itertools
import json
import math
import platform
import signal
import sys
import time
from pathlib import Path

HEAD_DIMS = (64, 128, 256)
DTYPES = ("fp16", "bf16", "fp32")
BACKENDS = ("flash", "mem_efficient", "math", "cudnn")
BATCH, HEADS, SEQ = 2, 8, 512


def cells():
    for hd, dtype, causal, gqa, backend in itertools.product(
            HEAD_DIMS, DTYPES, (False, True), (False, True), BACKENDS):
        yield {"head_dim": hd, "dtype": dtype, "causal": causal,
               "gqa": gqa, "backend": backend, "window": None,
               "batch": BATCH, "heads": HEADS, "seq": SEQ}
    # sliding-window subset: mask support per backend is the question,
    # not the full cross product (fp32/head_dim 256 add no mask signal)
    for hd, dtype, gqa, backend in itertools.product(
            (64, 128), ("fp16", "bf16"), (False, True), BACKENDS):
        yield {"head_dim": hd, "dtype": dtype, "causal": True,
               "gqa": gqa, "backend": backend, "window": 128,
               "batch": BATCH, "heads": HEADS, "seq": SEQ}


def meta(torch=None):
    m = {"kind": "sdpa-probe-draft2", "host": platform.node() or None,
         "python": sys.version.split()[0],
         "time": dt.datetime.now(dt.timezone.utc).isoformat(),
         "exceptions": ["sliding-window: subset only (window=128, head_dim 64/128, fp16/bf16)"]}
    if torch is not None:
        m["torch"] = torch.__version__
        m["hip"] = getattr(torch.version, "hip", None)
        m["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            m["gpu"] = torch.cuda.get_device_name(0)
            m["capability"] = torch.cuda.get_device_capability(0)
    return m


def run_cell(torch, F, cell, device, repeats):
    def window_mask(mask_dtype, mask_device):
        # float additive mask: 0 = attend, -inf = blocked; causal window
        # allows j <= i and i - j < window (unambiguous vs bool masks)
        i = torch.arange(SEQ).unsqueeze(1)
        j = torch.arange(SEQ).unsqueeze(0)
        allowed = (j <= i) & (i - j < cell["window"])
        mask = torch.zeros(SEQ, SEQ, dtype=mask_dtype)
        mask[~allowed] = float("-inf")
        return mask.to(mask_device)

    def call():
        return F.scaled_dot_product_attention(q, k, v, **kwargs)

    row = dict(cell)
    try:
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                 "fp32": torch.float32}[cell["dtype"]]
        kv_heads = HEADS // 4 if cell["gqa"] else HEADS
        g = torch.Generator(device="cpu").manual_seed(20261219)
        shape_q = (BATCH, HEADS, SEQ, cell["head_dim"])
        shape_kv = (BATCH, kv_heads, SEQ, cell["head_dim"])
        q = torch.randn(shape_q, generator=g).to(device, dtype)
        k = torch.randn(shape_kv, generator=g).to(device, dtype)
        v = torch.randn(shape_kv, generator=g).to(device, dtype)
        if cell.get("window"):
            kwargs = {"attn_mask": window_mask(dtype, device)}
        else:
            kwargs = {"is_causal": cell["causal"]}
        if cell["gqa"]:
            kwargs["enable_gqa"] = True

        # float32 math reference on CPU for the diff check; inside try so
        # a reference failure is an error row, not a crash (Arkady id344)
        try:
            with torch.no_grad(), backend_context(torch, "math"):
                if cell.get("window"):
                    ref_kwargs = {"attn_mask": window_mask(
                        torch.float32, "cpu")}
                else:
                    ref_kwargs = {"is_causal": cell["causal"]}
                if cell["gqa"]:
                    ref_kwargs["enable_gqa"] = True
                ref = F.scaled_dot_product_attention(
                    q.cpu().float(), k.cpu().float(), v.cpu().float(),
                    **ref_kwargs)
                if not torch.isfinite(ref).all().item():
                    raise RuntimeError("reference contains non-finite values")
        except Exception as exc:
            raise RuntimeError(f"fp32 reference failed: {exc}") from exc
        ctx = backend_context(torch, cell["backend"])
        with torch.no_grad(), ctx:
            out = call()  # warmup / availability check
            if device != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(repeats):
                out = call()
            if device != "cpu":
                torch.cuda.synchronize()
            row["ms_per_call"] = (time.perf_counter() - t0) * 1000 / repeats
        difference = float((out.cpu().float() - ref).abs().max())
        if not math.isfinite(difference):
            raise RuntimeError("SDPA output or difference from FP32 math is non-finite")
        row["max_abs_diff_vs_fp32_math"] = difference
        row["output_device"] = str(out.device)
        row["ok"] = True
    except Exception as exc:  # backend unavailable for this cell = data
        row["ok"] = False
        row["error"] = f"{type(exc).__name__}: {exc}"[:500]
    return row


def backend_context(torch, backend):
    """Force one SDPA backend; raise if the API cannot express it."""
    enum_names = {"flash": "FLASH_ATTENTION", "mem_efficient": "EFFICIENT_ATTENTION",
                  "math": "MATH", "cudnn": "CUDNN_ATTENTION"}
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        selected = getattr(SDPBackend, enum_names[backend])
    except (ImportError, AttributeError):
        pass
    else:
        return sdpa_kernel([selected])
    flags = {"flash": "enable_flash", "mem_efficient": "enable_mem_efficient",
             "math": "enable_math", "cudnn": "enable_cudnn"}
    legacy = getattr(torch.backends.cuda, "sdp_kernel", None)
    if legacy is not None:
        parameters = inspect.signature(legacy).parameters
        if flags[backend] in parameters:
            return legacy(**{flag: name == backend for name, flag in flags.items()
                             if flag in parameters})
    raise RuntimeError(f"no SDPA API for forcing {backend}")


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
