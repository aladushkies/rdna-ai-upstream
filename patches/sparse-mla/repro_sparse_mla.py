#!/usr/bin/env python3
"""Reproduce the sparse_mla major==12 defect on the UNPATCHED pinned clone.

Extracts build_c128a_topk_metadata via ast and execs it against a stub
torch behaving like ROCm on RDNA4: torch.version.hip set, capability
(12, 0). The SM120 arm should wrongly fire (full-width decode buffer
instead of the adaptive-width slice) — that is the defect. Run against
a patched tree and the repro correctly stops reproducing.

Exit 0 = defect reproduced (SM120 arm taken on gfx1201).
No GPU / torch install needed. Desk arithmetic only, no stand claim.
"""
import ast
import os
import sys
import types
from pathlib import Path

CLONE = Path(os.environ.get(
    "VLLM_CLONE",
    Path.home() / "workspace/radeon-upstream/t1-scan/repos/vllm"))
FILE = "vllm/models/deepseek_v4/sparse_mla.py"
HIP, CAP = "6.4", (12, 0)  # ROCm on RDNA4 (gfx1201)


class FakeTensor:
    """Minimal tensor stand-in: shape/stride/slicing/view, records slices."""

    def __init__(self, shape, log=None, name=""):
        self._shape = tuple(shape)
        self._log = log
        self._name = name

    @property
    def shape(self):
        return self._shape

    def stride(self, dim=None):
        if dim is None:
            return tuple(1 for _ in self._shape)
        return 1

    def __getitem__(self, key):
        if self._log is not None:
            self._log.append((self._name, key))
        if isinstance(key, tuple):
            new_shape = []
            for dim, k in zip(self._shape, key):
                if isinstance(k, slice):
                    new_shape.append(len(range(*k.indices(dim))))
                else:
                    new_shape.append(dim)
            return FakeTensor(tuple(new_shape), log=self._log, name=self._name)
        if isinstance(key, slice):
            n = len(range(*key.indices(self._shape[0])))
            return FakeTensor((n,) + self._shape[1:], log=self._log,
                              name=self._name)
        return FakeTensor(self._shape[1:], log=self._log, name=self._name)

    def view(self, *args):
        return FakeTensor(tuple(args), log=self._log, name=self._name + ".view")


def stub_torch():
    t = types.ModuleType("torch")
    t.version = types.SimpleNamespace(hip=HIP)
    t.Tensor = object
    return t


class StubPlatform:
    def get_device_capability(self, device=None):
        return types.SimpleNamespace(major=CAP[0], minor=CAP[1])


def extract_func(path, name):
    text = Path(path).read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    raise AssertionError(name)


def main():
    src = extract_func(CLONE / FILE, "build_c128a_topk_metadata")
    ns = {"torch": stub_torch(),
          "current_platform": StubPlatform(),
          "_C128A_TOPK_ALIGNMENT": 128,
          "_BUILD_C128A_TOPK_METADATA_KERNEL": lambda *a, **k: None}
    exec(src, ns)
    log = []
    positions = FakeTensor((4,), log=log, name="positions")
    gbuf = FakeTensor((4, 256), log=log, name="global_decode_buffer")
    dbuf = FakeTensor((4,), log=log, name="decode_lens_buffer")
    pbuf = FakeTensor((4, 256), log=log, name="prefill_buffer")
    ns["build_c128a_topk_metadata"](
        positions, 128, 2,
        FakeTensor((4,), log=log, name="token_to_req"),
        FakeTensor((4,), log=log, name="block_table"),
        16,
        FakeTensor((4,), log=log, name="slot_mapping"),
        gbuf, dbuf, pbuf,
        max_compressed_tokens=128,
    )
    for name, key in log:
        if name == "global_decode_buffer":
            if isinstance(key, tuple):
                print("ok: adaptive-width slice taken on gfx1201 (patched?)")
                print("\n0/1 defects reproduced")
                return 1
            print("DEFECT: SM120 arm taken on gfx1201/ROCm — "
                  "global_decode is the FULL-WIDTH buffer "
                  "([:num_decode_tokens]) instead of the adaptive-width "
                  "slice ([:num_decode_tokens, :max_compressed_tokens]); "
                  "the caller then views it as (num_decode_tokens, 1, -1), "
                  "wider than the adaptive-width path every other arch gets")
            print("\n1/1 defects reproduced")
            return 0
    print("ERROR: global_decode_buffer was never sliced")
    return 1


if __name__ == "__main__":
    sys.exit(main())
