#!/usr/bin/env python3
"""Desk test for sparse-mla-hip-guard.patch (T-1 draft 4, finding 1).

No GPU, no torch install needed. The test:
  1. checks the patch applies cleanly to the pinned vLLM clone
     (VLLM_CLONE env, default ~/workspace/radeon-upstream/t1-scan/repos/vllm);
  2. applies it to a temp copy and py_compiles it;
  3. extracts the REAL patched build_c128a_topk_metadata via ast and execs
     it against a stub torch + fake tensors (HIP vs CUDA, RDNA (11,0)/(12,0)
     vs NVIDIA caps), checking which decode-width branch is taken.

Exit 0 = all checks pass. This proves branch behaviour at desk only;
it does NOT prove anything on a ROCm stand (see README, NOT VERIFIED).
"""
import ast
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCH = HERE / "sparse-mla-hip-guard.patch"
CLONE = Path(os.environ.get(
    "VLLM_CLONE",
    Path.home() / "workspace/radeon-upstream/t1-scan/repos/vllm"))
FILE = "vllm/models/deepseek_v4/sparse_mla.py"
PINNED = "6ddf09533610343abc106d27cc8370e9705d6737"

passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
        print(f"PASS {name}")
    else:
        failed += 1
        print(f"FAIL {name}")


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


def stub_torch(hip):
    t = types.ModuleType("torch")
    t.version = types.SimpleNamespace(hip=hip)
    t.Tensor = object
    return t


class StubPlatform:
    def __init__(self, capability):
        self._cap = capability

    def get_device_capability(self, device=None):
        return self._cap


def extract_func(path, name):
    text = Path(path).read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    raise AssertionError(f"{name} not found in {path}")


def branch(hip, capability, patched_path):
    """Run the REAL build_c128a_topk_metadata; return which width branch.

    Returns "full" (SM120 arm: global_decode_buffer[:n]) or "adaptive"
    (global_decode_buffer[:n, :max_compressed_tokens]).

    patched_path is the temp copy inside the /tmp workdir; the harness
    never writes into the package directory (Astra P3, id488).
    """
    log = []
    src = extract_func(patched_path,
                       "build_c128a_topk_metadata")
    cap = (types.SimpleNamespace(major=capability[0], minor=capability[1])
           if capability is not None else None)
    ns = {"torch": stub_torch(hip),
          "current_platform": StubPlatform(cap),
          "_C128A_TOPK_ALIGNMENT": 128,
          "_BUILD_C128A_TOPK_METADATA_KERNEL": lambda *a, **k: None}
    exec(src, ns)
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
            return "adaptive" if isinstance(key, tuple) else "full"
    raise AssertionError("global_decode_buffer was never sliced")


def main():
    check("patch file exists", PATCH.is_file())
    check("pinned clone exists", (CLONE / ".git").exists())
    head = subprocess.run(["git", "-C", str(CLONE), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    print(f"clone HEAD {head}")
    check("clone HEAD is pinned 6ddf0953", head == PINNED)
    r = subprocess.run(["git", "-C", str(CLONE), "apply", "--check", str(PATCH)],
                       capture_output=True, text=True)
    check("git apply --check on pinned clone", r.returncode == 0)

    tmp = Path(tempfile.mkdtemp(prefix="sparse-mla-"))
    try:
        dst = tmp / FILE
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(CLONE / FILE, dst)
        r = subprocess.run(["git", "apply", "-p1", str(PATCH)], cwd=tmp,
                           capture_output=True, text=True)
        check("patch applies to temp copy", r.returncode == 0)
        try:
            py_compile.compile(str(dst),
                               cfile=str(tmp / "sparse_mla.pyc"),
                               doraise=True)
            check(f"py_compile {FILE}", True)
        except Exception as e:
            check(f"py_compile {FILE} ({e})", False)
        check("hip check present in patched file",
              "torch.version.hip is None" in dst.read_text())
        # The branch test execs the patched function from the temp copy
        # inside /tmp — no file is written into the package directory.
        check("HIP (12,0) gfx1201 -> adaptive width",
              branch("6.4", (12, 0), dst) == "adaptive")
        check("CUDA (12,0) SM120 -> full width (preserved)",
              branch(None, (12, 0), dst) == "full")
        check("HIP (11,0) gfx1101 -> adaptive width",
              branch("6.4", (11, 0), dst) == "adaptive")
        check("CUDA (10,0) -> adaptive width",
              branch(None, (10, 0), dst) == "adaptive")
        check("CUDA (9,0) -> adaptive width",
              branch(None, (9, 0), dst) == "adaptive")
        check("capability None -> adaptive width",
              branch(None, None, dst) == "adaptive")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
