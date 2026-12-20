#!/usr/bin/env python3
"""Desk test for ssm-state-quant-rint.patch (NOT VERIFIED on stand).

- git apply --check against pinned vLLM clone; apply to temp copy
- py_compile patched file
- patched file: no PTX / no inline_asm, tldevice imported + rint used,
  FP8 branch untouched
- rounding semantics: Python round() is round-half-even on floats,
  same contract as cvt.rni / libdevice rint in default mode; verify
  the clamp->rint->int8 pipeline table incl. half-even ties and
  boundaries (values already clamped to [-127, 127] in-kernel).
"""
import ast
import math
import os
import pathlib
import py_compile
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
PATCH = HERE / "ssm-state-quant-rint.patch"
CLONE = pathlib.Path(os.environ.get(
    "VLLM_CLONE",
    os.path.expanduser("~/workspace/radeon-upstream/t1-scan/repos/vllm")))
REL = "vllm/model_executor/layers/mamba/ops/ssm_state_quantization.py"

passed = failed = 0


def check(name, ok):
    global passed, failed
    print(("PASS " if ok else "FAIL ") + name)
    if ok:
        passed += 1
    else:
        failed += 1


check("patch file exists", PATCH.exists())
check("pinned clone exists", (CLONE / ".git").exists())
head = subprocess.run(["git", "-C", str(CLONE), "rev-parse", "HEAD"],
                      capture_output=True, text=True).stdout.strip()
print("clone HEAD", head)
check("clone HEAD is pinned 6ddf0953", head.startswith("6ddf0953"))
r = subprocess.run(["git", "-C", str(CLONE), "apply", "--check", str(PATCH)],
                   capture_output=True, text=True)
check("git apply --check on pinned clone", r.returncode == 0)

tmp = tempfile.mkdtemp()
try:
    dst = pathlib.Path(tmp) / REL
    dst.parent.mkdir(parents=True)
    shutil.copy(CLONE / REL, dst)
    r = subprocess.run(["git", "apply", "-p1", str(PATCH)], cwd=tmp,
                       capture_output=True, text=True)
    check("patch applies to temp copy", r.returncode == 0)
    py_compile.compile(str(dst), doraise=True)
    check("py_compile patched file", True)
    src = dst.read_text()
    check("no PTX cvt.rni left", "cvt.rni" not in src.split("# Round")[0]
          and src.count("cvt.rni") == 1)  # only in explanatory comment
    check("no inline_asm_elementwise left", "inline_asm" not in src)
    check("tldevice imported", "tl, tldevice, triton" in src)
    check("rint lowering present", "tldevice.rint(quantized).to(tl.int8)" in src)
    check("FP8 branch untouched",
          'quantized.to(tl.float8e4nv, fp_downcast_rounding="rtne")' in src)
    tree = ast.parse(src)
    check("ast parses, kernel fn present",
          any(isinstance(n, ast.FunctionDef) and n.name == "_quantize_checkpoint"
              for n in ast.walk(tree)))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

# tldevice namespace is the portable one: exported by vllm.triton_utils
# and already used from AMD code (beam/amd) in the pinned clone.
tu = (CLONE / "vllm/triton_utils/__init__.py").read_text()
check("tldevice = triton.language.extra.libdevice",
      "import triton.language.extra.libdevice as tldevice" in tu)
amd = (CLONE / "vllm/models/beam/amd/activation.py").read_text()
check("tldevice used from AMD code in-tree",
      "from vllm.triton_utils import tldevice as libdevice" in amd)
nvidia = (CLONE / "vllm/models/qwen3_5/nvidia/ops/"
          "fused_norm_quant.py").read_text()
check("libdevice.rint precedent in-tree", "libdevice.rint(" in nvidia)

# Semantics table: clamp [-127,127] -> round-half-even -> int8.
# cvt.rni.s32.f32 and libdevice rint (default mode) share this contract.
cases = [(0.0, 0), (0.4, 0), (0.5, 0), (1.5, 2), (2.5, 2), (3.5, 4),
         (-0.5, 0), (-1.5, -2), (-2.5, -2), (126.5, 126), (127.0, 127),
         (-126.5, -126), (-127.0, -127), (42.49, 42), (42.51, 43)]
for x, want in cases:
    clamped = min(max(x, -127.0), 127.0)
    got = int(round(clamped))  # round-half-even, integral float
    check(f"rint pipeline {x} -> {want}", got == want
          and math.isfinite(clamped))

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
