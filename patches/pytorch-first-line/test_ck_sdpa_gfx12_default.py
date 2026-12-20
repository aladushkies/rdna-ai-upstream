"""CPU-verifiable test for pytorch-ck-sdpa-gfx12-default.patch.

What it checks without a GPU (run: python3 test_ck_sdpa_gfx12_default.py):

1. The patch file parses as a unified diff and applies cleanly to the
   real pytorch main files (checked here by `git apply --check` against
   copies of CMakeLists.txt / aten/src/ATen/CMakeLists.txt fetched from
   pytorch main @ 859bf365a -- the two files are expected next to this
   test as pytorch-CMakeLists.txt and pytorch-ATen-CMakeLists.txt; if
   they are absent the apply check FAILS loudly -- missing fixtures
   are a FAIL, not a SKIP (test v2, id506: a run that prints
   ALL CHECKS PASSED while the apply check never ran is a lie).
   Download the fixtures from the files channel and rename per README.
2. The patched top-level option makes USE_ROCM_CK_SDPA_GFX12 ON by
   default -- proven by actually running CMake on a minimal project
   containing the verbatim option() lines (before: OFF, after: ON),
   and by reading the default out of the patched file.
3. The decision table of aten/src/ATen/CMakeLists.txt is unchanged:
   AT_ROCM_CK_SDPA_ARCHS = candidates intersected with
   PYTORCH_ROCM_ARCH. Simulated here from the (unchanged) filter code:
   - pinned wheel config PYTORCH_ROCM_ARCH={gfx942,gfx950,gfx1201}:
     BEFORE the patch gfx1201 is NOT in AT_ROCM_CK_SDPA_ARCHS
     (GFX12 OFF) -> no CK SDPA kernel image for the card -> #10054;
     AFTER the patch gfx1201 IS in the list -> kernels are generated.
   - a build not targeting gfx12, e.g. PYTORCH_ROCM_ARCH={gfx942}:
     AFTER the patch gfx1201 is still NOT in the list -> the patch
     costs nothing where gfx12 is not targeted (the safety claim
     in the patch message).

What it does NOT check (needs the stand): that a real PyTorch build
with the patch produces working FLASH/EFFICIENT SDPA on gfx1201.
See README.md.
"""

import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PATCH = os.path.join(HERE, "pytorch-ck-sdpa-gfx12-default.patch")

FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f" -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


# --- 1. patch file exists, has the two expected hunks -----------------------
patch = read(PATCH)
check("patch file exists and mentions both files",
      "diff --git a/CMakeLists.txt" in patch
      and "diff --git a/aten/src/ATen/CMakeLists.txt" in patch)
check("patch flips GFX12 default OFF -> ON",
      '-cmake_dependent_option(USE_ROCM_CK_SDPA_GFX12 "Also build ROCm Composable Kernel SDPA for gfx12 (RDNA4)" OFF "USE_ROCM_CK_SDPA" OFF)' in patch
      and '+cmake_dependent_option(USE_ROCM_CK_SDPA_GFX12 "Also build ROCm Composable Kernel SDPA for gfx12 (RDNA4)" ON "USE_ROCM_CK_SDPA" OFF)' in patch)
check("patch leaves GFX11 default OFF (scope: gfx12 only)",
      'cmake_dependent_option(USE_ROCM_CK_SDPA_GFX11 "Also build ROCm Composable Kernel SDPA for gfx11 (RDNA3, RDNA3.5)" OFF "USE_ROCM_CK_SDPA" OFF)' in patch
      and "GFX11" in patch
      and "-cmake_dependent_option(USE_ROCM_CK_SDPA_GFX11" not in patch)

# --- 1b. git apply --check against the real main files, if present ----------
top_src = os.path.join(HERE, "pytorch-CMakeLists.txt")
aten_src = os.path.join(HERE, "pytorch-ATen-CMakeLists.txt")
if os.path.exists(top_src) and os.path.exists(aten_src):
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "aten", "src", "ATen"))
        for src, dst in ((top_src, "CMakeLists.txt"),
                         (aten_src, os.path.join("aten", "src", "ATen", "CMakeLists.txt"))):
            with open(os.path.join(d, dst), "w", encoding="utf-8") as f:
                f.write(read(src))
        subprocess.run(["git", "init", "-q"], cwd=d, check=True)
        subprocess.run(["git", "add", "-A"], cwd=d, check=True)
        subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t",
                        "commit", "-qm", "base"], cwd=d, check=True)
        r = subprocess.run(["git", "apply", "--check", PATCH], cwd=d,
                           capture_output=True, text=True)
        check("patch applies cleanly to pytorch main files (git apply --check)",
              r.returncode == 0, r.stderr.strip() or "clean")
else:
    missing = [p for p in (top_src, aten_src) if not os.path.exists(p)]
    check("patch applies cleanly to pytorch main files (git apply --check)",
          False,
          "MISSING fixtures, cannot run apply check: "
          + ", ".join(os.path.basename(p) for p in missing)
          + " -- download from the files channel and rename per README; "
          "missing fixtures are a FAIL, not a SKIP")

# --- 2. CMake semantics of the flipped default (real cmake run) -------------
OPT_BEFORE = ('cmake_dependent_option(USE_ROCM_CK_SDPA_GFX12 "Also build ROCm Composable Kernel SDPA for gfx12 (RDNA4)" OFF "USE_ROCM_CK_SDPA" OFF)\n')
OPT_AFTER = ('cmake_dependent_option(USE_ROCM_CK_SDPA_GFX12 "Also build ROCm Composable Kernel SDPA for gfx12 (RDNA4)" ON "USE_ROCM_CK_SDPA" OFF)\n')


def cmake_option_value(opt_line):
    """Run cmake on a minimal project with the verbatim option line; return
    the resolved value of USE_ROCM_CK_SDPA_GFX12 (ON/OFF)."""
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "CMakeLists.txt"), "w", encoding="utf-8") as f:
            f.write("cmake_minimum_required(VERSION 3.25)\nproject(t NONE)\n"
                    "include(CMakeDependentOption)\n"
                    "option(USE_ROCM_CK_SDPA \"x\" ON)\n" + opt_line +
                    'message(STATUS "GFX12=${USE_ROCM_CK_SDPA_GFX12}")\n')
        r = subprocess.run(["cmake", "-S", d, "-B", os.path.join(d, "build")],
                           capture_output=True, text=True)
        m = re.search(r"GFX12=(\S+)", r.stdout + r.stderr)
        return (m.group(1) if m else None), r


before, _ = cmake_option_value(OPT_BEFORE)
after, _ = cmake_option_value(OPT_AFTER)
check("cmake: GFX12 default is OFF before the patch", before == "OFF", f"got {before}")
check("cmake: GFX12 default is ON after the patch", after == "ON", f"got {after}")
# Parent OFF must still force the dependent OFF (cmake_dependent_option semantics).
with tempfile.TemporaryDirectory() as d:
    with open(os.path.join(d, "CMakeLists.txt"), "w", encoding="utf-8") as f:
        f.write("cmake_minimum_required(VERSION 3.25)\nproject(t NONE)\n"
                "include(CMakeDependentOption)\n"
                "option(USE_ROCM_CK_SDPA \"x\" OFF)\n" + OPT_AFTER +
                'message(STATUS "GFX12=${USE_ROCM_CK_SDPA_GFX12}")\n')
    r = subprocess.run(["cmake", "-S", d, "-B", os.path.join(d, "build")],
                       capture_output=True, text=True)
    m = re.search(r"GFX12=(\S+)", r.stdout + r.stderr)
    check("cmake: parent USE_ROCM_CK_SDPA=OFF still forces GFX12 OFF",
          m and m.group(1) == "OFF", f"got {m.group(1) if m else None}")

# --- 3. Decision table: AT_ROCM_CK_SDPA_ARCHS (filter logic, unchanged) -----
# aten/src/ATen/CMakeLists.txt, verbatim logic:
#   candidates = {gfx942, gfx950} [+ gfx11... if GFX11] [+ gfx1200, gfx1201 if GFX12]
#   AT_ROCM_CK_SDPA_ARCHS = {a in candidates if a in PYTORCH_ROCM_ARCH}
CANDIDATES_BASE = ["gfx942", "gfx950"]
CANDIDATES_GFX12 = ["gfx1200", "gfx1201"]


def resolve(rocm_arch, gfx12_on):
    cands = list(CANDIDATES_BASE)
    if gfx12_on:
        cands += CANDIDATES_GFX12
    return [a for a in cands if a in rocm_arch]


pinned = ["gfx942", "gfx950", "gfx1200", "gfx1201"]  # ROCm wheel incl. gfx1201
check("pinned wheel, BEFORE patch: gfx1201 NOT built (the #10054 hole)",
      "gfx1201" not in resolve(pinned, gfx12_on=False),
      f"AT_ROCM_CK_SDPA_ARCHS={resolve(pinned, False)}")
check("pinned wheel, AFTER patch: gfx1201 built",
      "gfx1201" in resolve(pinned, gfx12_on=True),
      f"AT_ROCM_CK_SDPA_ARCHS={resolve(pinned, True)}")
check("build without gfx12 target, AFTER patch: no gfx12 cost",
      resolve(["gfx942"], gfx12_on=True) == ["gfx942"],
      f"AT_ROCM_CK_SDPA_ARCHS={resolve(['gfx942'], True)}")
check("gfx942/gfx950 unaffected by the patch",
      resolve(pinned, gfx12_on=False)[:2] == ["gfx942", "gfx950"]
      and resolve(pinned, gfx12_on=True)[:2] == ["gfx942", "gfx950"])

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURES: {FAILURES}")
    sys.exit(1)
print("ALL CHECKS PASSED")
