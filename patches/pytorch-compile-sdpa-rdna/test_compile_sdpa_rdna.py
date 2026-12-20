#!/usr/bin/env python3
"""Desk test: gfx11 CK SDPA default ON + sdp_utils CK sanity checks.

No GPU, no torch. Applies first-line patch (gfx12) then this package's
gfx11 patch to the pinned CMake fixtures, and the sdp_utils patch to the
pinned sdp_utils.cpp fixture, in a temp tree. Loud FAIL (exit 1) if any
fixture/patch is missing -- never a silent skip.
"""
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
FIRST = HERE.parent / "pytorch-first-line"
FAILURES = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        FAILURES.append(name)


def main():
    gfx11_patch = HERE / "pytorch-ck-sdpa-gfx11-default.patch"
    sanity_patch = HERE / "pytorch-sdp-utils-ck-sanity.patch"
    sdp_fixture = HERE / "pytorch-sdp_utils.cpp"
    cmake_fixture = FIRST / "pytorch-CMakeLists.txt"
    aten_fixture = FIRST / "pytorch-ATen-CMakeLists.txt"
    first_patch = FIRST / "pytorch-ck-sdpa-gfx12-default.patch"
    for f in (gfx11_patch, sanity_patch, sdp_fixture, cmake_fixture,
              aten_fixture, first_patch):
        check(f"exists: {f.name}", f.is_file())
    if FAILURES:
        print("MISSING fixtures/patches -- loud FAIL")
        return 1

    check("sdp fixture still has both TODO sanity stubs",
          sdp_fixture.read_text().count("TODO: Flesh out sanity checks") == 2)
    check("sanity patch removes TODO, adds hasCKSDPA+ckSDPASupported x2",
          sanity_patch.read_text().count("ckSDPASupported()") >= 2
          and sanity_patch.read_text().count("hasCKSDPA()") >= 2)

    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        (root / "aten/src/ATen/native/transformers/cuda").mkdir(parents=True)
        shutil.copy(cmake_fixture, root / "CMakeLists.txt")
        shutil.copy(aten_fixture, root / "aten/src/ATen/CMakeLists.txt")
        shutil.copy(sdp_fixture,
                    root / "aten/src/ATen/native/transformers/cuda/sdp_utils.cpp")

        def apply(patch):
            return subprocess.run(["git", "apply", str(patch)], cwd=root,
                                  capture_output=True, text=True).returncode

        check("first-line gfx12 patch applies to fixtures", apply(first_patch) == 0)
        check("gfx11 patch applies on top of first-line", apply(gfx11_patch) == 0)
        check("sdp_utils sanity patch applies to fixture", apply(sanity_patch) == 0)

        cmake = (root / "CMakeLists.txt").read_text()
        for opt in ("USE_ROCM_CK_SDPA_GFX11", "USE_ROCM_CK_SDPA_GFX12"):
            m = re.search(rf'cmake_dependent_option\({opt} "[^"]*" (ON|OFF)', cmake)
            check(f"{opt} default ON after patches", bool(m) and m.group(1) == "ON")
        check("parent USE_ROCM_CK_SDPA still gates both (dependent option)",
              cmake.count('"USE_ROCM_CK_SDPA" OFF)') >= 2)

        sdp = (root / "aten/src/ATen/native/transformers/cuda/sdp_utils.cpp").read_text()
        check("no TODO sanity stub left after patch",
              "TODO: Flesh out sanity checks" not in sdp)
        check("both hardware checks gate CK on compiled kernels",
              sdp.count("!at::Context::hasCKSDPA() || !at::Context::ckSDPASupported()") == 2)
        check("CK gate returns false (fallback), not crash/true",
              sdp.count("attention (CK) was not compiled") == 2)

    # Decision table: candidate archs intersect PYTORCH_ROCM_ARCH.
    def built(wheel_archs, gfx11, gfx12):
        cand = {"gfx942", "gfx950"}
        if gfx11:
            cand |= {"gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151"}
        if gfx12:
            cand |= {"gfx1200", "gfx1201"}
        return cand & set(wheel_archs)

    wheel = ["gfx942", "gfx950", "gfx1101", "gfx1201"]
    check("before: RDNA wheel builds no gfx1101/gfx1201 CK kernels",
          built(wheel, False, False) == {"gfx942", "gfx950"})
    check("after first-line+gfx11: gfx1101 and gfx1201 built",
          built(wheel, True, True) == {"gfx942", "gfx950", "gfx1101", "gfx1201"})
    check("Instinct-only wheel pays no RDNA cost after patches",
          built(["gfx942", "gfx950"], True, True) == {"gfx942", "gfx950"})

    if FAILURES:
        print(f"{len(FAILURES)} FAILURES")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
