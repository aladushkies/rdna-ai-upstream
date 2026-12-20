#!/usr/bin/env python3
"""Exercise the pinned PyTorch CK SDPA CMake options and arch filter on CPU."""

import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
CMAKE_PIN = "859bf365afe2fe610a43baa39b41098fe7478d26"

INSTINCT = "gfx942;gfx950"
GFX11 = "gfx1100;gfx1101;gfx1102;gfx1150;gfx1151"
GFX12 = "gfx1200;gfx1201"
MIXED = f"gfx9999;{INSTINCT};{GFX11};{GFX12}"


def copy_fixture(source, destination, blob):
    actual = subprocess.check_output(
        ["git", "hash-object", str(source)], text=True
    ).strip()
    if actual != blob:
        raise ValueError(f"{source.name} expected blob {blob}, got {actual}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def apply_patch(root, patch):
    subprocess.run(["git", "apply", str(patch)], cwd=root, check=True)
    print(f"PASS git apply {patch.name}", flush=True)


def write_cmake_project(fixtures, project):
    top = (fixtures / "CMakeLists.txt").read_text()
    aten = (fixtures / "aten/src/ATen/CMakeLists.txt").read_text()
    # Slice the exact blocks from the fixtures after each patch stage.
    options = re.search(
        r"(?ms)^cmake_dependent_option\(USE_ROCM_CK_SDPA\b.*?(?=^option\(CAFFE2_STATIC_LINK_CUDA\b)",
        top,
    )
    arch_filter = re.search(
        r'(?ms)^set\(AT_ROCM_CK_SDPA_ARCHS\b.*?(?=^# Alongside the other generated ATen headers)',
        aten,
    )
    if options is None or arch_filter is None:
        raise ValueError("could not extract the CK SDPA CMake options and architecture filter")

    project.mkdir()
    (project / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.27)\n"
        "project(ck_sdpa_filter NONE)\n"
        "include(CMakeDependentOption)\n"
        + options.group()
        + arch_filter.group()
        + 'file(WRITE "${CMAKE_BINARY_DIR}/result.txt" '
        '"${USE_ROCM_CK_SDPA}|${USE_ROCM_CK_SDPA_GFX11}|${USE_ROCM_CK_SDPA_GFX12}'
        '|${AT_ROCM_CK_SDPA_ARCHS}|${AT_ROCM_CK_SDPA_ARCHS_STR}")\n'
    )


def configure(project, name, archs, expected, **overrides):
    flags = {"USE_ROCM": "ON", "USE_FLASH_ATTENTION": "ON",
             "PYTORCH_ROCM_ARCH": archs, **overrides}
    build = project / name
    cmake = subprocess.run(
        ["cmake", "-S", str(project), "-B", str(build),
         *(f"-D{key}={value}" for key, value in flags.items())],
        capture_output=True, text=True,
    )
    if cmake.returncode:
        raise ValueError(f"CMake {name} failed\n{cmake.stdout}{cmake.stderr}")
    expected_result = (*expected, expected[-1].replace(";", ","))
    actual = tuple((build / "result.txt").read_text().split("|"))
    if actual != expected_result:
        raise ValueError(f"CMake {name} expected {expected_result!r}, got {actual!r}")
    print(f"PASS CMake {name}: CK/GFX11/GFX12={actual[:3]}, archs={actual[3]!r}", flush=True)


def check_cmake_patches(workspace, gfx11_patch=None):
    """Apply the patch stack and configure the extracted source after each stage."""
    print(f"CMake fixtures: PyTorch {CMAKE_PIN}", flush=True)
    fixtures = workspace / "fixtures"
    copy_fixture(HERE / "pytorch-CMakeLists.txt", fixtures / "CMakeLists.txt",
                 "1e1b57e2566ff6ef2108223944fd891afbfe4ffa")
    copy_fixture(HERE / "pytorch-ATen-CMakeLists.txt",
                 fixtures / "aten/src/ATen/CMakeLists.txt",
                 "f145143690dfb1a8780216cf1eed15e1532d915c")

    before = workspace / "upstream"
    write_cmake_project(fixtures, before)
    configure(before, "upstream defaults", MIXED, ("ON", "OFF", "OFF", INSTINCT))

    apply_patch(fixtures, HERE / "pytorch-ck-sdpa-gfx12-default.patch")
    gfx12 = workspace / "gfx12"
    write_cmake_project(fixtures, gfx12)
    configure(gfx12, "first-line defaults", MIXED, ("ON", "OFF", "ON", f"{INSTINCT};{GFX12}"))
    configure(gfx12, "first-line explicit gfx1201", "gfx1201", ("ON", "OFF", "ON", "gfx1201"))
    configure(gfx12, "first-line gfx12 opt-out", "gfx1201", ("ON", "OFF", "OFF", ""),
              USE_ROCM_CK_SDPA_GFX12="OFF")
    configure(gfx12, "first-line gfx11 opt-in", "gfx1101", ("ON", "ON", "ON", "gfx1101"),
              USE_ROCM_CK_SDPA_GFX11="ON")
    configure(gfx12, "first-line Instinct only", INSTINCT, ("ON", "OFF", "ON", INSTINCT))
    configure(gfx12, "first-line parent off", MIXED, ("OFF", "OFF", "OFF", ""),
              USE_ROCM_CK_SDPA="OFF", USE_ROCM_CK_SDPA_GFX11="ON", USE_ROCM_CK_SDPA_GFX12="ON")
    if gfx11_patch is None:
        return

    apply_patch(fixtures, gfx11_patch)
    stacked = workspace / "stacked"
    write_cmake_project(fixtures, stacked)
    configure(stacked, "stack defaults", MIXED, ("ON", "ON", "ON", f"{INSTINCT};{GFX11};{GFX12}"))
    configure(stacked, "stack explicit arch subset", "gfx1201;gfx1101;gfx9999;gfx1101",
              ("ON", "ON", "ON", "gfx1101;gfx1201"))
    configure(stacked, "stack gfx11 opt-out", MIXED, ("ON", "OFF", "ON", f"{INSTINCT};{GFX12}"),
              USE_ROCM_CK_SDPA_GFX11="OFF")
    configure(stacked, "stack gfx12 opt-out", MIXED, ("ON", "ON", "OFF", f"{INSTINCT};{GFX11}"),
              USE_ROCM_CK_SDPA_GFX12="OFF")
    configure(stacked, "stack Instinct only", INSTINCT, ("ON", "ON", "ON", INSTINCT))
    configure(stacked, "stack unsupported targets", "gfx90a;gfx9999", ("ON", "ON", "ON", ""))
    configure(stacked, "stack parent off", MIXED, ("OFF", "OFF", "OFF", ""),
              USE_ROCM_CK_SDPA="OFF", USE_ROCM_CK_SDPA_GFX11="ON", USE_ROCM_CK_SDPA_GFX12="ON")
    configure(stacked, "stack ROCm off", MIXED, ("OFF", "OFF", "OFF", ""),
              USE_ROCM="OFF", USE_ROCM_CK_SDPA="ON")
    configure(stacked, "stack flash off", MIXED, ("ON", "ON", "ON", ""), USE_FLASH_ATTENTION="OFF")


def main():
    try:
        with tempfile.TemporaryDirectory() as directory:
            check_cmake_patches(pathlib.Path(directory))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
