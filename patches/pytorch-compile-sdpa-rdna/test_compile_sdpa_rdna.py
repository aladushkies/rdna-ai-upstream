#!/usr/bin/env python3
"""Execute the pinned CMake blocks and patched CK hardware gates on CPU."""

import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pytorch-first-line"))

from test_ck_sdpa_gfx12_default import apply_patch, check_cmake_patches, copy_fixture

CPP_PIN = "ebe6272a1b947b14158b75c6ad662c3be82813fd"


def extract_ck_branch(source, gate):
    _, signature, body = source.partition(f"\nbool {gate}(")
    function, end, _ = body.partition("\n}\n")
    if not signature or not end:
        raise ValueError(f"could not extract {gate} from sdp_utils.cpp")
    # The else branch calls AOTriton. Compile the exact CK conditional,
    # including the backend comparison and its closing brace.
    match = re.search(
        r"(?ms)^  if\(at::globalContext\(\).getROCmFAPreferredBackend\(\)"
        r" == at::ROCmFABackend::Ck\) \{.*?^  \}(?= else \{)",
        function,
    )
    if match is None:
        raise ValueError(f"could not extract the CK branch of {gate}")
    return match.group()


def check_cpp_patch(workspace):
    print(f"C++ fixture: PyTorch {CPP_PIN}", flush=True)
    fixture = workspace / "aten/src/ATen/native/transformers/cuda/sdp_utils.cpp"
    copy_fixture(HERE / "pytorch-sdp_utils.cpp", fixture,
                 "7dcb17a3bdadde92f69f116e7202e0a39e95ffdf")
    apply_patch(workspace, HERE / "pytorch-sdp-utils-ck-sanity.patch")
    source = fixture.read_text()
    for gate, name in (("check_flash_attention_hardware_support", "flash"),
                       ("check_mem_efficient_hardware_support", "efficient")):
        (workspace / f"{name}_ck.inc").write_text(extract_ck_branch(source, gate) + "\n")

    driver = shlex.split(os.environ.get("CXX", "c++"))
    executable = workspace / "check_ck_gates"
    subprocess.run(
        [*driver, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(workspace),
         str(HERE / "check_ck_gates.cpp"), "-o", str(executable)],
        check=True,
    )
    subprocess.run([str(executable)], check=True)


def main():
    try:
        with tempfile.TemporaryDirectory() as directory:
            workspace = pathlib.Path(directory)
            check_cmake_patches(workspace, HERE / "pytorch-ck-sdpa-gfx11-default.patch")
            check_cpp_patch(workspace)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
