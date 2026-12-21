# CPU-only patch validation

From the repository root, run all ten patch tests and seven defect reproductions with Python 3.9 or later, Git, and CMake 3.27 or later on `PATH`. CMake uses an installed generator such as Unix Makefiles with `make` on Linux. The CK fallback test also requires a GCC- or Clang-compatible C++17 compiler. It uses `c++` by default and accepts a `CXX` override. No PyTorch installation, ROCm SDK, or GPU is required.

```sh
python3 patches/run_all_desk_tests.py
```

The runner uses `VLLM_CLONE` and `DIFFUSERS_CLONE` when set. The defaults are `~/workspace/radeon-upstream/t1-scan/repos/vllm` and `~/workspace/radeon-upstream/t1-scan/repos/diffusers`. Set up the checkouts once while connected, then keep them with their `.git` metadata for offline runs. Both checkouts contain the original, unpatched source.

| Environment variable | Upstream | Required commit |
|---|---|---|
| `VLLM_CLONE` | vllm-project/vllm | `6ddf09533610343abc106d27cc8370e9705d6737` |
| `DIFFUSERS_CLONE` | huggingface/diffusers | `0a0bdb377aa7716a1f5033faaa370c088f6903a8` |

For a fresh workspace, run the following from the `rdna-ai-upstream` repository root. This creates two shallow checkouts in a sibling directory.

```sh
desk_sources="$PWD/../rdna-desk-sources"

prepare_desk_source() {
    git init "$desk_sources/$1" &&
    git -C "$desk_sources/$1" fetch --depth=1 "$2" "$3" &&
    git -C "$desk_sources/$1" -c core.autocrlf=false checkout --detach "$3"
}

prepare_desk_source vllm https://github.com/vllm-project/vllm.git \
    6ddf09533610343abc106d27cc8370e9705d6737 &&
prepare_desk_source diffusers https://github.com/huggingface/diffusers.git \
    0a0bdb377aa7716a1f5033faaa370c088f6903a8
```

With those checkouts in place, the following command works offline. Paths can point to existing checkouts of the required commits.

```sh
VLLM_CLONE=../rdna-desk-sources/vllm \
DIFFUSERS_CLONE=../rdna-desk-sources/diffusers \
python3 patches/run_all_desk_tests.py --verbose
```

The preflight compares each checkout's full `HEAD` with its pin and verifies the bytes of every upstream source file read by the checks. The CMake, SDP utility, and llama.cpp fixtures are already in this repository. Their Git blob IDs are checked against these upstream versions.

| Bundled fixture | Upstream commit |
|---|---|
| `pytorch-first-line/pytorch-CMakeLists.txt` and `pytorch-ATen-CMakeLists.txt` | [PyTorch `859bf365a`](https://github.com/pytorch/pytorch/tree/859bf365afe2fe610a43baa39b41098fe7478d26) |
| `pytorch-compile-sdpa-rdna/pytorch-sdp_utils.cpp` | [PyTorch `ebe6272a1`](https://github.com/pytorch/pytorch/tree/ebe6272a1b947b14158b75c6ad662c3be82813fd) |
| `fa-512-rdna-head-cap/llama-fattn-mma-f16.cuh` and `llama-fattn.cu` | [llama.cpp `80d05b1e6`](https://github.com/ggml-org/llama.cpp/tree/80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7) |

The suite exits `0` when all 17 checks pass, including the seven expected baseline defect reproductions. Preflight problems are reported as `BLOCKED` and runnable checks continue. Errors in launched checks are reported as `FAIL` with their output. The suite exits `1` for either status. `--verbose` also shows output from passing checks.

Both PyTorch CK SDPA tests run the option declarations and architecture filter extracted from the patched CMake sources. The gfx11 and CK fallback test also compiles and executes the patched C++ guards with CPU stubs. The GPU repro in `pytorch-first-line/repro_sdpa_gfx1201.py` and runtime validation of the candidate PyTorch builds require the ROCm stand.

For applying all three CK SDPA patches to a common PyTorch revision before building the two stand variants, see the [source stack verifier](ck-source-stack/README.md).
