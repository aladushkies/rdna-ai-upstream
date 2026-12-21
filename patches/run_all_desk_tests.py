#!/usr/bin/env python3
"""Run the CPU-only desk tests and defect reproductions. See patches/README.md."""

import argparse
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PATCHES = ROOT / "patches"
DEFAULT_CLONES = pathlib.Path.home() / "workspace/radeon-upstream/t1-scan/repos"
CHECK_TIMEOUT = 300

TESTS = [
    "diffusers-trio/test_diffusers_trio_guards.py",
    "fa-512-rdna-head-cap/test_fa512_wmma_head.py",
    "fused-indexer-q/test_fused_indexer_q_hip_guards.py",
    "inkling-moe-ll-bf16-guard/test_inkling_moe_ll_bf16_guard.py",
    "pytorch-first-line/test_ck_sdpa_gfx12_default.py",
    "pytorch-compile-sdpa-rdna/test_compile_sdpa_rdna.py",
    "sparse-mla/test_sparse_mla_hip_guard.py",
    "ssm-state-quant/test_ssm_state_quant_rint.py",
    "warmup-ll-bf16-guard/test_warmup_ll_bf16_guard.py",
    "ck-source-stack/test_verify_bundled.py",
]
REPROS = [
    "diffusers-trio/repro_diffusers_trio.py",
    "fa-512-rdna-head-cap/repro_fa512_dead_code.py",
    "fused-indexer-q/repro_fused_indexer_q_ptx.py",
    "inkling-moe-ll-bf16-guard/repro_inkling_moe_ll_bf16.py",
    "sparse-mla/repro_sparse_mla.py",
    "ssm-state-quant/repro_ssm_state_quant.py",
    "warmup-ll-bf16-guard/repro_warmup_ll_bf16.py",
]

CHECKOUTS = {
    "VLLM_CLONE": ("vllm", "6ddf09533610343abc106d27cc8370e9705d6737"),
    "DIFFUSERS_CLONE": ("diffusers", "0a0bdb377aa7716a1f5033faaa370c088f6903a8"),
}
CHECKOUT_FILES = {
    "diffusers-trio": ("DIFFUSERS_CLONE", (
        "src/diffusers/models/attention_dispatch.py",
        "src/diffusers/quantizers/gguf/utils.py",
        "src/diffusers/quantizers/nunchaku/nunchaku_quantizer.py",
    )),
    "fused-indexer-q": ("VLLM_CLONE", (
        "vllm/models/deepseek_v4/common/ops/fused_indexer_q.py",
        "vllm/models/deepseek_v4/common/ops/fused_compress_quant_cache.py",
        "vllm/models/deepseek_v41/common/ops/indexer_k_store.py",
        "vllm/models/deepseek_v41/common/ops/fused_compress_quant_cache.py",
    )),
    "inkling-moe-ll-bf16-guard": ("VLLM_CLONE", ("vllm/models/inkling/amd/moe.py",)),
    "sparse-mla": ("VLLM_CLONE", ("vllm/models/deepseek_v4/sparse_mla.py",)),
    "ssm-state-quant": ("VLLM_CLONE", (
        "vllm/model_executor/layers/mamba/ops/ssm_state_quantization.py",
    )),
    "warmup-ll-bf16-guard": ("VLLM_CLONE", ("vllm/model_executor/warmup/kernel_warmup.py",)),
}
EXTRA_CHECKOUT_FILES = {
    "fused-indexer-q/repro_fused_indexer_q_ptx.py": (
        "vllm/models/deepseek_v41/common/ops/query_quant.py",
    ),
    "ssm-state-quant/repro_ssm_state_quant.py": (
        "vllm/model_executor/layers/mamba/mamba_mixer2.py",
    ),
    "ssm-state-quant/test_ssm_state_quant_rint.py": (
        "vllm/triton_utils/__init__.py",
        "vllm/models/beam/amd/activation.py",
        "vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py",
    ),
}
# Git blob IDs verified against the upstream commits in patches/README.md.
CMAKE_FIXTURES = {
    "pytorch-first-line/pytorch-CMakeLists.txt": "1e1b57e2566ff6ef2108223944fd891afbfe4ffa",
    "pytorch-first-line/pytorch-ATen-CMakeLists.txt": "f145143690dfb1a8780216cf1eed15e1532d915c",
}
BUNDLED_FIXTURES = {
    "fa-512-rdna-head-cap": {
        "fa-512-rdna-head-cap/llama-fattn-mma-f16.cuh": "52f6e74961d3937049726e20b6d97fee8a95060b",
        "fa-512-rdna-head-cap/llama-fattn.cu": "2460f385ded20b6b1e33ad5f57c4f1e75dbb4043",
    },
    "pytorch-first-line": CMAKE_FIXTURES,
    "pytorch-compile-sdpa-rdna": {
        **CMAKE_FIXTURES,
        "pytorch-compile-sdpa-rdna/pytorch-sdp_utils.cpp": "7dcb17a3bdadde92f69f116e7202e0a39e95ffdf",
    },
}


def command(args, env, cwd=ROOT, timeout=30):
    return subprocess.run(
        args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", timeout=timeout, env=env, cwd=cwd,
    )


def git_output(args, cwd, env):
    result = command(["git", *args], env, cwd)
    if result.returncode:
        raise ValueError(result.stdout.strip() or f"Git exited {result.returncode}")
    return result.stdout.strip()


def checkout_problem(path, revision, env):
    if not path.is_dir() or not (path / ".git").exists():
        return f"missing Git checkout at {path} (expected {revision})"
    try:
        head = git_output(["rev-parse", "--verify", "HEAD"], path, env)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return f"cannot read HEAD at {path}: {exc}"
    if head != revision:
        return f"{path} is at {head}, expected {revision}"
    return ""


def fixture_problem(root, rel, expected, env):
    if not (root / rel).is_file():
        return f"missing source file {root / rel}"
    try:
        if expected is None:
            expected = git_output(["rev-parse", "--verify", f"HEAD:{rel}"], root, env)
        actual = git_output(["hash-object", "--no-filters", "--", rel], root, env)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return f"cannot verify {root / rel}: {exc}"
    if actual != expected:
        return f"{root / rel} differs from pinned source (expected {expected}, found {actual})"
    return ""


def cmake_problem(env):
    try:
        version = command(["cmake", "--version"], env)
    except FileNotFoundError:
        return "CMake 3.27 or newer is required (cmake is missing from PATH)"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"cannot run cmake --version: {exc}"
    match = re.search(r"^cmake version (\d+)\.(\d+)", version.stdout)
    if version.returncode or not match:
        return f"cannot determine CMake version: {version.stdout.strip()}"
    if (int(match[1]), int(match[2])) < (3, 27):
        return f"CMake 3.27 or newer is required (found {match[0]})"
    print(f"READY {version.stdout.splitlines()[0]}")
    return ""


def compiler_problem(env):
    try:
        driver = shlex.split(env.get("CXX", "c++"))
    except ValueError as exc:
        return f"invalid CXX: {exc}"
    if not driver or not shutil.which(driver[0], path=env.get("PATH")):
        return f"C++17 compiler is required (check CXX={env.get('CXX', 'c++')!r})"
    print(f"READY CXX {shlex.join(driver)}")
    return ""


def preflight(env):
    checks = TESTS + REPROS
    problems = {rel: [] for rel in checks}
    if not shutil.which("git", path=env.get("PATH")):
        return {rel: ["Git is missing from PATH"] for rel in checks}

    checkout_problems = {}
    for key, (name, revision) in CHECKOUTS.items():
        path = pathlib.Path(env.get(key, DEFAULT_CLONES / name)).expanduser().resolve()
        env[key] = str(path)
        checkout_problems[key] = checkout_problem(path, revision, env)
        if not checkout_problems[key]:
            print(f"READY {key} {revision} {path}")

    cmake = cmake_problem(env)
    compiler = compiler_problem(env)
    verified = {}
    for rel in checks:
        package = rel.split("/", 1)[0]
        if package in ("pytorch-first-line", "pytorch-compile-sdpa-rdna") and cmake:
            problems[rel].append(cmake)
        if package == "pytorch-compile-sdpa-rdna" and compiler:
            problems[rel].append(compiler)
        fixtures = [(PATCHES, path, blob) for path, blob in BUNDLED_FIXTURES.get(package, {}).items()]
        if package in CHECKOUT_FILES:
            key, sources = CHECKOUT_FILES[package]
            if checkout_problems[key]:
                problems[rel].append(f"{key}: {checkout_problems[key]}")
            else:
                fixtures.extend((pathlib.Path(env[key]), source, None)
                                for source in sources + EXTRA_CHECKOUT_FILES.get(rel, ()))
        for fixture in fixtures:
            if fixture not in verified:
                verified[fixture] = fixture_problem(*fixture, env)
            if verified[fixture]:
                problems[rel].append(verified[fixture])
    return problems


def run_check(kind, rel, env, verbose):
    label = f"{kind} {rel}"
    try:
        result = command([sys.executable, str(PATCHES / rel)], env, timeout=CHECK_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        print(f"FAIL {label} timed out after {CHECK_TIMEOUT}s")
        if exc.stdout:
            print(exc.stdout.decode(errors="replace").strip())
        return False
    except OSError as exc:
        print(f"FAIL {label} could not start: {exc}")
        return False

    output = result.stdout.strip()
    if result.returncode:
        print(f"FAIL {label} exit={result.returncode}")
        print(output or "(no output)")
        return False
    if verbose and output:
        print(output)
    summary = output.splitlines()[-1] if output else "(no output)"
    print(f"PASS {label} exit=0 | {summary[:160]}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true", help="show output from successful checks")
    args = parser.parse_args()

    env = dict(os.environ, GIT_NO_LAZY_FETCH="1", PYTHONDONTWRITEBYTECODE="1")
    problems = preflight(env)
    passed = failed = blocked = 0
    for kind, checks in (("TEST", TESTS), ("REPRO", REPROS)):
        for rel in checks:
            if problems[rel]:
                print(f"BLOCKED {kind} {rel} | {' | '.join(problems[rel])}")
                blocked += 1
            elif run_check(kind, rel, env, args.verbose):
                passed += 1
            else:
                failed += 1

    total = len(TESTS) + len(REPROS)
    print(f"\n{passed}/{total} desk checks passed ({failed} failed, {blocked} blocked).")
    print("The gfx1201 GPU repro and ROCm stand validation require hardware.")
    return int(bool(failed or blocked))


if __name__ == "__main__":
    sys.exit(main())
