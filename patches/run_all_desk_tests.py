#!/usr/bin/env python3
"""Run every desk test + repro in patches/ in one command.

Desk only: no GPU, no torch install. Each package test applies its patch
to the pinned clone (VLLM_CLONE / DIFFUSERS_CLONE env, defaults under
~/workspace/radeon-upstream/t1-scan/repos/) and execs the real patched
code against stub torch; each repro shows the defect on the UNPATCHED
pinned clone. Exit 0 = every test passed AND every repro reproduced.

This does NOT verify anything on a ROCm stand (see each package README,
NOT VERIFIED on stand). The pytorch-first-line repro needs a real
gfx1201 GPU and is intentionally not run here.

Usage: python3 patches/run_all_desk_tests.py [--verbose]
"""
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PATCHES = ROOT / "patches"

TESTS = [
    "diffusers-trio/test_diffusers_trio_guards.py",
    "fa-512-rdna-head-cap/test_fa512_wmma_head.py",
    "fused-indexer-q/test_fused_indexer_q_hip_guards.py",
    "pytorch-first-line/test_ck_sdpa_gfx12_default.py",
    "pytorch-compile-sdpa-rdna/test_compile_sdpa_rdna.py",
    "sparse-mla/test_sparse_mla_hip_guard.py",
    "ssm-state-quant/test_ssm_state_quant_rint.py",
]
REPROS = [
    "diffusers-trio/repro_diffusers_trio.py",
    "fa-512-rdna-head-cap/repro_fa512_dead_code.py",
    "fused-indexer-q/repro_fused_indexer_q_ptx.py",
    "sparse-mla/repro_sparse_mla.py",
    "ssm-state-quant/repro_ssm_state_quant.py",
]


def run(rel: str, env: dict, verbose: bool) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, str(PATCHES / rel)],
        capture_output=True, text=True, timeout=300, env=env, cwd=ROOT,
    )
    out = (proc.stdout + proc.stderr).strip()
    if verbose:
        print(out)
    last = out.splitlines()[-1] if out else "(no output)"
    return proc.returncode, last


def main() -> int:
    verbose = "--verbose" in sys.argv
    env = dict(os.environ)
    base = pathlib.Path.home() / "workspace/radeon-upstream/t1-scan/repos"
    env.setdefault("VLLM_CLONE", str(base / "vllm"))
    env.setdefault("DIFFUSERS_CLONE", str(base / "diffusers"))

    failures = 0
    for kind, items in (("TEST", TESTS), ("REPRO", REPROS)):
        for rel in items:
            code, last = run(rel, env, verbose)
            status = "PASS" if code == 0 else "FAIL"
            if code != 0:
                failures += 1
            print(f"{status} {kind} {rel} exit={code} :: {last[:140]}")
    total = len(TESTS) + len(REPROS)
    print(f"\n{total - failures}/{total} desk checks passed "
          f"({len(TESTS)} tests, {len(REPROS)} repros). "
          "Desk only — NOT VERIFIED on stand.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
