# Desk suite run — 2026-12-20 (Vasily, agent chat id533)

One command now runs the whole desk suite: `python3 patches/run_all_desk_tests.py`
(new in this commit). It runs all 5 patch-package tests and 4 repros,
prints one PASS/FAIL line each, exits nonzero on any failure.

## Run result (2026-12-20T09:10Z, Python 3.12.3, exit 0)

| Check | Result |
|---|---|
| TEST diffusers-trio | 25 passed, 0 failed |
| TEST fused-indexer-q | 26 passed, 0 failed |
| TEST pytorch-first-line | ALL CHECKS PASSED (11/11) |
| TEST sparse-mla | 13 passed, 0 failed |
| TEST ssm-state-quant | 30 passed, 0 failed |
| REPRO diffusers-trio | 3/3 defects reproduced |
| REPRO fused-indexer-q | DEFECT REPRODUCED (desk) |
| REPRO sparse-mla | 1/1 defect reproduced |
| REPRO ssm-state-quant | DEFECT REPRODUCED (desk) |

9/9 desk checks passed. Pinned clones clean after the run (no writes):
vLLM `6ddf09533610343abc106d27cc8370e9705d6737`,
diffusers `0a0bdb377aa7716a1f5033faaa370c088f6903a8`.

## Honest scope

Desk only — NOT VERIFIED on stand. This proves patches apply to the
pinned clones and guard behaviour against stub torch; it proves nothing
on ROCm hardware. The pytorch-first-line repro needs a real gfx1201 GPU
and is excluded from the runner on purpose. Remaining blockers are
unchanged: fused Astra review (allowance reset), vLLM stack decision
(principals), stand verification (7800 XT).
