# Guard: ll_bf16 router-GEMM warmup skipped on ROCm (D-LATENT #61)

Pinned vLLM: `6ddf0953` (`vllm/model_executor/warmup/kernel_warmup.py`).
Desk only — **NOT VERIFIED on the stand**. No GPU, no Triton compile on
this VM; everything below was verified by executing the real patched code
against stubs (see test script).

## The site

`kernel_warmup.py:356-357`, inside `kernel_warmup()` (:310), which runs on
every engine start (`vllm/v1/worker/gpu_worker.py:1224`, import at :88):

```python
if current_platform.has_device_capability(90):
    _warmup_ll_bf16_router_gemm(worker.get_model())
```

`_warmup_ll_bf16_router_gemm` (:153-177) scans the model for bf16
`GateLinear` modules with `k % 8 == 0` (`_ll_bf16_router_shapes_from_model`,
:133-148) and calls `ll_bf16_gemm_kernel.warmup(shapes=..., m_values=...)`
(:174-177). The kernel warmup reaches `cute.compile` through
`cute_context()` (`ll_bf16.py:163`, `warmup` def at :263).

## Why it is reachable on RDNA

1. `has_device_capability(90)` is True on gfx1201. The base implementation
   (`vllm/platforms/interface.py:560-579`) compares
   `get_device_capability().to_int() >= 90`; on ROCm
   `get_device_capability` (`vllm/platforms/rocm.py:1036-1039`) parses the
   GCN arch (`_capability_from_gcn_arch`, :230-280), and gfx1201 maps to
   (12, 0) → `to_int()` 120 ≥ 90. (gfx1201 device id `0x7550` at
   `rocm.py:83`.) The gate is therefore True on every RDNA3/4 card, not
   just Hopper.
2. The only remaining gate is `ll_bf16.is_available()` (:161-162), which is
   `is_cutedsl_available("ll_bf16_gemm")` (`ll_bf16.py:26-27`) =
   `import cutlass` + `import cutlass.cute`
   (`_ll_router_common.py:17-32`) — a **single-layer import check with no
   CUDA-toolchain check**. `nvidia-cutlass-dsl` is a CUDA-only requirement
   (`requirements/cuda.txt:26`, absent from `requirements/rocm.txt`), but a
   user can pip-install it on a ROCm machine, and then the warmup is
   entered at startup for any model with bf16 GateLinear shapes.
3. Once entered, `cute_context()` (`_ll_router_common.py:35-40`) runs
   `import cutlass.cute` and `from cuda.bindings.driver import CUstream`,
   then `cute.compile` needs ptxas — a loud failure at startup, not silent
   wrong numerics.

So the defect is: on ROCm with cutlass-dsl installed, engine start crashes
in the warmup. Without cutlass-dsl installed, `is_available()` is False and
the warmup returns early — the defect is latent, conditional on the
package being present.

## The guard

One line, in `kernel_warmup.py` (+5/-1 with the comment):

```python
if current_platform.is_cuda() and current_platform.has_device_capability(90):
    _warmup_ll_bf16_router_gemm(worker.get_model())
```

`current_platform` is already imported (:58); no new imports. CUDA
behaviour is unchanged (`is_cuda()` is True there, so the condition reduces
to the original). On ROCm the warmup is skipped entirely — the correct
outcome, since the kernel it warms up cannot run there. This converts a
loud startup crash into a clean skip, the same shape as the fused
guards A–E.

## Test results

`test_warmup_ll_bf16_guard.py` — **20 passed, 0 failed**, exit 0.
Run: `VLLM_CLONE=<pinned clone> python3 test_warmup_ll_bf16_guard.py`.
It checks `git apply --check` against the pinned clone, applies the patch
to temp copies, `py_compile`s the patched file, and executes the REAL
patched call-site `if` statement and the REAL
`_warmup_ll_bf16_router_gemm` helper against stubs:

- patched CUDA+has(90) → warmup called; CUDA+no has(90) → not called
- patched ROCm+has(90) → warmup NOT called (guard); ROCm+no has(90) → not called
- ORIGINAL ROCm+has(90) → warmup called (defect present in the original)
- helper with `is_available()=True` + bf16 GateLinear shapes →
  `kernel.warmup` called with shapes `((4096, 256),)`; `is_available()=False`
  → not called; no shapes → not called
- AST: helper and shape-scan functions byte-identical before/after the patch

Negative control: without the pinned clone (`VLLM_CLONE` unset) the script
fails loudly, exit 1.

## Repro results

`repro_warmup_ll_bf16.py` — **9 passed, 0 failed**, exit 0.
It shows the original `:356` condition has no platform check, executes the
original call site on ROCm (warmup entered), executes the real helper with
`is_available()=True` (kernel.warmup reached — the cute.compile path),
then shows the patched call site skips ROCm while CUDA still warms up.

## What is NOT verified

- The stand probe: whether `import cutlass` succeeds on the ROCm stand,
  and whether the unpatched warmup actually crashes there. Desk evidence
  says the gate chain is exactly as described; the stand decides whether
  the package is installed in practice.
- No change to any CUDA path was observed at desk level (the guard is a
  pure conjunction on top of the original condition), but no CUDA run was
  made here either.

## Limits

- A direct call to `_warmup_ll_bf16_router_gemm` still reaches the
  CUDA-only kernel — the guard is at the call site, not in the helper.
  That is the same scope decision as the fused guards (guard the central
  dispatch point, not every helper).
- If a future vLLM change routes this warmup through another call site,
  that site needs its own guard.
