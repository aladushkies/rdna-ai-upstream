# Guard: Inkling sink-expert linear falls back to torch.mm on ROCm (D-LATENT #69)

Pinned vLLM: `6ddf0953` (`vllm/models/inkling/amd/moe.py`).
Desk only — **NOT VERIFIED on the stand**. No GPU, no Triton compile on
this VM; everything below was verified by executing the real patched code
against stubs (see test script).

> Path correction: the task brief cited
> `vllm/model_executor/kernels/linear/cute_dsl/inkling/amd/moe.py` for this
> item — that path does not exist. The file is
> `vllm/models/inkling/amd/moe.py`, as the classification file states.

## The site

`_linear_with_fp32_out` (`moe.py:60-80`), the sink-expert linear of the
ROCm-specific Inkling implementation (the `amd/` model file). Called from
`InklingGate.compute_logits` (:240-242) on every forward pass; per the
module docstring (:4-11) every token activates every sink expert.

```python
if (
    flat.shape[0] <= _INKLING_LL_BF16_MAX_TOKENS   # 64, :56
    and flat.dtype == torch.bfloat16
    and weight.dtype == torch.bfloat16
    and flat.is_cuda
    and flat.is_contiguous()
    and weight.is_contiguous()
    and flat.shape[1] % 8 == 0
    and current_platform.has_device_capability(90)
    and ll_bf16.is_available()
):
    out = ll_bf16.ll_bf16_gemm(flat, weight)
else:
    out = torch.mm(flat, weight.T, out_dtype=torch.float32)
```

## Why it is reachable on RDNA

Every conjunct is provably true in normal Inkling serving on ROCm:

- `shape[0] <= 64` — small sink-expert batches (≤ 64 tokens) are the
  normal case; the cap is `_INKLING_LL_BF16_MAX_TOKENS = 64` (:56).
- bf16 dtypes, contiguous, `shape[1] % 8 == 0` — the checkpoint's sink
  weights are bf16 and aligned (module docstring :4-11).
- `flat.is_cuda` — **True under HIP**: torch reports HIP tensors as CUDA.
  This conjunct does not exclude ROCm at all.
- `has_device_capability(90)` — True on gfx1201: the base implementation
  (`vllm/platforms/interface.py:560-579`) compares
  `get_device_capability().to_int() >= 90`, and ROCm maps gfx1201 to
  (12, 0) (`vllm/platforms/rocm.py:230-280`, `:1036-1039`) → 120 ≥ 90.
- `ll_bf16.is_available()` — `is_cutedsl_available("ll_bf16_gemm")`
  (`ll_bf16.py:26-27`) = `import cutlass` + `import cutlass.cute`
  (`_ll_router_common.py:17-32`) — a **single-layer import check with no
  CUDA-toolchain check**. `nvidia-cutlass-dsl` is a CUDA-only requirement
  (`requirements/cuda.txt:26`, absent from `requirements/rocm.txt`), but a
  user can pip-install it on a ROCm machine.

With cutlass-dsl installed, the ll_bf16 branch is taken and
`ll_bf16_gemm` (`ll_bf16.py:340`) reaches `cute_context()`
(`_ll_router_common.py:35-40`), which runs `import cutlass.cute` and
`from cuda.bindings.driver import CUstream` — a loud ImportError that
crashes serving (or a cute.compile failure for want of ptxas). The
correct `torch.mm` fallback (:77) never runs. Without cutlass-dsl
installed, `is_available()` is False and the fallback already runs — the
defect is latent, conditional on the package being present.

## The guard

One conjunct + comment, in `moe.py` (+6/-0 with the comment):

```python
and current_platform.has_device_capability(90)
and current_platform.is_cuda()
and ll_bf16.is_available()
```

`current_platform` is already imported (:42); no new imports. CUDA
behaviour is unchanged (`is_cuda()` is True there). On ROCm the condition
can never be true, so the existing `torch.mm` fallback is always used —
which is already the correct computation for this linear. This converts a
serving crash into the correct fallback, the same shape as the fused
guards A–E.

## Test results

`test_inkling_moe_ll_bf16_guard.py` — **21 passed, 0 failed**, exit 0.
Run: `VLLM_CLONE=<pinned clone> python3 test_inkling_moe_ll_bf16_guard.py`.
It checks `git apply --check` against the pinned clone, applies the patch
to temp copies, `py_compile`s the patched file, and executes the REAL
`_linear_with_fp32_out` against stubs:

- patched CUDA all-true → `ll_bf16_gemm` called, `torch.mm` not called
- patched ROCm all-true → `torch.mm` called, `ll_bf16_gemm` NOT called (guard)
- patched ROCm `is_available()=False` → `torch.mm` called
- patched CUDA tokens=65 (>64) → `torch.mm` (shape gate unchanged)
- patched CUDA fp32 → `torch.mm` (dtype gate unchanged)
- patched CUDA K%8≠0 → `torch.mm` (alignment gate unchanged)
- patched CUDA has(90)=False → `torch.mm` (capability gate unchanged)
- ORIGINAL ROCm all-true → `ll_bf16_gemm` called (defect present in the original)
- AST: fallback line, token cap, and ll_bf16 call line untouched; only the
  guard conjunct + comment added to the function

Negative control: without the pinned clone (`VLLM_CLONE` unset) the script
fails loudly, exit 1.

## Repro results

`repro_inkling_moe_ll_bf16.py` — **7 passed, 0 failed**, exit 0.
It shows the original condition has no platform check, executes the
original function on ROCm with a `ll_bf16_gemm` stub that raises
`ImportError("No module named 'cuda.bindings'")` exactly as
`cute_context()` would — the error propagates (serving crash) — then shows
the patched function taking the `torch.mm` fallback with no error, and the
original CUDA path calling `ll_bf16_gemm` (CUDA works).

## What is NOT verified

- The stand probe: whether `import cutlass` succeeds on the ROCm stand,
  and whether the unpatched function actually crashes there while serving
  Inkling. Desk evidence says the gate chain is exactly as described; the
  stand decides whether the package is installed in practice.
- No change to any CUDA path was observed at desk level (the guard is a
  pure conjunct on top of the original condition), but no CUDA run was
  made here either.

## Limits

- A direct call to `ll_bf16.ll_bf16_gemm` still reaches the CUDA-only
  kernel — the guard is at the `_linear_with_fp32_out` call site, not in
  the kernel. That is the same scope decision as the fused guards (guard
  the central dispatch point, not every helper).
- If cutlass-dsl ever gains a real ROCm backend, this guard would need
  revisiting — but on the pinned stack the kernel is CUDA-only, so the
  guard is correct for this environment.
