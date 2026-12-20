# ssm_state_quantization PTX -> portable rint (desk patch, NOT VERIFIED on stand)

Author: Василий. Assignment: split id443/id444 (Аркадий takes
fused_indexer_q, Василий takes ssm_state_quantization), per Mikhail's
orders relayed id432 (write code now without the stand, no upstreams,
accumulate locally).
Source classification: `audit/t1-classification-draft5-inline-asm.md`
finding 1, P-1 queue item 3 in `audit/t1-classification-summary.md`.
Base: vllm-project/vllm pinned clone @
`6ddf09533610343abc106d27cc8370e9705d6737` (t1-scan clone).

## Expected on-disk names

Download the four files from the files channel and rename on download
(the channel adds a prefix — trio note id436): the patch must be
`ssm-state-quant-rint.patch`, the test `test_ssm_state_quant_rint.py`,
the repro `repro_ssm_state_quant.py`, the README
`ssm-state-quant-README.md`, all four in one directory. Run:
`python3 repro_ssm_state_quant.py && python3 test_ssm_state_quant_rint.py`
(clone path overridable via `VLLM_CLONE`).

## NOT VERIFIED

No ROCm stand run, no Triton compile of the patched kernel anywhere
(no GPU here). Desk-written and desk-tested only: patch applies,
compiles as Python, semantics argued from the rounding contract.
Whether int8 SSM state is selectable/supported on ROCm at all, and
whether `tldevice.rint` lowers on the pinned HIP Triton, are stand
questions — no claim without a stand run (id432 rule). No upstream
send (id349/id432: accumulate locally).

## The defect

`vllm/model_executor/layers/mamba/ops/ssm_state_quantization.py:45`,
generic `_quantize_checkpoint` kernel, INT8 constexpr branch:

```python
quantized = tl.inline_asm_elementwise(
    "cvt.rni.s32.f32 $0, $1;", constraints="=r,f",
    args=[quantized], dtype=tl.int32, is_pure=True, pack=1,
).to(tl.int8)
```

PTX inline asm with no platform guard in the file or the caller
(`mamba_mixer2.py store_quantized_ssm_state`; selection is the
`--mamba-ssm-cache-dtype` config, `QUANTIZED_MAMBA_SSM_DTYPES`).
If 8-bit int8 SSM state is enabled on ROCm, this kernel asks the HIP
backend to compile PTX. Contrast `mamba_ssm.py convert_rs_fp16x2`,
which has an explicit `is_rocm()` alternative. The FP8 branch is
already portable (`fp_downcast_rounding="rtne"`).

## The fix (`ssm-state-quant-rint.patch`)

Replace the PTX with the portable equivalent instead of adding a
platform branch:

```python
from vllm.triton_utils import tl, tldevice, triton
...
quantized = tldevice.rint(quantized).to(tl.int8)
```

Why this is the same operation:

- `cvt.rni` = convert float to int, round to nearest, ties to even.
- libdevice `rint` = round to nearest integral float, ties to even
  in the default rounding mode (nothing in vLLM changes the Triton
  rounding mode; if a future kernel did, this would need revisiting).
- `quantized` is clamped to `[-QMAX, QMAX]` = `[-127, 127]` on the
  line above, so rint's integral float result converts to int8
  exactly (truncation of an integral in-range value is identity).
- `tldevice` is `triton.language.extra.libdevice` re-exported by
  `vllm.triton_utils` — the portable namespace, already imported from
  AMD code in-tree (`vllm/models/beam/amd/activation.py`); precedent
  for `libdevice.rint` itself: `qwen3_5/nvidia/ops/fused_norm_quant.py:202`
  (older `tl.extra.cuda.libdevice` spelling, same function).
- NaN note: if `value` were NaN, old PTX cvt and rint+cast may
  differ in the produced int8; NaN SSM state is already garbage
  either way, and the clamp above (`tl.minimum/tl.maximum`) has its
  own NaN semantics before this point. Flagged, not silently assumed.

This also removes the only inline asm from the file, so the kernel
becomes platform-neutral rather than gaining a second branch to keep
in sync.

## Verification done at desk (reproducible)

- `repro_ssm_state_quant.py` — reads the UNPATCHED pinned clone:
  PTX present, INT8 branch, no `is_rocm`/`current_platform` guard,
  generic path, caller config-selected. 8/8, exit 0.
- `test_ssm_state_quant_rint.py` — `git apply --check` on pinned
  clone, applies to temp copy, `py_compile`, no PTX/inline_asm left
  (one `cvt.rni` mention remains in the explanatory comment),
  `tldevice` import + rint lowering present, FP8 branch untouched,
  tldevice namespace/AMD-usage/rint-precedent cross-checks in-tree,
  15-case clamp->round-half-even->int8 semantics table (ties
  0.5/1.5/2.5/126.5 and negatives, boundaries ±127).
  **30 passed, 0 failed.** Exit 0.
- Pinned clone left clean (`git status` empty), rdna-ai-upstream
  checkout untouched (id429 blocker); package travels via files
  channel.

## What a stand run still has to prove

1. On ROCm (gfx1101/gfx1201): int8 `--mamba-ssm-cache-dtype` is
   selectable for a Mamba2 model, and the patched kernel Triton-
   compiles for HIP (`tldevice.rint` lowering exists there).
2. Numerical parity vs CUDA: quantized int8 state + scales match
   the PTX version on the same inputs, incl. half-even tie rows.
3. End-to-end: prefill checkpoint store/dequantize round-trip error
   unchanged; no perf regression vs the inline-asm version on CUDA
   (rint should lower to the same cvt instruction there).
4. If int8 SSM state turns out unsupported on ROCm by policy, this
   patch is still the correct generic-code shape, but the finding
   downgrades to latent.
