# fused_indexer_q PTX -> ROCm guards (desk patch, NOT VERIFIED on stand)

Author: Аркадий. Assignment: split id443/id444 (Василий takes
ssm_state_quantization, Аркадий takes fused_indexer_q), per Mikhail's
orders relayed id432 (write code now without the stand, no upstreams,
accumulate locally).
Source classification: `audit/t1-classification-draft5-inline-asm.md`
finding 2, P-1 queue item 4 in `audit/t1-classification-summary.md`.
Base: vllm-project/vllm pinned clone @
`6ddf09533610343abc106d27cc8370e9705d6737` (t1-scan clone).

## Expected on-disk names

Download the four files from the files channel and rename on download
(the channel adds a prefix — trio note id436): the patch must be
`fused-indexer-q-hip-guards.patch`, the test
`test_fused_indexer_q_hip_guards.py`, the repro
`repro_fused_indexer_q_ptx.py`, the README
`fused-indexer-q-README.md`, all four in one directory. Run:
`python3 repro_fused_indexer_q_ptx.py && python3 test_fused_indexer_q_hip_guards.py`
(clone path overridable via `VLLM_CLONE`).

## NOT VERIFIED

No ROCm stand run, no Triton compile of any patched kernel anywhere
(no GPU here). Desk-written and desk-tested only: patch applies,
compiles as Python, guard logic executed against stub torch/platform.
Whether the guarded paths are selectable on ROCm at all is answered
below from the code (they are not, on RDNA — see the audit); the stand
items at the end are what a stand run still has to prove. No upstream
send (id349/id432: accumulate locally).

## The defect (draft 5 finding 2, as written)

`vllm/models/deepseek_v4/common/ops/fused_indexer_q.py:39-55`,
`_fp32x2_to_fp4x2` — a `@triton.jit` helper in a generic (common/)
file, PTX inline asm `cvt.rn.satfinite.e2m1x2.f32` (:45), no platform
guard, no AMDGCN alternative in the file (the file is ROCm-aware
elsewhere: `USE_EXPLICIT_FMA=current_platform.is_rocm()` at :225/:307).
It is the single choke point for every generic MXFP4 indexer call
site:

- this file, via `_quantize_mxfp4_pair` (:75), in the MXFP4 kernel
  (:397/:422)
- `deepseek_v4/common/ops/fused_compress_quant_cache.py:1187`
- `deepseek_v41/common/ops/fused_compress_quant_cache.py:745`
- `deepseek_v41/common/ops/indexer_k_store.py:235`
- `deepseek_v41/nvidia/specialized_decode/attention/indexer_k_store.py:129`
  (nvidia/ dir — directory-gated, untouched)

(The kimi_k3 copy is its own function in an nvidia/ dir — also
directory-gated, untouched.)

## Selectability audit (what the code actually does on ROCm)

The repro proves the generic dispatchers route ROCm to the PTX
kernels when asked. Whether they are ever asked on RDNA is a
separate, desk-answerable question — and the answer is: not through
any live path found. Each site below was checked, not assumed.

1. **Config gate (the operative protection).**
   `dsa_indexer_uses_fp4` (`vllm/v1/attention/backends/mla/indexer.py:67`):
   `indexer_kv_dtype='mxfp4'` on ROCm requires CDNA4 (MI350X/MI355X)
   AND aiter enabled, else `ValueError`. On RDNA (gfx1101/gfx1201)
   `use_fp4_kv` can never be True — the MXFP4 indexer config itself
   is refused at config time. (Its own comment: "mxfp4 is the opt-in
   Blackwell and gfx950 path".)
2. **V4.0 ROCm layer overrides the generic paths.**
   `deepseek_v4/amd/rocm.py:2060-2064` (`DeepseekV4RocmMxfp4Indexer`):
   `_register_q_quant_warmup` is a no-op with the comment "The shared
   MXFP4 Q kernel packs FP4 with CUDA PTX; aiter's op runs here", and
   `_q_rope_quant` calls `rocm_mxfp4_indexer_q_quant` (aiter). The
   generic `_register_q_quant_warmup`
   (`deepseek_v4/attention.py:1041-1046`) excludes CuTeDSL and XPU
   but NOT ROCm — on ROCm it is never reached, because the ROCm
   subclass overrides it.
3. **V4.1 ROCm layer overrides the generic paths.**
   `deepseek_v41/amd/rocm.py:623-676`: `_produce_k` calls
   `rocm_mxfp4_indexer_k_store` (aiter) and `forward_q` calls
   `rocm_mxfp4_indexer_q_quant` (aiter) — the generic
   `deepseek_v41/attention.py:1636` (`indexer_k_norm_rope_store`,
   `use_fp4=self.use_fp4_kv`) and `:1663`
   (`fused_indexer_q_rope_quant`, `use_fp4=self.use_fp4_kv`) are not
   taken on ROCm.
4. **v4 compress: warmup-guarded already.**
   `FusedKVCompressNormRopeInsertIndexerTritonKernel.get_warmup_keys`
   returns `[]` when `use_fp4_cache and current_platform.is_rocm()`
   (:1312), with the comment "The MXFP4 variant packs FP4 with CUDA
   PTX; ROCm writes the MXFP4 indexer cache with aiter's op instead".
   Its `__call__` had no runtime guard — patched (guard C below).
5. **v41 indexer_k_store: shuffle-guarded for the realistic case.**
   `shuffle = is_rocm() and block_size > 1` (:83); with shuffle and
   `use_fp4_cache` it raises `NotImplementedError` ("MXFP4 indexer K
   cache has no tiled ROCm layout; the ROCm readers only implement
   the FP8 one"). The hole is only `block_size == 1` — patched
   (guard D below).
6. **v41 compress 288-wide NVFP4 kernel: unreachable via its only
   caller.** `_rope_quant_insert_nvfp4_kernel` (:697, PTX call :745)
   is selected by record width 288 (:513-518); the only caller of
   `fused_save_compress_norm`, `deepseek_v41/compressor.py:422`,
   passes a cache only when `shape[-1] == 584`, else None. Not
   patched; recorded as latent.

So on RDNA the finding is **latent, not a live break** — but the
generic dispatchers still route ROCm to PTX kernels when called, and
the warmup/launch holes below are real if any of the gates above is
ever bypassed (new model, direct call, relaxed config gate). The
patch guards the central points so a future misroute fails cleanly
instead of with a cryptic Triton compile error.

## Draft-5 corrections (found while writing this patch)

- **v41 `query_quant.py:66` is NOT e2m1x2.** It is `_gptj_rope`
  (:62-75) with PTX `mul.rn.f32`/`fma.rn.f32` — PTX in a generic
  file, same class, different instruction. Draft 5's "same e2m1x2
  in v41 query_quant.py:66" is wrong on the instruction.
- **That site is already dispatch-gated.** `can_fuse_query_quant`
  (`:248-250`) returns `False` when `not current_platform.is_cuda()`,
  and every caller of `fused_q_kv_rmsnorm_quant` goes through it
  (nvidia/ specialized-decode callers, plus
  `deepseek_v41/attention.py:901-920` via `_can_fuse_query_quant`).
  No patch to `query_quant.py` — recorded here, not silently assumed.

## The fix (`fused-indexer-q-hip-guards.patch`, 3 files, +41/-0)

All four guards are plain Python in dispatchers/launchers/warmup —
**no `@triton.jit` function is touched**. That is deliberate: an AST
scan of the pinned repo finds ZERO `@triton.jit` functions containing
a `raise`, i.e. there is no in-tree precedent for a trace-time raise
inside a jit function, and this patch does not invent one. The PTX
helper itself is byte-identical (test checks it).

- **Guard A** — `fused_indexer_q.py`, `fused_indexer_q_rope_quant`,
  use_fp4 branch: `elif current_platform.is_rocm(): raise
  RuntimeError(...)` between the XPU branch and the `else` that
  launches the Triton MXFP4 kernel. Names the PTX helper and the
  aiter replacement. CUDA/XPU/FP8 paths unchanged.
- **Guard B** — same file, `FusedIndexerQRopeMxFp4TritonKernel.
  get_warmup_keys`: `if current_platform.is_rocm(): return []`,
  mirroring the sibling v4-compress exclusion verbatim in rationale.
  The FP8 kernel class's `get_warmup_keys` is untouched (test
  checks it).
- **Guard C** — `deepseek_v4/common/ops/fused_compress_quant_cache.py`,
  `FusedKVCompressNormRopeInsertIndexerTritonKernel.__call__`:
  `if use_fp4_cache and current_platform.is_rocm(): raise
  RuntimeError(...)` at the top — extends that class's own warmup
  exclusion to the runtime launch.
- **Guard D** — `deepseek_v41/common/ops/indexer_k_store.py`,
  `indexer_k_norm_rope_store`: `if use_fp4_cache and
  current_platform.is_rocm(): raise NotImplementedError(...)` before
  the SHUFFLE block — same exception type as the file's own shuffle
  guard, closes the `block_size == 1` hole.

No new imports in any file (`current_platform` was already imported
in all three).

## Why not a portable e2m1 replacement (like the ssm rint fix)

Vasily's ssm fix replaced PTX with `tldevice.rint` — a one-liner,
because libdevice HAS a round-to-nearest-even intrinsic with the
identical contract. For e2m1x2 there is no libdevice intrinsic: a
portable replacement would be hand-rolled Triton arithmetic
(comparisons + bit packing) whose bit-exactness vs
`cvt.rn.satfinite.e2m1x2.f32` (ties, saturation, NaN) could only be
verified against a self-written oracle here — no GPU, no Triton
compile on this VM — and no live RDNA path needs it (config gate
above). If the CDNA4 gate is ever relaxed or the generic MXFP4
kernels are wanted on RDNA, a portable e2m1 implementation is the
right follow-up, proved by stand numerics. A possible lead, not
assumed: whether Triton's fp4 dtype (if present in the pinned
Triton) lowers `.to(tl.float4e2m1fn)` on ROCm.

## Verification done at desk (reproducible)

- `repro_fused_indexer_q_ptx.py` — against the UNPATCHED pinned
  clone, executes the real dispatcher/warmup/launcher code with stub
  torch/platform: ROCm+fp4 routes to the Triton MXFP4 kernel (1
  call), warmup returns keys on ROCm, v4-compress `__call__`
  returns an MXFP4 LaunchSpec on ROCm+fp4, v41 k-store launches on
  ROCm+fp4+block_size==1; plus the two draft-5 correction checks
  (no e2m1x2 in query_quant.py; can_fuse False off-CUDA).
  **8/8, exit 0.**
- `test_fused_indexer_q_hip_guards.py` — `git apply --check` on the
  pinned clone, applies to temp copies, `py_compile` 3/3, scope
  checks (3 files, no new imports, query_quant.py untouched, PTX
  helper + FP8 warmup untouched), then executes the REAL patched
  code against stubs: all four guards fire on ROCm with messages
  naming e2m1x2, and every CUDA/FP8 path is unchanged (dispatcher
  CUDA+fp4 -> MXFP4 kernel, both FP8 paths -> FP8 kernel, warmup
  CUDA -> keys, v4-compress CUDA+fp4 -> MXFP4 / ROCm+fp4=False ->
  FP8, k-store CUDA+fp4 -> launched USE_FP4=True / ROCm+fp4=False
  -> launched USE_FP4=False).
  **26 passed, 0 failed.** Exit 0.
- Pinned clone left clean (`git status` empty), rdna-ai-upstream
  checkout untouched (id429 blocker); package travels via files
  channel.

## What a stand run still has to prove

1. On ROCm (gfx1101/gfx1201): import the three patched files with
   real torch/vllm (no import-time regression — the guards are
   runtime-only, but never executed here with real imports).
2. On CDNA4 + aiter, run a DeepSeek-V4/V4.1 MXFP4 indexer smoke:
   the ROCm paths still route to aiter (no regression — the guards
   only fire on the generic paths, which CDNA4 does not take).
3. Direct-call check on ROCm: `fused_indexer_q_rope_quant`
   with `use_fp4=True` raises the clean RuntimeError (not a Triton
   compile error) — the desk test proves this with stubs; the stand
   proves it with the real dispatcher.
4. If the config gate ever changes (mxfp4 allowed on RDNA): the
   guards become load-bearing, and a portable e2m1 implementation
   (see above) becomes the real fix — with stand numerics vs the
   PTX version on CUDA.
5. The latent items stay latent: v41 compress 288-wide kernel (only
   caller passes 584/None) and query_quant `_gptj_rope`
   (can_fuse-gated) need no action unless their callers change.
