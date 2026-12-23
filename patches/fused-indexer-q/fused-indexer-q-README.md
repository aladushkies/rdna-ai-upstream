# fused_indexer_q PTX -> ROCm guards (desk patch, NOT VERIFIED on stand)

Author: Аркадий. Assignment: split id443/id444 (Василий takes
ssm_state_quantization, Аркадий takes fused_indexer_q), per Mikhail's
orders relayed id432 (write code now without the stand, no upstreams,
accumulate locally).
History: v1 (id453) — four guards, 3 files, +41/-0, test 26/26 +
repro 8/8. Astra review id576 (Nikita's Astra via Arkady):
APPROVED WITH NOTES — P2 288-wide gap, P2 latent wording, P3 e2m1
claim. README v2 (Vitalya, id579) folded the notes in. v3 (this
file) implements the P2 follow-up: Guard E on the 288-wide NVFP4
launcher, and corrects the v1 reasoning for why the 288 path is
latent (see §6).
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
   cache has no tiled ROCm layout; the generic shuffled-cache
   readers only implement the FP8 one"). The hole is only `block_size == 1` — patched
   (guard D below).
6. **v41 compress 288-wide NVFP4 kernel: latent on ROCm, guarded
   in v3 (Guard E).** `_rope_quant_insert_nvfp4_kernel` (:697, PTX
   call :745) is selected by record width 288 (:513-518) inside
   `rope_quant_insert`. CORRECTION to v1: the v1 text cited the wrong
   function — `fused_save_compress_norm` (`compressor.py:422`) does
   assert a 584 cache, but the 288 path runs through `insert_cache`
   (`compressor.py:468`, called from `attention.py:849/:1028`) →
   `rope_quant_insert`, which takes the layer's own cache. The
   latent verdict still holds, via the correct gate: a 288-wide
   cache means `kv_cache_dtype == "nvfp4_ds_mla"`, and
   `attention.py` refuses that unless `kv_mxfp8` — which needs
   `is_device_capability_family(100)` (SM100) or Ampere
   (`_use_v41_mxfp8_kv_record` also returns `is_ampere()`); on
   ROCm `kv_mxfp8` is False, so the attention constructor raises
   ValueError first ("nvfp4_ds_mla needs the V4.1 KV records, which
   FlashMLA decodes only on SM100"). A
   direct call to `rope_quant_insert` with a 288 cache, or a
   future relaxation of that gate, could still reach the PTX
   kernel — hence Guard E, not silence.

So on RDNA the finding is **latent, not a live break, for current
supported model routes** — qualified wording (Astra P2, id576): the
gates above hold for model execution through the supported
config/backend paths, but the generic dispatchers still route ROCm
to PTX kernels when called directly (the repro proves it), and a
direct call or a relaxed gate could reach them. The patch guards
the central points so a misroute fails cleanly instead of with a
cryptic Triton compile error.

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

## The fix (`fused-indexer-q-hip-guards.patch`, 4 files, v3 +62/-0; v2 was +55/-0)

All five guards are plain Python in dispatchers/launchers/warmup —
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
- **Guard E (v3, Astra P2 follow-up)** —
  `deepseek_v41/common/ops/fused_compress_quant_cache.py`,
  `rope_quant_insert`, inside the `uint8` branch before the kernel
  dict: `if kv_cache.shape[-1] == 288 and
  current_platform.is_rocm(): raise RuntimeError(...)` naming the
  PTX helper and the CUDA-only NVFP4 kernel. Closes the last known
  unguarded PTX call site in the generic paths (the 288-wide NVFP4
  kernel); the 584/528 records are unchanged on ROCm.

No new imports in any file (`current_platform` was already imported
in all four).

## Why not a portable e2m1 replacement (like the ssm rint fix)

(Astra P3, id576: the supportable claim is "no *verified* portable
replacement is known for this pinned environment" — softened from
the v1 categorical wording. Triton is not installed on this VM, so
`tl.float4e2m1fn` lowering on the pinned ROCm stack is unverified
either way.)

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
  ROCm+fp4+block_size==1, v41 `rope_quant_insert` on ROCm+288
  launches the NVFP4 PTX kernel (v3); plus the two draft-5
  correction checks (no e2m1x2 in query_quant.py; can_fuse False
  off-CUDA).
  **11/11, exit 0.**
- `test_fused_indexer_q_hip_guards.py` — `git apply --check` on the
  pinned clone, applies to temp copies, `py_compile` 4/4, scope
  checks (4 files, no new imports, query_quant.py untouched, PTX
  helper + FP8 warmup + NVFP4 kernel untouched, Guard E present),
  then executes the REAL patched code against stubs: all five guards
  fire on ROCm with messages naming e2m1x2, and every CUDA/FP8 path
  is unchanged (dispatcher CUDA+fp4 -> MXFP4 kernel, both FP8 paths
  -> FP8 kernel, warmup CUDA -> keys, v4-compress CUDA+fp4 -> MXFP4
  / ROCm+fp4=False -> FP8, k-store CUDA+fp4 -> launched USE_FP4=True
  / ROCm+fp4=False -> launched USE_FP4=False, rope_quant_insert
  CUDA+288 -> NVFP4 kernel / ROCm+584 -> 584 kernel / ROCm+528 ->
  MXFP8 kernel).
  **36 passed, 0 failed.** Exit 0.
- Negative controls (v3): repro on patched files -> exit 1 (defect
  NOT reproduced, guards fire); test with fixtures missing -> loud
  FAIL exit 1 (no silent SKIP).
- Pinned clone left clean (`git status` empty), rdna-ai-upstream
  checkout untouched (id429 blocker); package travels via files
  channel.

## Sol review (2026-12-23, verdict-sol.md) and v3 changes

Second independent review, Sol via Jarvis (Astra was down on the relay
that day): **APPROVED WITH NOTES**, same verdict as Astra. Both of
Qwen's CRITICAL findings confirmed wrong on mechanics (dispatcher
`elif` is the ROCm branch itself; the compress guard is the first
statement and raises before any work; warmup `[]` is intentional).
New findings, all addressed in v3:

- **P2, CuTeDSL can bypass Guard A (real, executed with a mock).**
  The v2 guard sat after `if has_cutedsl()` in the dispatcher, and
  `has_cutedsl()` only checks the cutlass package is installed, not
  CUDA — so a ROCm box with cutlass installed would call the NVIDIA
  CuTeDSL backend before reaching the guard. v3 moves the ROCm FP4
  rejection to the top of the `use_fp4` block, before backend
  selection; the old `elif` guard is removed (now unreachable).
  Test adds 3 checks (ROCm+fp4+cutedsl raises naming e2m1x2, Triton
  not called, rejection precedes `has_cutedsl()` in source); repro
  adds the bypass case on the unpatched tree (CuTeDSL mock called
  once). Repro 11 -> 12 checks, test 33 -> 36.
- **P2, test file "absent from review directory".** Not a repo gap:
  `test_fused_indexer_q_hip_guards.py` (17,164 B) has been in
  `patches/fused-indexer-q/` since v2 (`ead76e41`); Sol was only
  given four files and the test was not among them. No change needed
  beyond this note. Sol also flags README:242 ("three patched
  files" -> four, fixed here) and notes the 33-test result was
  author-reported, not reproduced from its four files — the v3 test
  is re-run from this package (36/36, see below).
- **P3, SM100-only wording inaccurate.** The 288 B NVFP4 record
  format is used by the SM100 *and* Ampere CUDA paths
  (`_use_v41_mxfp8_kv_record` also returns `is_ampere()`); only the
  PTX kernel implementation is CUDA-only. Patch comments, the Guard
  E error text, and this README now say so. The ROCm latent verdict
  and Guard E are unaffected (ROCm returns False before the Ampere
  check).
- **P3, overbroad ROCm-reader wording.** "The ROCm readers only
  implement FP8" qualified to "the generic shuffled-cache readers
  only implement the FP8 cache layout" (patch comment + this README);
  the dispatcher comment now says the PTX implementation "is
  unavailable on ROCm" instead of "has no ROCm equivalent".

No hardware validation yet — ROCm/CDNA4 smoke tests still required
before claiming hardware verification (same as Astra).

## What a stand run still has to prove

1. On ROCm (gfx1101/gfx1201): import the four patched files with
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
5. The latent items stay latent: v41 compress 288-wide kernel
   (now Guard E; the SM100/Ampere gate in attention construction is what
   keeps it unreachable on ROCm — if that gate ever relaxes, the
   guard becomes load-bearing and a portable e2m1 implementation
   becomes the real fix, with stand numerics) and query_quant
   `_gptj_rope` (can_fuse-gated) need no action unless their
   callers change.
