# Triton track, first slice survey — NO suitable slice (desk level)

Date: 2026-12-20. Track: id540 split, Vitalya = Triton kernels from the
T-1 inventory (portable replacements for inline_asm).
Base: pinned vLLM 6ddf0953 (full SHA 6ddf09533610343abc106d27cc8370e9705d6737).
Status: desk only, NOT VERIFIED on stand (no GPU here; no execution was
run from the fresh clone — see §5).

## Verdict

**No suitable slice exists in the T-1 inventory after ssm + fused.**
The full 477-hit inventory was re-surveyed site by site (count
reproduced exactly, §1). Every remaining PTX site fails at least one
of the three bars a portable-replacement slice must clear:

1. a libdevice equivalent exists with the SAME semantics (exact
   identity, as `rint` == `cvt.rni` was for ssm);
2. the site is plausibly reachable on ROCm (a real compile failure
   is being removed, not a hypothetical one);
3. the replacement makes the containing kernel portable (the slice
   achieves its stated goal, not a partial edit).

The closest candidate — flint `_silu` + `_rsqrt` — fails all three
(§3). Forcing it would change deliberately-chosen numerics, fix
nothing reachable, and leave the kernels non-portable. Per the brief,
no package is delivered; this survey is the deliverable instead.

## 1. Method and count reproduction

- Full inventory reproduced on a fresh vLLM tree at 6ddf0953:
  `git grep inline_asm|tl.extra.cuda` over `vllm/*.py` = 487 hits,
  minus 10 in tests/benchmarks/examples/third_party = **477**,
  matching draft 5 exactly. The 10 excluded hits, verified by
  Vitalya (id563 condition 4): ALL 10 are vendored third-party
  code — 4 in `vllm/third_party/flash_linear_attention/ops/
  fused_norm_gate.py` (:62, :63, :157, :158) and 6 in
  `vllm/models/kimi_k3/nvidia/ops/third_party/kda/
  fused_recurrent.py` (:47, :48, :178, :302, :522, :523).
  Zero hits in `vllm/tests/`, `vllm/benchmarks/` or
  `vllm/examples/` — the tests/benchmarks/examples share of the
  10 is 0; the whole difference is third_party. (Note: excluding
  only the top-level `vllm/third_party/` gives 483, because the
  6 kimi_k3 hits sit under a model dir, not under
  `vllm/third_party/` — they are still vendored third-party code
  and stay excluded.)
- `inline_asm_elementwise`: 83 hits incl. 2 in tests = **81**,
  matching draft 5 exactly. All 81 non-test sites enumerated by
  file (§2); every generic PTX site read in full.
- Libdevice symbols checked against triton main
  `python/triton/language/extra/libdevice.py` (text fetch):
  `exp2` ✓, `rcp_rn`/`rcp_rz`/`rcp_rd`/`rcp_ru` ✓, `rsqrt` ✓,
  `rsqrt_rn` ✓, `rint` ✓ (ssm precedent). NO `e2m1`/`e4m3`
  conversion function exists in libdevice.
- Caveat carried from draft 5 / ssm Astra review: symbol existence
  in the Python module does NOT establish HIP lowering. That
  question is stand-only for every candidate, including the ones
  below.

## 2. Category verdicts (477 hits)

By location (draft 5): nvidia/ 282 + amd/ 45 + rocm-named 2 +
generic 148 = 477. By shape (draft 5): GDC/PDL 235 +
`inline_asm_elementwise` 81 + other `inline_asm` 155 +
`tl.extra.cuda.libdevice` 4 + `globaltimer` 2 = 477.
Generic 148 = GDC 91 + llvm.inline_asm 30 + elementwise 23 +
globaltimer 2 + libdevice 2.

| Category | Hits | Verdict |
|---|---|---|
| `nvidia/` dirs (incl. inkling2, nemotron_shortcut, zaya, qwen4_exp, qwen3_5, kimi_k3, muse_spark/nvidia) | 282 | Directory-gated CUDA-only by design; the directory IS the guard. No replacement. |
| `amd/` dirs (45) + rocm-named files (2) | 47 | AMDGCN asm, the intended ROCm path (compact_moe :466/:482 `v_exp_f32`/`v_rcp_f32`, rocm_block32_gemm, rocm_aiter_mla_sparse, segmented_attention `v_cvt_f32_fp8` x3, gelu_tanh_mul_fp8_quant `v_rcp_f32`, rdna_hybrid_w4a16 `v_and_or_b32`, nvfp4_emulation_moe `v_cvt_scalef32_pk_bf16_fp4`, mxfp4_mla/read.py gfx950-guarded). Already portable in the AMD sense. No fix. |
| GDC/PDL `tl.extra.cuda.gdc_*` (235 all locations; 91 generic) | 235 | Behind constexpr `is_arch_support_pdl()` = False on ROCm (no ROCm override); dead-code-eliminated. 6 unguarded `gdc_wait` in flint moe.py sit behind the model-level family(100) gate (§3). No replacement exists for a grid-dependency wait; the gate is the fix. |
| `tl.extra.cuda.libdevice` | 4 | Closed in draft 3, gated. No fix. |
| `tl.extra.cuda.globaltimer` (engram_pool rows.py:62/:75) | 2 | CUDA-only timer, no libdevice equivalent; caller-gated (nvidia/xpu model code only). No fix. |
| `llvm.inline_asm` generic (cute_utils 16, cute_dsl 3, sm90/sm100 router 3, flint cute_primitives 1, common/ops PTX helpers 7: gemm_rs_ar 2, moe_tail_fusion/primitives 1, dcp_shardq/gather 4) | 30 | CuTe-DSL kernels (CUDA-only DSL) and PTX load/store helpers (`ld.global.nc`, `st.global` in dcp_shardq/gather.py). No math op, no libdevice equivalent; DSL dispatch is the gate. No fix. |
| `inline_asm_elementwise`, generic (23) — broken down below | 23 | AMDGCN intended 7 (no fix) + mamba_ssm 1, already branched (no fix) + caller-gated 12 (§4, no fix) + generic/common 3: ssm DONE, fused DONE, query_quant.py:66 e2m1 excluded (no libdevice intrinsic). |

Generic elementwise 23 arithmetic: 7 + 1 + 12 + 3 = 23. The
e2m1/e4m3 sites total 4 across the inventory (query_quant.py:66,
deepseek_v32 kernels.py:332, act_nvfp4_quant.py:117 e2m1 and :46
e4m3) — all excluded, no libdevice intrinsic. The flint math
helpers of §3 (ex2, rcp, rsqrt) are 3 of the 4 flint sites inside
the caller-gated 12 (the 4th is the e2m1 dequant, moe.py:121).

## 3. Closest candidate: flint `_silu` + `_rsqrt` — declined, four reasons

Sites: `vllm/models/flint/ops/moe.py:99` (`ex2.approx.ftz.f32`) and
`:107` (`rcp.approx.ftz.f32`) inside `_silu(g)` = `g * sigmoid(g)`,
and `vllm/models/flint/ops/norm.py:29` (`rsqrt.approx.ftz.f32`)
inside `_rsqrt`. The file already imports `tldevice`
(`from vllm.triton_utils import tl, tldevice, triton`, moe.py),
so the import shape is in place. Libdevice symbols exist
(`exp2`, `rcp_rn`, `rsqrt` — §1). Declined anyway:

1. **No exact identity (bar 1 fails).** The PTX ops are
   deliberately approximate: `_silu`'s own comment says
   "sigmoid = rcp.approx(1 + ex2.approx(-g * log2(e))): the
   instructions of FlashInfer's W4A16 MoE epilogue (and TRTLLM's)".
   `libdevice.exp2` / `rcp_rn` are the ACCURATE versions, not the
   approx instructions. Replacing them changes the numerics the
   file documents matching FlashInfer bit-for-bit. The module
   docstring even claims "sigmoid/renormalization are fp32 (exact
   exp/division)" while the code uses approx ops — a contradiction
   no desk check can resolve. Whether the change matters after the
   final BF16 rounding is a stand numerics comparison, not a desk
   proof. (Contrast ssm: `rint` == `cvt.rni`, ties-to-even, an
   exact finite-input identity Astra verified.)
2. **Not reachable on RDNA (bar 2 fails).** `flint/model.py:73-80`
   `_flint_kernels()` returns False unless
   `is_device_capability_family(100)`; family is 110 on gfx1101 /
   120 on gfx1201. The docstring: "Flint's kernels serve the BF16
   and NVFP4 checkpoints on a single SM100 GPU". Flint is SM100-only
   by design, not by accident. The replacement would fix no
   compile failure that can occur today.
3. **Does not make any kernel portable (bar 3 fails).** The same
   files still contain the e2m1 dequant (`_DEQUANT_ASM`,
   moe.py:121, `cvt.rn.bf16x2/f16x2.e2m1x2` — no libdevice
   equivalent) and 6 unguarded `gdc_wait` calls (moe.py
   :250/:319/:370/:413/:452/:499). After the replacement the
   kernels still would not compile on HIP if the family gate ever
   opened. The slice achieves no portability goal.
4. **HIP lowering unproven on top.** As with ssm's `rint`
   (Astra P1), symbol existence in Triton's Python libdevice
   module does not establish that `exp2` / `rcp_rn` / `rsqrt`
   lower on the HIP backend. A stand compile is required — and
   there is no stand path for these kernels (bar 2).

## 4. The 12 caller-gated generic PTX sites — why none works

- `act_nvfp4_quant.py:29` (`rcp.approx.ftz.f32`): only site with
  a possible libdevice equivalent (`rcp_rn`) — but its siblings
  in the same file are e4m3 (:46) and e2m1 (:117), both without
  equivalents, and the file is an NVFP4 CUDA quant path with no
  ROCm caller found at desk level. Replacing one of three ops
  makes nothing portable.
- `engram_pool/rows.py:50` (`ld.acquire.gpu.global.b64`),
  `:84` (`trap;`), `rdma.py:413` (`membar.sys`): memory fence /
  acquire-load / trap. No libdevice equivalent for a fence or a
  trap; the acquire-load's Triton form is a different primitive
  (`tl.atomic_add(..., sem="acquire")`, as used in
  dcp_topk_direct.py:85 — not the same op). Imported only from
  nvidia/xpu model code.
- `dcp_topk_direct.py:89` (conditional `trap`): no equivalent;
  a trap by design.
- `deepseek_v32/common/kernels.py:332` (e2m1x2, bit-exactness
  comment: "Same instruction the CUDA writer uses, so the two are
  bit-exact by construction"): e2m1, excluded by the brief.

## 5. Process notes

- The fresh vLLM clone at
  `~/workspace/agent-chat/tmp-verify/triton-1/vllm-full` (HEAD
  6ddf0953) failed an execution-risk check on the clone step and
  was used READING-ONLY: enumeration, `git grep`, file reads.
  No test, import, build, or `git` command was run inside it
  after the flag, and no execution was run from it at all.
  The parent's pinned clone
  (`~/workspace/radeon-upstream/t1-scan/repos/vllm`) remains the
  execution substrate for desk tests; it was not modified.
- No package files (patch/test/repro/README) were produced: there
  is no slice to package. Producing one would have meant forcing
  the flint helpers against the four reasons in §3.

## 6. What could be next instead (parent decision, not taken here)

1. **Flint helpers as a stand-numerics item, not a desk patch:**
   on the stand, compare `_silu`/`_rsqrt` outputs approx-PTX vs
   libdevice-accurate across the BF16 rounding boundary; only if
   the difference never flips a BF16 bit does the replacement
   become desk-safe. Until then the numbers stay as the author
   wrote them.
2. **Draft-3 stand item, already recorded:** the compile probe /
   op-matrix scope must cover generic-tldevice `exp`, `tanh`,
   `log1p`, `isnan` directly (Vitalya id415 note 2). That is
   probe scope, not a patch — it belongs to the §1.9 probe work.
3. **Track pivot (needs a parent decision):** if the Triton track
   is to produce desk artifacts, the remaining T-1 material is
   guards, not replacements (caller-audit D-LATENT items, flint
   gdc_wait call-site guards). That changes the track's shape
   from "portable replacements" to "guards + stand items" and
   should not be assumed unilaterally.

## NOT VERIFIED

- No PyTorch/vLLM build, no GPU run: this survey is source
  reading + count reproduction only.
- Libdevice symbol existence was checked against triton MAIN, not
  the pinned ROCm Triton module (commit 3ef50218…); HIP lowering
  of `exp2` / `rcp_rn` / `rsqrt` is unproven either way.
- The `ex2.approx` vs `exp2` numerics question is open until a
  stand comparison exists.
