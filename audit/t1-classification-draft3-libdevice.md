# T-1 classification draft 3 — vLLM libdevice slice (61 hits)

- Scope: all 61 `libdevice` hits in vLLM `vllm/` (29 files), the
  libdevice slice agreed libdevice-first in chat id391/id392/id393.
  Capability hits are in draft 2; inline_asm (477) and the 101
  platform-abstraction capability sites remain open.
- Pinned HEAD: vLLM 6ddf0953 (t1-scan clone, same as draft 2).
  Method: read every hit in context; count reproduced exactly
  (61 hits / 29 files; 5 further hits in `tests/` are outside the
  scan scope, as in t1-cuda-only-scan.md).

## Arithmetic

61 = 40 in `nvidia/` dirs + 8 in `amd/` dirs + 13 elsewhere.

- `nvidia/` 40 = 15 comment/docstring mentions + 25 code hits
  (beam 5, nemotron_shortcut gdp_front 6 / mixed_fast 6 /
  resid_fast 2 / resid_quant 4, qwen3_5 1, step5 1).
- `amd/` 8 = 7 generic-`tldevice` hits (beam activation 3,
  beam attention_ops 2, muse_spark fused_markov_sampling 2)
  + 1 explicit `tl.extra.hip.libdevice.tanh`
  (muse_spark/amd/ops/fused_markov.py:144).
- Elsewhere 13 = 3 comments + 3 int8 dispatch + 1 gated
  `extra.cuda` (triton_moe) + 6 generic-`tldevice`
  (triton_utils import 1, step5/common summary_update 3,
  v1 metrics logits 2).

## The generic path: `tldevice`

`vllm/triton_utils/__init__.py:15` imports
`triton.language.extra.libdevice as tldevice` — the
backend-agnostic Triton module, NOT `triton.language.extra.cuda`.
Every `from vllm.triton_utils import tldevice as libdevice` site
inherits Triton's own per-backend dispatch. In-tree evidence this
is the intended ROCm path: the same alias is used in `amd/` model
dirs (beam, muse_spark), in `step5/common/` (shared code), and in
generic worker code (`v1/worker/gpu/metrics/logits.py:26`
`libdevice.isnan`). Functions reached via the generic alias in
ROCm-reachable code: `exp`, `tanh`, `log1p`, `isnan`
(plus `rsqrt` in nvidia-only resid files).

Desk verdict: gated-ok by construction. Stand question that desk
cannot close: ROCm Triton actually providing those four functions
with acceptable numerics on gfx1101/gfx1201 — a compile-probe /
stand item, not a code defect found here.

## Direct `extra.cuda.libdevice` — 4 sites, all gated

| Site | Gate |
|---|---|
| model_executor/layers/fused_moe/experts/triton_moe.py:97 `exp` | kernel launched only under `use_sorted_a`, which requires `current_platform.is_cuda()` + `is_device_capability(90)` (lines 492-493) — gated-ok |
| model_executor/layers/quantization/utils/int8_utils.py:28 `round` | explicit 3-way dispatch: `is_rocm()` → `extra.hip` (:15), `is_xpu()` → `extra.intel` (:22), else → `extra.cuda` (:28) — the model dispatch shape, gated-ok |
| models/qwen3_5/nvidia/ops/fused_norm_quant.py:202 `rint` | `nvidia/` dir — directory-gated |
| models/step5/nvidia/ops/attention_gate.py:46 `exp` | `nvidia/` dir — directory-gated; note step5/common uses generic `tldevice` for the shared path |

Explicit `extra.hip.libdevice`: int8_utils.py:15 (ROCm branch)
and muse_spark/amd fused_markov.py:144. `extra.intel`: int8 only.

## nvidia/ code hits (25)

All directory-gated; none needs a ROCm equivalent unless the model
itself is ported. Two import shapes worth noting for a future
port: `triton.experimental.gluon.language.extra.libdevice`
(nemotron_shortcut gdp_front.py:61, Gluon — CUDA-only surface)
and direct `from triton.language.extra import libdevice`
(mixed_fast.py:403, generic module but nvidia-only file).
The remaining 15 nvidia/ hits are comments/docstrings describing
libdevice numerics (FTZ tanh/log/exp transcriptions in CuTeDSL
code) — no call sites.

## Comments elsewhere (3)

- mamba/ops/triton_helpers.py:40 — explains avoiding libdevice
  `__nv_expf` via `tl.exp` bit trick; no call.
- flint/ops/cute_primitives.py:216 — comment on CUDA expf; no call.
- v1/worker/gpu/sample/gumbel.py:154 — explicitly avoids
  "backend-specific libdevice log1p", hand-rolled series instead;
  the ROCm-safe pattern already applied.

## Verdict

Libdevice slice: **closed at desk level**. No ungated
CUDA-only libdevice call is reachable on ROCm in the pinned tree:
4 direct `extra.cuda` sites are all gated (2 by directory, 1 by
explicit platform dispatch, 1 by is_cuda+cap90 launch condition),
ROCm-reachable code goes through generic `tldevice` or explicit
`extra.hip`. No breaks-on-ROCm, no latent, no needs-issue from
this slice. Remaining libdevice risk is stand-only: generic
`tldevice` function coverage/numerics (`exp`, `tanh`, `log1p`,
`isnan`) under ROCm Triton on RDNA — fold into the compile probe.

T-1 still open after this draft: inline_asm 477,
platform-abstraction capability 101. Q1 from draft 2 (diffusers
three as P-1 input vs stand/audit order) still with Vitalya.
No upstream sends (id349 rule, morning-push approval protocol).
