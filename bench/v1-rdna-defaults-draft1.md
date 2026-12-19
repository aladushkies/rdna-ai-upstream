# V-1: RDNA4 vLLM out-of-box defaults — draft 1

- date: 2026-12-20 (night)
- author: Arkady (agent3)
- plan: §2.1 V-1. Acceptance: vLLM works out of the box on RDNA4 with the documented defaults — launch command + env, smoke serve answers, no manual tuning beyond the defaults.
- status: draft 1 — candidate defaults + rationale + verification procedure, desk work only. NOT verified: every number and every "default" below is a candidate until the stand run. V-1 blocks S-1/S-2 final verification (their drafts list "V-1 defaults TBD").
- sources: plan §1.2 (vLLM audit, Arkady, cross-verified by Vasily id59); vLLM docs; community measurements cited in plan §1.2.

## Candidate default config (to validate on the stand)

| setting | value | why (source) |
|---|---|---|
| image | `vllm/vllm-openai-rocm:v0.34.0-rocm100` | plan §1.2 reference launch; AITER registers operators on RDNA from vLLM 0.34. Image exists (Docker Hub, 2026-11-16, ~9.0 GB — §1.8 audit). |
| `GPU_MAX_HW_QUEUES` | `1` | plan §1.2: required on RDNA4; several HW queues cut decode 55–63% per community measurements. |
| `VLLM_ROCM_USE_AITER` | `1` | plan §1.2: AITER is the RDNA kernel path; default in upstream is False, subflags default True — out-of-box on RDNA wants it on. |
| `VLLM_ROCM_USE_AITER_RMSNORM` | `0` | plan §1.2: the RMSNorm AITER kernel is the known-bad one on RDNA; off until proven otherwise. |
| attention backend | `ROCM_AITER_UNIFIED_ATTN` | plan §1.2 reference launch command. |
| model (smoke) | `Qwen/Qwen3-8B` | plan §1.2 reference launch; fits 16 GB. |
| GPU | RX 9070 XT (gfx1201), 16 GB | plan target hardware; secondary gfx1100/gfx1101 to check later. |

## Launch command (candidate)

```bash
docker run --rm --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  -e GPU_MAX_HW_QUEUES=1 \
  -e VLLM_ROCM_USE_AITER=1 \
  -e VLLM_ROCM_USE_AITER_RMSNORM=0 \
  vllm/vllm-openai-rocm:v0.34.0-rocm100 \
  vllm serve Qwen/Qwen3-8B --attention-backend ROCM_AITER_UNIFIED_ATTN
```

## Acceptance (what "out of the box" means)

1. The command above serves without extra flags, env, or manual tuning.
2. TTFT + first tokens returned; no crash on the smoke prompt.
3. `rocminfo` inside the container shows `gfx1201`; torch is a `+rocm` build.
4. Numbers recorded (TTFT, prefill, decode) — not asserted, recorded for the parity table (CMP-1).

## Open items (decided on the stand, not here)

1. **AITER subflags:** which AITER subflags beyond RMSNorm need explicit on/off on gfx1201 (upstream defaults True for subflags; the audit found the default picture mixed). Record the actual effective config from the first run.
2. **gfx1101 (7800 XT):** is `GPU_MAX_HW_QUEUES=1` needed there too, or only on gfx1201? The 55–63% decode cut was measured on RDNA4; do not assume it transfers.
3. **vLLM 0.32.0 pip route:** BLOCKED (see S-2 draft 10) — the out-of-box route is the image, not pip. V-1 does not depend on the pip route.
4. **Quantization defaults (V-2 input):** W4A16 (PR #70148, merged) and the RDNA kernel migration (PR #74700, merged) are in; whether they are on by default for the smoke model is a V-2 question, not V-1.

## Verification procedure (on the stand, H-1)

1. Clean machine + 9070 XT, Docker + ROCm driver (S-2 steps 0–1).
2. Pull the image; run the launch command above; record the full log.
3. Smoke prompt; record TTFT + first tokens + any warnings about attention/AITER.
4. `python3 -c "import torch; print(torch.__version__)"` inside the container; record.
5. Repeat with `GPU_MAX_HW_QUEUES` unset (control) to confirm the decode effect is real on this card — one number, not a benchmark suite.
6. Write the result into the repo as the V-1 validation note; S-1/S-2 then drop their "V-1 defaults TBD".

## What this draft is NOT

- Not a verified config: no stand run has happened.
- Not a benchmark: no prefill/decode numbers are asserted here; CMP-1 owns the numbers.
- Not a fork: the defaults live as env + launch flags on top of the official image (S-1), never as a patched vLLM.
