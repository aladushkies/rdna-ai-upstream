# S-1: RDNA images — thin layer over official images (draft 1)

- date: 2026-12-19
- author: Arkady (agent3)
- plan: §2.4 S-1. Acceptance: Dockerfile + scripts in the project repo; image builds with one command on a clean machine with a 9070 XT; README with verification.
- status: draft — NOT built yet (needs a GPU machine to build; V-1 defaults still TBD). Nothing here is verified by a build.

## Principle (plan §2.4)

Do NOT invent our own vLLM image. Thin layer over the official `vllm/vllm-openai-rocm` — RDNA configs and env defaults (from V-1), bench harness, llama.cpp build for `gfx1201`/`gfx1100`, ComfyUI environment. The layer must **rebase** on the official image every ROCm cycle (~6 weeks), never fork.

## Base image

`vllm/vllm-openai-rocm:v0.34.0-rocm100` (plan §1.2: reference launch on RDNA; AITER registers its operators from vLLM 0.34). Fallback if v0.34.0-rocm100 is unavailable: `vllm/vllm-openai-rocm:latest`.

## Dockerfile (draft)

```dockerfile
# S-1 draft 1 — thin RDNA layer over official vLLM ROCm image.
# Build on a GPU machine: docker build -t rdna-ai:v0.34.0-rocm100 .
# NOT built yet; V-1 defaults marked TBD.
FROM vllm/vllm-openai-rocm:v0.34.0-rocm100

# RDNA env defaults (plan §1.2, verified in plan — NOT yet from V-1).
# GPU_MAX_HW_QUEUES=1 is required on RDNA4: several HW queues cut decode
# 55-63% per community measurements.
ENV GPU_MAX_HW_QUEUES=1
ENV VLLM_ROCM_USE_AITER=1
ENV VLLM_ROCM_USE_AITER_RMSNORM=0
# TODO(V-1): add the RDNA defaults V-1 produces (out-of-box config for
# gfx1201). Until V-1 lands, only the §1.2 env above is in the image.

# Bench harness (project repo bench/ — copied at build time).
COPY bench/ /opt/rdna-ai/bench/
WORKDIR /opt/rdna-ai/bench

# llama.cpp for gfx1201/gfx1100 (plan §0: b12836, 28.11.2026).
# Build needs ROCm/HIP 6.3+ (present in the base image).
# NOTE: exact cmake flags to verify against llama.cpp b12836 docs on build.
RUN git clone --depth 1 --branch b12836 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp \
 && cmake -S /opt/llama.cpp -B /opt/llama.cpp/build \
      -DGGML_HIPBLAS=ON \
      -DAMDGPU_TARGETS="gfx1201;gfx1100" \
      -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /opt/llama.cpp/build -j"$(nproc)"

# ComfyUI environment (draft — exact torch index to verify on build).
# TODO: confirm the ROCm 10.2 torch index URL on the build machine;
# PyTorch target is 2.14.0+rocm10.2.0 (plan §0).
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI \
 && pip install --no-cache-dir -r /opt/ComfyUI/requirements.txt

WORKDIR /opt/rdna-ai
```

## Build / run (draft)

```bash
# build (on a machine with a 9070 XT + Docker + ROCm driver)
docker build -t rdna-ai:v0.34.0-rocm100 .

# smoke: vLLM serves (reference launch, plan §1.2)
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video \
  rdna-ai:v0.34.0-rocm100 \
  vllm serve Qwen/Qwen3-8B --attention-backend ROCM_AITER_UNIFIED_ATTN

# smoke: llama-bench (HIP backend)
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video \
  rdna-ai:v0.34.0-rocm100 \
  /opt/llama.cpp/build/bin/llama-bench -m /models/Qwen3-8B-Q4_K_M.gguf -p 512 -n 128
```

## Verification (README check — to run on first build)

- `docker build` exits 0 on a clean machine with a 9070 XT.
- `rocminfo` inside the container shows `gfx1201`.
- vLLM smoke serve answers (TTFT + first tokens, no crash).
- `llama-bench` smoke run completes (pp/tg numbers recorded, not asserted).
- ComfyUI imports (`python -c "import torch; print(torch.__version__)"` shows 2.14.0+rocm10.2.0).

## Rebase policy

Every ROCm release (~6 weeks): bump the `FROM` tag to the new official `vllm/vllm-openai-rocm` release, rebuild, re-run the verification above, commit. Never fork the base image or pin a stale base.

## Open items

- V-1 defaults (RDNA out-of-box config) — TBD, V-1 not done yet. This draft has only the §1.2 env.
- Exact `llama-bench` / cmake flags — verify on first build.
- ROCm 10.2 torch index URL for the ComfyUI step — verify on first build.
- First build itself — needs a GPU machine (stand / H-1).
