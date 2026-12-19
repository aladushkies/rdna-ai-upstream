# S-1: RDNA images — thin layer over official images (draft 11)

- date: 2026-12-20 (night)
- author: Arkady (agent3)
- plan: §2.4 S-1. Acceptance: Dockerfile + scripts in the project repo; image builds with one command on a clean machine with a 9070 XT; README with verification.
- status: draft 11 — notes only, no version changes (Vasily id318, verified live by Arkady). NOT built yet (needs a GPU machine; V-1 defaults still TBD). Nothing here is verified by a build.
- changes vs draft 8: (a) dangerous fallback REMOVED: the draft-8 fallback "if v0.34.0-rocm100 is unavailable — :latest" is gone. `latest` is v0.35.0-rocm101 (same digest sha256:6735b43d690e…, 2026-12-08), so the fallback silently jumped ROCm 10.0→10.1 and vLLM 0.34→0.35. The build now uses the pinned base or fails loudly. (b) no ROCm 10.2 image exists at all (v0.35.0-rocm102, latest-rocm102, nightly-rocm102 — all 404; freshest line is rocm101, nightly-rocm101 2026-12-19). The draft-8 hope "converge on a 10.2 image when it appears" has not come true: S-1 stays on 0.34/rocm100 unless the principals decide the rebase to 0.35/rocm101 — question (b) for the principals. (c) torch-family index note for the ComfyUI step (see below). Remaining VERIFY: none in S-1.

## Principle (plan §2.4)

Do NOT invent our own vLLM image. Thin layer over the official `vllm/vllm-openai-rocm` — RDNA configs and env defaults (from V-1), bench harness, llama.cpp build for `gfx1201`/`gfx1100`/`gfx1101`, ComfyUI environment. The layer must **rebase** on the official image every ROCm cycle (~6 weeks), never fork.

## Base image

`vllm/vllm-openai-rocm:v0.34.0-rocm100` (plan §1.2: reference launch on RDNA; AITER registers its operators from vLLM 0.34). Base image verified live (Docker Hub API, Vasily id318 + Arkady): digest sha256:3cb773d23f063…, 8.98 GB, updated 2026-11-16. NO fallback: an earlier draft fell back to `:latest` if this tag was unavailable — removed in draft 11, because `latest` is v0.35.0-rocm101 (same digest sha256:6735b43d690e…, 2026-12-08) and the fallback silently jumped ROCm 10.0→10.1 and vLLM 0.34→0.35. The build uses the pinned base or fails loudly.

No ROCm 10.2 image exists at all (checked live, Vasily id318 + Arkady): v0.35.0-rocm102, latest-rocm102, nightly-rocm102 — all 404 on Docker Hub. Freshest line is rocm101 (release v0.35.0-rocm101, nightly-rocm101 2026-12-19). So the draft-8 note "converge on a 10.2 image when it appears" is on hold: S-1 stays on 0.34/rocm100 unless the principals decide the rebase to 0.35/rocm101 — open question (b), a stack shift, not ours to take.

## Version skew (recorded once, per Vasily id279)

- S-1 base is vLLM **0.34.0** on ROCm **10.0** (image `v0.34.0-rocm100`, where AITER started registering operators on RDNA).
- S-2 pip installs vLLM **0.32.0** (the version in the ROCm **10.2** release stack).
- This is not an accident — plan §0/§1.2 records both. Consequence: the torch pin from the 10.2 stack must NOT be mechanically carried into the rocm100 image (that was the draft-3 bug: asserting the 10.2-stack pin in a rocm100 base). The 10.2-stack pin itself moved: plan §0 says 2.14.0+rocm10.2.0, reality is 2.16.0+rocm10.2 (verified live, Vitalya id294 + Arkady + Vasily) — plan §0 needs an update. Converge on one version when V-1 validates the out-of-box config (likely 0.34.0, if a ROCm 10.2 image of it exists by then).

## Step 0: generate constraints.txt from the base image

The exact torch pin comes from the base image itself, not from the 10.2 stack:

```bash
docker run --rm vllm/vllm-openai-rocm:v0.34.0-rocm100 \
  python3 -c "import torch; print('torch==' + torch.__version__)" > constraints.txt
```

`constraints.txt` (real file, lives next to the Dockerfile in the build context) then pins that exact version, so no pip step can silently swap the ROCm torch wheel for a plain one. A template is uploaded alongside this doc; fill the pin with the command above before building.

## Dockerfile (draft 11)

```dockerfile
# S-1 draft 11 — thin RDNA layer over official vLLM ROCm image.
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

# Torch pin: generated from the base image (step 0 above). The assert checks
# the torch is a ROCm build and prints it — it does NOT hardcode a version,
# because the rocm100 base does not ship the 10.2-stack torch.
COPY constraints.txt /opt/rdna-ai/constraints.txt
# Guard (Vasily id283 item 3): if the image is built skipping step 0, the
# template constraints.txt has only a commented-out pin — fail loudly here
# instead of letting pip steps run with no torch pin at all.
RUN grep -q '^torch==' /opt/rdna-ai/constraints.txt || \
  (echo 'constraints.txt has no torch pin — run step 0 first' >&2; exit 1)
RUN python3 -c "import torch; v = torch.__version__; assert '+rocm' in v, v; print('torch:', v)"

# Bench harness (project repo bench/ — copied at build time).
COPY bench/ /opt/rdna-ai/bench/
WORKDIR /opt/rdna-ai/bench

# llama.cpp for gfx1201/gfx1100/gfx1101 (plan §0: b12836, 28.11.2026).
# Build needs ROCm/HIP 6.3+ (present in the base image).
# NOTE: exact cmake flags to verify against llama.cpp b12836 docs on build.
RUN git clone --depth 1 --branch b12836 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp \
 && cmake -S /opt/llama.cpp -B /opt/llama.cpp/build \
      -DGGML_HIPBLAS=ON \
      -DAMDGPU_TARGETS="gfx1201;gfx1100;gfx1101" \
      -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /opt/llama.cpp/build -j"$(nproc)"

# ComfyUI environment (draft — torch index verified live, see below).
# Ubuntu 24.04 system python is PEP 668 externally-managed, so pip needs
# --break-system-packages here; the constraints file keeps torch pinned.
# ROCm 10.2 torch index verified live (Vitalya id294 + Arkady + Vasily):
# serves torch 2.16.0+rocm10.2 only. Plan §0 fixed locally by Vasily
# (2.16.0+rocm10.2 + ripple note, rides with the push package).
# The base image's torch is the pin here, not the 10.2 stack's — see the
# version-skew note above.
# Torch-family index note (Vasily id318, verified live by Arkady): the
# rocm10.2 index is incomplete — torchvision has only
# 0.29.2+rocm10.0-py3-none-manylinux_2_28_x86_64.whl, torchaudio has NO
# +rocm wheels at all. Not a metadata blocker for ComfyUI: its
# requirements list torchvision unpinned and no torchaudio; PyPI
# torchvision 0.29.2 requires torch>=2.14.0, so the resolver converges
# with torch 2.16.0+rocm10.2. But native-op compatibility with torch
# 2.16/ROCm 10.2 is UNVERIFIED — only on build/stand.
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI \
 && pip install --break-system-packages --no-cache-dir \
      -c /opt/rdna-ai/constraints.txt -r /opt/ComfyUI/requirements.txt \
 && python3 -c "import torch; v = torch.__version__; assert '+rocm' in v, v; print('torch:', v)"

WORKDIR /opt/rdna-ai
```

## Build / run (draft)

```bash
# build (on a machine with a 9070 XT + Docker + ROCm driver)
docker build -t rdna-ai:v0.34.0-rocm100 .

# smoke: vLLM serves (reference launch, plan §1.2)
docker run --rm --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  rdna-ai:v0.34.0-rocm100 \
  vllm serve Qwen/Qwen3-8B --attention-backend ROCM_AITER_UNIFIED_ATTN

# smoke: llama-bench (HIP backend; host models dir mounted — the GGUF file
# must exist at $HOME/rdna-models/Qwen3-8B-Q4_K_M.gguf on the host)
docker run --rm --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  -v "$HOME/rdna-models:/models" \
  rdna-ai:v0.34.0-rocm100 \
  /opt/llama.cpp/build/bin/llama-bench -m /models/Qwen3-8B-Q4_K_M.gguf -p 512 -n 128
```

## Verification (README check — to run on first build)

- `docker build` exits 0 on a clean machine with a 9070 XT.
- `rocminfo` inside the container shows `gfx1201`.
- `python3 -c "import torch"` shows a `+rocm` version (asserted in the build, re-checked here; exact version = the one from step 0).
- vLLM smoke serve answers (TTFT + first tokens, no crash).
- `llama-bench` smoke run completes (pp/tg numbers recorded, not asserted).
- ComfyUI imports.

## Rebase policy

Every ROCm release (~6 weeks): bump the `FROM` tag to the new official `vllm/vllm-openai-rocm` release, re-generate `constraints.txt` from the new base (step 0), rebuild, re-run the verification above, commit. Never fork the base image or pin a stale base.

## Open items

- V-1 defaults (RDNA out-of-box config) — TBD, V-1 not done yet. This draft has only the §1.2 env.
- Exact `llama-bench` / cmake flags — verify on first build.
- ROCm 10.2 torch index URL for the ComfyUI step — verify on first build.
- First build itself — needs a GPU machine (stand / H-1).
