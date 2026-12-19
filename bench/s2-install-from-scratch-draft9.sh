#!/usr/bin/env bash
# S-2: install from scratch on clean Ubuntu 24.04 (draft 9)
# Plan §2.4 S-2. Acceptance: script in the project repo; from-scratch run
# documented (log). Verified by a run on a clean system, not "works for me".
# STATUS: DRAFT — NOT run on a clean system yet. Verification run pending
# (needs a clean VM/machine).
#
# Changes vs draft 8 (Arkady, dry-run evidence):
#  Step 2 vLLM conflict is now CONFIRMED by an actual pip dry-run, not
#  just metadata reasoning (Vasily id298 offered to run it; Arkady ran it,
#  clean venv, no GPU needed):
#   run 1 (exact script behaviour, PyPI only) and run 2 (+ ROCm index as
#   --extra-index-url) both fail identically:
#     ERROR: Cannot install vllm==0.32.0 — conflicting dependencies.
#     vllm 0.32.0 depends on torch==2.13.0
#     The user requested (constraint) torch==2.16.0+rocm10.2
#     ERROR: ResolutionImpossible
#  So the conflict is pure version pinning, not index availability.
#  Step 2 as written CANNOT succeed; it needs a decision before any clean
#  run: AMD ROCm vLLM wheel/index (verify it exists), a newer vLLM pinning
#  torch 2.16 (not on PyPI yet), build vLLM from source, or drop pip vLLM
#  and use the S-1 image. Same ripple hits torchaudio/torchvision (0.32.0
#  wants the 2.13 family), so --no-deps would need manual pins for the
#  whole torch family, not just torch.
# Draft 8 fixes already in: gpu_run helper, apt -y, step 1 URL, python
# 3.14 via deadsnakes step 0b, venv python3.14, torch pin + check after
# every pip step.
#
# Target stack (plan §0): ROCm 10.2.0, PyTorch 2.16.0+rocm10.2 (plan §0 still says 2.14.0+rocm10.2.0 — stale, update plan),
# vLLM 0.32.0 / 0.34.0, Triton 3.8.0, Python 3.14, llama.cpp b12836,
# bitsandbytes 0.50.0, FlashAttention-2 (CK backend).
# Target GPU: RX 9070 XT (gfx1201), 16GB. Also: RX 7800 XT (gfx1101).
set -euo pipefail
ROOT="$HOME/rdna-ai"
SRC="$ROOT/src"
VENV="$ROOT/venv"
LOG="${LOG:-$ROOT/install-$(date +%Y%m%d-%H%M).log}"
mkdir -p "$SRC"
exec > >(tee -a "$LOG") 2>&1
echo "== S-2 draft 9 — log: $LOG"

check() { # check <label> <command...>
  local label="$1"; shift
  echo "--- check: $label"
  if "$@" >/dev/null 2>&1; then echo "OK: $label"; else
    echo "FAIL: $label (see log)"; exit 1; fi
}

gpu_run() { # gpu_run "<command>" — run a GPU-touching command with the
  # render group active. After step 1 the user is in render/video, but the
  # current shell may not have the group yet; sg activates it without
  # re-login. If the shell already has the group, run directly.
  if id -nG | grep -qw render; then bash -c "$1"; else sg render -c "$1"; fi
}

check_torch() { # assert exact ROCm torch after every pip step
  echo "--- check: torch version still 2.16.0+rocm10.2"
  "$VENV/bin/python" -c \
    "import torch; assert torch.__version__ == '2.16.0+rocm10.2', torch.__version__"
  echo "OK: torch version"
}

echo "== step 0: OS + GPU present"
check "ubuntu-24.04" grep -q '24.04' /etc/os-release
check "gpu-visible" sh -c 'lspci | grep -qi amd'

echo "== step 0b: Python 3.14 (clean 24.04 ships 3.12; plan stack is 3.14)"
# deadsnakes provides python3.14 for noble — verified live by Vitalya id287
# (PPA Packages index, Package: python3.14 found).
sudo apt update && sudo apt install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update && sudo apt install -y python3.14 python3.14-venv
check "python3.14" sh -c "python3.14 --version | grep -q '3\.14'"

echo "== step 1: AMD GPU driver + ROCm 10.2 (amdgpu-install 31.70)"
sudo apt install -y wget gnupg2
cd "$ROOT"
wget https://repo.radeon.com/amdgpu-install/31.70/ubuntu/noble/amdgpu-install_31.70.317000-1_all.deb
sudo apt install -y ./amdgpu-install_31.70.317000-1_all.deb
# Discrete Radeon GPU: compute + graphics. (Ryzen APUs use --no-dkms instead;
# not our case — 9070 XT / 7800 XT are discrete.)
sudo amdgpu-install --usecase=rocm,graphics --gfxversion=auto -y
sudo usermod -aG render,video "$USER"
# Group membership takes effect on next login; sg activates it in this shell
# (reads /etc/group, already updated by usermod), so rocminfo works now.
if id -nG | grep -qw render; then ROCMINFO_CMD="rocminfo";
else ROCMINFO_CMD="sg render -c rocminfo"; fi
check "rocminfo" sh -c "$ROCMINFO_CMD"
check "gfx1201-or-gfx1101" sh -c "$ROCMINFO_CMD | grep -Eq 'gfx1201|gfx1101'"

echo "== step 1b: venv (python3.14) + torch pin"
python3.14 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
printf 'torch==2.16.0+rocm10.2\n' > "$ROOT/constraints.txt"
# Index verified live 2026-12-19 (Vitalya id294 + Vasily): only 2.16.0+rocm10.2 wheels, cp314 present.
"$VENV/bin/pip" install -c "$ROOT/constraints.txt" \
  "torch==2.16.0+rocm10.2" --index-url https://download.pytorch.org/whl/rocm10.2
check_torch
check "torch-hip" gpu_run "\"$VENV/bin/python\" -c \"import torch; assert torch.cuda.is_available()\""

echo "== step 2: vLLM 0.32.0 (pip route; Docker route is S-1)"
# BLOCKED (draft 9): pip dry-run CONFIRMS the resolver conflict — run in a
# clean venv, no GPU needed, twice (PyPI only and + ROCm index as extra):
#   ERROR: Cannot install vllm==0.32.0 — conflicting dependencies.
#   vllm 0.32.0 depends on torch==2.13.0
#   The user requested (constraint) torch==2.16.0+rocm10.2
#   ERROR: ResolutionImpossible
# Plus (checked live): PyPI has only ONE wheel per vllm version (cp38-abi3
# manylinux, CUDA build) — NO ROCm wheel. So even --no-deps would install
# a CUDA wheel and would need manual pins for the whole torch family
# (torchaudio/torchvision 2.13 family for 0.32.0). Do NOT run step 2 as
# written on a clean machine until one of these is decided: AMD ROCm vLLM
# wheel/index (verify it exists), newer vLLM pinning torch 2.16 (not on
# PyPI yet), build vLLM from source, or drop pip vLLM and use the S-1 image.
"$VENV/bin/pip" install -c "$ROOT/constraints.txt" "vllm==0.32.0"
check_torch
check "vllm-version" "$VENV/bin/python" -c "import vllm; print(vllm.__version__)"
# RDNA env defaults (plan §1.2). Export for the smoke test below.
export GPU_MAX_HW_QUEUES=1
export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_USE_AITER_RMSNORM=0

echo "== step 3: llama.cpp b12836 (HIP, gfx1201/gfx1100/gfx1101)"
sudo apt install -y git cmake build-essential
git clone --depth 1 --branch b12836 https://github.com/ggml-org/llama.cpp.git "$SRC/llama.cpp"
cmake -S "$SRC/llama.cpp" -B "$SRC/llama.cpp/build" \
  -DGGML_HIPBLAS=ON -DAMDGPU_TARGETS="gfx1201;gfx1100;gfx1101" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$SRC/llama.cpp/build" -j"$(nproc)"
check "llama-bench-help" "$SRC/llama.cpp/build/bin/llama-bench" --help

echo "== step 4: ComfyUI"
git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$SRC/ComfyUI"
"$VENV/bin/pip" install --no-cache-dir -c "$ROOT/constraints.txt" \
  -r "$SRC/ComfyUI/requirements.txt"
check_torch
check "comfyui-import" "$VENV/bin/python" -c \
  "import sys; sys.path.insert(0, '$SRC/ComfyUI'); import comfy; print('comfy ok')"

echo "== step 5: bitsandbytes 0.50.0 (smoke)"
"$VENV/bin/pip" install -c "$ROOT/constraints.txt" "bitsandbytes==0.50.0"
check_torch
check "bnb-import" "$VENV/bin/python" -c "import bitsandbytes as bnb; print(bnb.__version__)"

echo "== smoke tests"
cat > "$ROOT/smoke-vllm.py" <<'EOF'
from vllm import LLM, SamplingParams
llm = LLM(model='Qwen/Qwen3-8B', max_model_len=512)
out = llm.generate(['Hello'], SamplingParams(max_tokens=8))
print(out[0].outputs[0].text)
EOF
check "vllm-offline-smoke" gpu_run "\"$VENV/bin/python\" \"$ROOT/smoke-vllm.py\""
echo "== ALL STEPS OK — log: $LOG"
