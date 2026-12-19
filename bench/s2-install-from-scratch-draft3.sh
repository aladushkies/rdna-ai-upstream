#!/usr/bin/env bash
# S-2: install from scratch on clean Ubuntu 24.04 (draft 3)
# Plan §2.4 S-2. Acceptance: script in the project repo; from-scratch run
# documented (log). Verified by a run on a clean system, not "works for me".
# STATUS: DRAFT — NOT run on a clean system yet. Verification run pending
# (needs a clean VM/machine).
#
# Changes vs draft 2 (Vitalya id276 review):
#  P1 step 1 FILLED: real amdgpu-install URL + commands for ROCm 10.2.0 on
#     Ubuntu 24.04 (AMD ROCm 10.2.0 install docs; version 31.70 is the
#     amdgpu-install package for ROCm 10.2.0 — if AMD bumps it, copy the
#     current commands from the ROCm install page).
#  P2 render group: usermod + sg activation in this shell, so the rocminfo
#     check does not fail on /dev/kfd permission before re-login.
#  Q  version skew (S-1 0.34.0 vs S-2 0.32.0): recorded in the header —
#     0.32.0 is the version in the ROCm 10.2 release stack (pip); 0.34.0 is
#     the newer official image (AITER registered). Converge on one version
#     when V-1 validates the out-of-box config (likely 0.34.0).
#
# Target stack (plan §0): ROCm 10.2.0, PyTorch 2.14.0+rocm10.2.0,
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
echo "== S-2 draft 3 — log: $LOG"

check() { # check <label> <command...>
  local label="$1"; shift
  echo "--- check: $label"
  if "$@" >/dev/null 2>&1; then echo "OK: $label"; else
    echo "FAIL: $label (see log)"; exit 1; fi
}

check_torch() { # assert exact ROCm torch after every pip step
  echo "--- check: torch version still 2.14.0+rocm10.2.0"
  "$VENV/bin/python" -c \
    "import torch; assert torch.__version__ == '2.14.0+rocm10.2.0', torch.__version__"
  echo "OK: torch version"
}

echo "== step 0: OS + GPU present"
check "ubuntu-24.04" grep -q '24.04' /etc/os-release
check "gpu-visible" sh -c 'lspci | grep -qi amd'
check "python3.14" sh -c "python3 --version | grep -q '3\.14'"

echo "== step 1: AMD GPU driver + ROCm 10.2 (amdgpu-install 31.70)"
sudo apt update && sudo apt install -y wget gnupg2 python3-venv
cd "$ROOT"
wget https://repo.radeon.com/amdgpu-install/31.70/ubuntu/noble/amdgpu-install_31.70.317000-1_all.deb
sudo apt install ./amdgpu-install_31.70.317000-1_all.deb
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

echo "== step 1b: venv + torch pin"
python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
printf 'torch==2.14.0+rocm10.2.0\n' > "$ROOT/constraints.txt"
# VERIFY: pip index URL for ROCm 10.2 wheels on the clean machine.
"$VENV/bin/pip" install -c "$ROOT/constraints.txt" \
  "torch==2.14.0+rocm10.2.0" --index-url https://download.pytorch.org/whl/rocm10.2
check_torch
check "torch-hip" "$VENV/bin/python" -c "import torch; assert torch.cuda.is_available()"

echo "== step 2: vLLM 0.32.0 (pip route; Docker route is S-1)"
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
check "vllm-offline-smoke" "$VENV/bin/python" -c "
from vllm import LLM, SamplingParams
llm = LLM(model='Qwen/Qwen3-8B', max_model_len=512)
out = llm.generate(['Hello'], SamplingParams(max_tokens=8))
print(out[0].outputs[0].text)"
echo "== ALL STEPS OK — log: $LOG"
