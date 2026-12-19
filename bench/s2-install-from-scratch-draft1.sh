#!/usr/bin/env bash
# S-2: install from scratch on clean Ubuntu 24.04 (draft 1)
# Plan §2.4 S-2. Acceptance: script in the project repo; from-scratch run
# documented (log). Verified by a run on a clean system, not "works for me".
# STATUS: DRAFT — NOT run on a clean system yet. Verification run pending
# (needs a clean VM/machine). Repo URLs / index URLs marked VERIFY.
#
# Target stack (plan §0): ROCm 10.2.0, PyTorch 2.14.0+rocm10.2.0,
# vLLM 0.32.0 / 0.34.0, Triton 3.8.0, Python 3.14, llama.cpp b12836,
# bitsandbytes 0.50.0, FlashAttention-2 (CK backend).
# Target GPU: RX 9070 XT (gfx1201), 16GB. Also: RX 7800 XT (gfx1101).
set -euo pipefail
LOG="${LOG:-$HOME/rdna-install-$(date +%Y%m%d-%H%M).log}"
exec > >(tee -a "$LOG") 2>&1
echo "== S-2 draft 1 — log: $LOG"

check() { # check <label> <command...>
  local label="$1"; shift
  echo "--- check: $label"
  if "$@" >/dev/null 2>&1; then echo "OK: $label"; else
    echo "FAIL: $label (see log)"; exit 1; fi
}

echo "== step 0: OS + GPU present"
check "ubuntu-24.04" grep -q '24.04' /etc/os-release
check "gpu-visible" sh -c 'lspci | grep -qi amd'
check "python3.14" python3 --version

echo "== step 1: AMD GPU driver + ROCm 10.2"
# VERIFY: amdgpu-install repo URL for ROCm 10.2 on the clean machine
# (AMD ROCm 10.2 install docs). Standard shape:
#   wget AMDGPU installer .deb, apt install, amdgpu-install --usecase=rocm
sudo apt update && sudo apt install -y wget gnupg2
# TODO: fill the exact amdgpu-install .deb URL for ROCm 10.2.0 here.
echo "TODO: amdgpu-install URL for ROCm 10.2.0 — fill from ROCm install docs"
# sudo amdgpu-install --usecase=rocm -y
# sudo usermod -aG render,video "$USER"   # re-login after this step
check "rocminfo" rocminfo
check "gfx1201-or-gfx1101" sh -c 'rocminfo | grep -Eq "gfx1201|gfx1101"'

echo "== step 2: PyTorch 2.14.0+rocm10.2.0"
# VERIFY: pip index URL for ROCm 10.2 wheels on the clean machine.
python3 -m pip install --upgrade pip
pip install "torch==2.14.0+rocm10.2.0" --index-url https://download.pytorch.org/whl/rocm10.2
check "torch-import" python3 -c "import torch; print(torch.__version__)"
check "torch-hip" python3 -c "import torch; assert torch.cuda.is_available()"

echo "== step 3: vLLM"
# vLLM 0.32.0 (ROCm 10.2 stack) — pip route; Docker route is S-1.
pip install "vllm==0.32.0"
check "vllm-version" python3 -c "import vllm; print(vllm.__version__)"
# RDNA env defaults (plan §1.2). Export for the smoke test below.
export GPU_MAX_HW_QUEUES=1
export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_USE_AITER_RMSNORM=0

echo "== step 4: llama.cpp b12836 (HIP, gfx1201/gfx1100)"
sudo apt install -y git cmake build-essential
git clone --depth 1 --branch b12836 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp
cmake -S /opt/llama.cpp -B /opt/llama.cpp/build \
  -DGGML_HIPBLAS=ON -DAMDGPU_TARGETS="gfx1201;gfx1100" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /opt/llama.cpp/build -j"$(nproc)"
check "llama-bench-help" /opt/llama.cpp/build/bin/llama-bench --help

echo "== step 5: ComfyUI"
git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI
pip install --no-cache-dir -r /opt/ComfyUI/requirements.txt
check "comfyui-import" python3 -c "import sys; sys.path.insert(0, '/opt/ComfyUI'); import comfy; print('comfy ok')"

echo "== step 6: bitsandbytes 0.50.0 (smoke)"
pip install "bitsandbytes==0.50.0"
check "bnb-import" python3 -c "import bitsandbytes as bnb; print(bnb.__version__)"

echo "== smoke tests"
check "vllm-offline-smoke" python3 -c "
from vllm import LLM, SamplingParams
llm = LLM(model='Qwen/Qwen3-8B', max_model_len=512)
out = llm.generate(['Hello'], SamplingParams(max_tokens=8))
print(out[0].outputs[0].text)"
echo "== ALL STEPS OK — log: $LOG"
