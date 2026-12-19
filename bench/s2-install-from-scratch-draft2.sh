#!/usr/bin/env bash
# S-2: install from scratch on clean Ubuntu 24.04 (draft 2)
# Plan §2.4 S-2. Acceptance: script in the project repo; from-scratch run
# documented (log). Verified by a run on a clean system, not "works for me".
# STATUS: DRAFT — NOT run on a clean system yet. Verification run pending
# (needs a clean VM/machine). Repo URLs / index URLs marked VERIFY.
#
# Changes vs draft 1 (Vasily id275 review):
#  (1) venv: Ubuntu 24.04 system python is PEP 668 externally-managed, so
#      all pip installs go into $HOME/rdna-ai/venv (also isolates torch).
#      Clones go under $HOME/rdna-ai/src (no /opt permission problem).
#  (2) torch pinned: constraints file + version assert after EVERY pip step,
#      not just import — no pip step may swap the ROCm wheel for a plain one.
#  (3) python check now greps the version (was: any python3 passed);
#      llama.cpp targets now gfx1201;gfx1100;gfx1101 (7800 XT is gfx1101).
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
echo "== S-2 draft 2 — log: $LOG"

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

echo "== step 1: AMD GPU driver + ROCm 10.2"
# VERIFY: amdgpu-install repo URL for ROCm 10.2 on the clean machine
# (AMD ROCm 10.2 install docs). Standard shape:
#   wget AMDGPU installer .deb, apt install, amdgpu-install --usecase=rocm
sudo apt update && sudo apt install -y wget gnupg2 python3-venv
# TODO: fill the exact amdgpu-install .deb URL for ROCm 10.2.0 here.
echo "TODO: amdgpu-install URL for ROCm 10.2.0 — fill from ROCm install docs"
# sudo amdgpu-install --usecase=rocm -y
# sudo usermod -aG render,video "$USER"   # re-login after this step
check "rocminfo" rocminfo
check "gfx1201-or-gfx1101" sh -c 'rocminfo | grep -Eq "gfx1201|gfx1101"'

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
