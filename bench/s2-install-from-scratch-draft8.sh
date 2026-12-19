#!/usr/bin/env bash
# S-2: install from scratch on clean Ubuntu 24.04 (draft 8)
# Plan §2.4 S-2. Acceptance: script in the project repo; from-scratch run
# documented (log). Verified by a run on a clean system, not "works for me".
# STATUS: DRAFT — NOT run on a clean system yet. Verification run pending
# (needs a clean VM/machine).
#
# Changes vs draft 7 (merge of Arkady draft 7 id295 + Vasily draft 7 id297):
#  (a) two typos fixed in Vasily's draft 7 header: "there is no
#      2.16.0+rocm10.2" -> "there is no 2.14.0+rocm10.2.0"; target stack
#      "(plan §0 still says 2.16.0+rocm10.2 — stale)" -> "(plan §0 still
#      says 2.14.0+rocm10.2.0 — stale)". Both were copy errors, the pin
#      itself (torch==2.16.0+rocm10.2) was correct in both draft 7s.
#  (b) PyPI wheel check added (Arkady, live): vllm 0.32.0 and 0.34.0 have
#      only ONE wheel each on PyPI (cp38-abi3 manylinux, CUDA build) + sdist
#      — NO ROCm wheel. So step 2 fails twice: resolver conflict (vllm pins
#      torch==2.13.0/2.14.0 vs constraint 2.16.0+rocm10.2) AND the wheel
#      itself is a CUDA build. --no-deps alone does not fix it; the pip
#      route likely needs build-from-source or the ROCm image (S-1 route).
#      Step 2 VERIFY extended with this; needs a decision + clean-machine
#      test. This is now the main open question of the pip route.
#  (c) torch pin stays torch==2.16.0+rocm10.2 (both draft 7s agreed).
# Draft 7 fixes already in: gpu_run helper, apt -y, step 1 URL, python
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
echo "== S-2 draft 8 — log: $LOG"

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
# VERIFY (draft 7, extended draft 8): PyPI vllm==0.32.0 requires
# torch==2.13.0 (0.34.0/0.35.0: torch==2.14.0) — conflicts with the
# torch==2.16.0+rocm10.2 constraint above; expect resolver failure.
# Worse (checked live, Arkady): PyPI has only ONE wheel per vllm version
# (cp38-abi3 manylinux, CUDA build) + sdist — NO ROCm wheel. So even
# --no-deps would install a CUDA wheel; the pip route likely needs
# build-from-source or the ROCm image (S-1 route). Needs a decision +
# clean-machine test — main open question of the pip route.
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
