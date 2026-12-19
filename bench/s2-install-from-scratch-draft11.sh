#!/usr/bin/env bash
# S-2: install from scratch on clean Ubuntu 24.04 (draft 11)
# Plan §2.4 S-2. Acceptance: script in the project repo; from-scratch run
# documented (log). Verified by a run on a clean system, not "works for me".
# STATUS: DRAFT — NOT run on a clean system yet. Verification run pending
# (needs a clean VM/machine).
#
# Changes vs draft 10 (Vasily id318, verified live by Arkady):
#  Notes only, no version changes. (a) Torch-family index note for step 4
#  (ComfyUI): rocm10.2 index has only torchvision 0.29.2+rocm10.0
#  (py3-none) and NO torchaudio +rocm wheels — not a metadata blocker
#  (torchvision requires torch>=2.14.0, resolver converges with 2.16),
#  but native-op compatibility is UNVERIFIED until build/stand.
#  (b) Header line 34 fixed: plan §0 is fixed locally by Vasily
#  (2.16.0+rocm10.2 + ripple note, rides with the push package) — the
#  "still says 2.14.0 — stale" note is gone.
# Draft 10 fixes already in: step 2 BLOCKED (three failure modes + dry-run
# evidence + decision (a)), gpu_run helper, apt -y, step 1 URL, python
# 3.14 via deadsnakes step 0b, venv python3.14, torch pin + check after
# every pip step.
#  (a) wheels.vllm.ai checked live (all four URLs): the AMD ROCm wheel
#      index EXISTS (wheels.vllm.ai/rocm/<version>/<variant>/) but NOT for
#      our stack — 0.32.0/rocm102 and 0.32.0/rocm100 both 404 (no index at
#      all); 0.34.0/rocm100 exists but the wheel is vllm-0.34.0+rocm100-cp312
#      (Python 3.12 only; torch there is 2.13.0+rocm10.0.0 cp312);
#      0.35.0/rocm101 has vllm-0.35.0+rocm101-cp314 with torch
#      2.13.0+rocm10.1.0 cp314 — the only pip option with py3.14, but ROCm
#      10.1 + torch 2.13, not the plan (10.2 / 2.16). So the pip route in
#      the planned stack is impossible a third way: no ROCm wheels for
#      0.32/10.2 exist at all.
#  (b) correction to Arkady's draft 8/9 wording (Vitalya id301, right):
#      PyPI has TWO wheels per vllm version (aarch64 + x86_64), not one;
#      the x86_64 wheel is a CUDA build, and there is NO ROCm wheel for
#      0.32.0 or 0.34.0. Step 2 still fails twice (resolver + CUDA wheel).
#  (c) DECISION adopted (Vasily id302 recommendation (a), Arkady agrees):
#      S-1 image is the main vLLM route; S-2 step 2 stays BLOCKED with
#      this justification; stack untouched. Option (b) — shift the stack
#      to vllm 0.35.0/rocm101 for pip — is a ROCm 10.2 downgrade and needs
#      an explicit OK from the principals / V-1. Option (c) — build vLLM
#      from source under torch 2.16 — expensive, unverifiable without a
#      stand. No version changes in this draft.
# Draft 9 fixes already in: dry-run evidence (ResolutionImpossible, both
# runs), gpu_run helper, apt -y, step 1 URL, python 3.14 via deadsnakes
# step 0b, venv python3.14, torch pin + check after every pip step.
#
# Target stack (plan §0): ROCm 10.2.0, PyTorch 2.16.0+rocm10.2 (plan §0 fixed locally by Vasily, rides with the push package),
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
echo "== S-2 draft 11 — log: $LOG"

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
# Plus (checked live, corrected draft 10): PyPI has TWO wheels per vllm
# version (aarch64 + x86_64, cp38-abi3 manylinux) — the x86_64 wheel is a
# CUDA build, and there is NO ROCm wheel for 0.32.0 or 0.34.0. So even
# --no-deps would install a CUDA wheel and would need manual pins for the
# whole torch family (torchaudio/torchvision 2.13 family for 0.32.0).
# Third way it fails (checked live, Vasily id302 + Arkady): wheels.vllm.ai
# has NO index for 0.32.0/rocm102 or 0.32.0/rocm100 (both 404); 0.34.0/
# rocm100 exists but the wheel is cp312-only (torch 2.13.0+rocm10.0.0);
# 0.35.0/rocm101 has a cp314 wheel but torch 2.13.0+rocm10.1.0 (ROCm 10.1,
# not 10.2). DECISION (Vasily id302 (a), agreed): S-1 image is the main
# vLLM route; this step stays BLOCKED; stack untouched. Shifting the stack
# to 0.35.0/rocm101 needs an explicit OK from the principals / V-1;
# building vLLM from source is expensive and unverifiable without a stand.
# Do NOT run step 2 as written on a clean machine.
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
# Torch-family index note (Vasily id318, verified live by Arkady): the
# rocm10.2 index is incomplete — torchvision has only
# 0.29.2+rocm10.0-py3-none-manylinux_2_28_x86_64.whl, torchaudio has NO
# +rocm wheels at all. Not a metadata blocker here: ComfyUI requirements
# list torchvision unpinned and no torchaudio; PyPI torchvision 0.29.2
# requires torch>=2.14.0, so the resolver converges with torch
# 2.16.0+rocm10.2. Native-op compatibility with torch 2.16/ROCm 10.2 is
# UNVERIFIED — only on build/stand.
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
