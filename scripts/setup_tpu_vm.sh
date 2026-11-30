#!/usr/bin/env bash
# Bootstrap a Google Cloud TPU VM (v6e-1 / v6e-4, Ubuntu 24.04) for GeoRL-TPU.
# Installs:
#   1. Python 3.12 virtualenv (.venv)
#   2. PyTorch TPU backend (torch_tpu) + vLLM-TorchTPU (vllm-torchtpu) using CPU/TPU wheel index
#   3. TorchTitan + VeRL (cloned into ../deps/ by default)
#   4. Geospatial reward/sandbox dependencies (geopandas, shapely, rasterio, pyproj, pytest)
#   5. Verification checks (TPU device smoke test + tests/test_reward.py)
#
# Usage (on the TPU VM, from repo root):
#   chmod +x scripts/setup_tpu_vm.sh
#   ./scripts/setup_tpu_vm.sh
#
# Optional overrides:
#   VENV_DIR=.venv DEPS_DIR=$HOME/georl-deps SKIP_VERL_CLONE=0 ./scripts/setup_tpu_vm.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"
DEPS_DIR="${DEPS_DIR:-${HOME}/georl-deps}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTORCH_CPU_INDEX="https://download.pytorch.org/whl/cpu"

echo "============================================================"
echo " GeoRL-TPU: Cloud TPU VM Bootstrap"
echo "   Repo root : ${REPO_ROOT}"
echo "   Venv dir  : ${VENV_DIR}"
echo "   Deps dir  : ${DEPS_DIR}"
echo "============================================================"

# 1. System prerequisites
echo "[1/6] Checking system packages..."
if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq git curl build-essential python3-venv python3-dev tmux
fi

# 2. Create Python virtualenv
echo "[2/6] Setting up Python virtualenv at ${VENV_DIR}..."
if [[ ! -d "${VENV_DIR}" ]]; then
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python --version
pip install --upgrade pip wheel setuptools

# 3. Install PyTorch TPU + vLLM-TorchTPU (avoid CUDA wheels)
echo "[3/6] Installing torch_tpu and vllm-torchtpu..."
pip install --extra-index-url "${PYTORCH_CPU_INDEX}" torch_tpu vllm-torchtpu

# 4. Clone and install VeRL (with TorchTitan extra)
echo "[4/6] Installing VeRL with TorchTitan support..."
mkdir -p "${DEPS_DIR}"

if [[ ! -d "${DEPS_DIR}/verl" ]]; then
    git clone --depth 1 https://github.com/verl-project/verl.git "${DEPS_DIR}/verl"
fi
pip install --no-build-isolation --extra-index-url "${PYTORCH_CPU_INDEX}" -e "${DEPS_DIR}/verl[torchtitan]"

if [[ ! -d "${DEPS_DIR}/verl-hardware-plugin" ]]; then
    git clone --depth 1 https://github.com/verl-project/verl-hardware-plugin.git "${DEPS_DIR}/verl-hardware-plugin"
fi
pip install --no-build-isolation --extra-index-url "${PYTORCH_CPU_INDEX}" -e "${DEPS_DIR}/verl-hardware-plugin"

# Compatibility fix: torchtitan==0.3.0 removed the `seq_len` kwarg from model_registry()
sed -i '/seq_len=self.engine_config.max_seq_len,/d' \
    "${DEPS_DIR}/verl-hardware-plugin/verl_hardware_plugin/accelerators/tpu/engines/torchtitan_tpu.py"

# 5. Install geospatial reward & eval packages (unpinned so we don't clobber torch/numpy ABI)
echo "[5/6] Installing geospatial sandbox & test dependencies..."
pip install \
    geopandas \
    shapely \
    rasterio \
    pyproj \
    pyogrio \
    pyarrow \
    pandas \
    PyYAML \
    pytest \
    wandb \
    TransferQueue

# 6. Verification checks
echo "[6/6] Running TPU & GeoRL-TPU verification checks..."

echo "  -> Checking TPU device in PyTorch..."
python - <<'PY'
import torch
print("PyTorch version:", torch.__version__)
try:
    dev = torch.device("tpu")
    x = torch.randn((4, 4), device=dev)
    print("TPU tensor test OK:", x.device, x.shape)
except Exception as e:
    print("WARNING: torch.device('tpu') check raised:", repr(e))
    print("Check libtpu / TPU runtime environment if this is a TPU VM.")
PY

echo "  -> Checking VeRL, TPU platform, and TorchTitan Qwen3 registry..."
VERL_PLATFORM=tpu PJRT_DEVICE=TPU python - <<'PY'
import inspect
import verl
from verl.plugin.platform.platform_manager import get_platform
from torchtitan.models.qwen3 import model_registry

p = get_platform()
print("VeRL imported from:", verl.__file__)
print("Platform:", p.device_name, p.vendor_name, p.communication_backend_name(), "colocate:", p.supports_colocated_worker_groups())
print("qwen3.model_registry signature:", inspect.signature(model_registry))
PY
if [[ -d "${DEPS_DIR}/verl/examples/tpu" ]]; then
    echo "  -> Found VeRL TPU examples at: ${DEPS_DIR}/verl/examples/tpu"
    ls -la "${DEPS_DIR}/verl/examples/tpu"
fi

echo "  -> Running GeoRL-TPU reward & sandbox unit tests..."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PROJ_NETWORK=OFF
cd "${REPO_ROOT}"
pytest -v tests/test_reward.py

echo "============================================================"
echo " Bootstrap complete!"
echo " Next steps:"
echo "   source ${VENV_DIR}/bin/activate"
echo "   export HF_TOKEN=<your_hf_token>        # if needed"
echo "   export WANDB_API_KEY=<your_wandb_key>  # or pass trainer.logger=[console]"
echo "   MODEL_PATH=Qwen/Qwen2.5-Coder-1.5B-Instruct TPU_CHIPS=1 GROUP_SIZE=4 MICRO_BATCH_SIZE=2 SAVE_FREQ=2 ./scripts/run_grpo_tpu.sh"
echo "============================================================"
