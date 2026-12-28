#!/usr/bin/env bash
set -euo pipefail

# Setup pinned Python/vLLM/NVML environment on a Linux NVIDIA GPU host.
# Does NOT store or print credentials. Does NOT assume latest vLLM matches local CUDA/driver.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_FILE="${SCRIPT_DIR}/.env.gpu"

if [[ -f "${ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi

GPU_VENV_DIR="${GPU_VENV_DIR:-.venv-gpu}"
VENV_PATH="${REPO_ROOT}/${GPU_VENV_DIR}"
REQUIREMENTS_FILE="${SCRIPT_DIR}/requirements-gpu.txt"
ARTIFACT_DIR="${REPO_ROOT}/${ARTIFACT_DIR:-deployment/gpu/artifacts}"

echo "[1/6] Checking operating system..."
if [[ "$(uname -s)" != "Linux" ]]; then
  echo "ERROR: deployment/gpu/setup.sh must run on a Linux GPU host (detected: $(uname -s))." >&2
  exit 1
fi

echo "[2/6] Checking NVIDIA GPU and driver..."
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Confirm NVIDIA driver is installed and GPU is attached." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,compute_cap --format=csv

CUDA_VERSION_RAW="$(nvidia-smi | grep -oE 'CUDA Version:[[:space:]]*[0-9]+\.[0-9]+' | head -n 1 || true)"
echo "Detected driver CUDA support: ${CUDA_VERSION_RAW:-UNAVAILABLE}"
if [[ -z "${CUDA_VERSION_RAW}" ]]; then
  echo "WARNING: Could not parse driver CUDA version from nvidia-smi output." >&2
fi

echo "[3/6] Checking Python version..."
PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "ERROR: ${PYTHON_BIN} not found." >&2
  exit 1
fi
"${PYTHON_BIN}" -c '
import sys
if sys.version_info < (3, 11):
    raise SystemExit(f"ERROR: Python >= 3.11 required, found {sys.version.split()[0]}")
if sys.version_info >= (3, 13):
    print("WARNING: Python 3.13 may lack prebuilt wheels for pinned vLLM 0.7.3; prefer 3.11 or 3.12.")
print(f"Python version OK: {sys.version.split()[0]}")
'

echo "[4/6] Creating virtual environment at ${VENV_PATH}..."
"${PYTHON_BIN}" -m venv "${VENV_PATH}"
# shellcheck disable=SC1091
source "${VENV_PATH}/bin/activate"
python -m pip install --upgrade pip setuptools wheel

echo "[5/6] Installing pinned GPU dependencies from ${REQUIREMENTS_FILE}..."
python -m pip install -r "${REQUIREMENTS_FILE}"

echo "[6/6] Verifying NVML visibility and recording initial environment snapshot..."
python -c '
import pynvml
pynvml.nvmlInit()
try:
    count = pynvml.nvmlDeviceGetCount()
    if count < 1:
        raise SystemExit("ERROR: NVML reports zero GPUs.")
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    name = pynvml.nvmlDeviceGetName(h)
    uuid = pynvml.nvmlDeviceGetUUID(h)
    print(f"NVML OK: count={count}, gpu0={name}, uuid={uuid}")
finally:
    pynvml.nvmlShutdown()
'

mkdir -p "${ARTIFACT_DIR}"
python "${SCRIPT_DIR}/capture_env_snapshot.py" \
  --output "${ARTIFACT_DIR}/env_snapshot_setup.json" \
  --provider "${CLOUD_PROVIDER:-}" \
  --gpu-instance-type "${GPU_INSTANCE_TYPE:-}" \
  ${HOURLY_PRICE_USD:+--hourly-price-usd "${HOURLY_PRICE_USD}"}

echo "Setup complete. Next: run deployment/gpu/verify_environment.sh"
