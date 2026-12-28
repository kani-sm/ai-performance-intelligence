#!/usr/bin/env bash
set -euo pipefail

# Verify Linux GPU host readiness, capture snapshot JSON, and run model-fit preflight check.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_FILE="${SCRIPT_DIR}/.env.gpu"

if [[ -f "${ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi

GPU_VENV_DIR="${GPU_VENV_DIR:-.venv-gpu}"
VENV_PATH="${REPO_ROOT}/${GPU_VENV_DIR}"
ARTIFACT_DIR="${REPO_ROOT}/${ARTIFACT_DIR:-deployment/gpu/artifacts}"
mkdir -p "${ARTIFACT_DIR}"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "ERROR: verify_environment.sh expects a Linux GPU host (detected: $(uname -s))." >&2
  exit 1
fi

if [[ -f "${VENV_PATH}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${VENV_PATH}/bin/activate"
fi

echo "[1/4] Capturing portable environment snapshot..."
SNAPSHOT_PATH="${ARTIFACT_DIR}/env_snapshot_verified.json"
python3 "${SCRIPT_DIR}/capture_env_snapshot.py" \
  --output "${SNAPSHOT_PATH}" \
  --provider "${CLOUD_PROVIDER:-}" \
  --gpu-instance-type "${GPU_INSTANCE_TYPE:-}" \
  ${HOURLY_PRICE_USD:+--hourly-price-usd "${HOURLY_PRICE_USD}"}

echo "[2/4] Verifying PyTorch CUDA, vLLM, and NVML imports..."
python3 -c '
import json
import pynvml
import torch
import vllm

pynvml.nvmlInit()
try:
    count = pynvml.nvmlDeviceGetCount()
    if count < 1:
        raise SystemExit("ERROR: NVML reports 0 GPUs.")
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    mem = pynvml.nvmlDeviceGetMemoryInfo(h)
    info = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "vllm": vllm.__version__,
        "gpu_count": count,
        "gpu0_vram_gb": round(mem.total / (1024**3), 3),
    }
    print(json.dumps(info, indent=2))
    if not torch.cuda.is_available():
        raise SystemExit("ERROR: torch.cuda.is_available() is False.")
finally:
    pynvml.nvmlShutdown()
'

echo "[3/4] Running model VRAM/KV-cache/license preflight check..."
VRAM_TOTAL_GB="$(python3 -c '
import json
from pathlib import Path
snap = json.loads(Path("'"${SNAPSHOT_PATH}"'").read_text(encoding="utf-8"))
devs = snap.get("gpu_nvml", {}).get("devices", [])
if not devs:
    raise SystemExit("ERROR: No NVML GPU devices in snapshot.")
print(devs[0]["vram_total_gb"])
')"

python3 "${SCRIPT_DIR}/check_model_fit.py" \
  --model-name "${MODEL_NAME:-Qwen/Qwen2.5-7B-Instruct}" \
  --vram-total-gb "${VRAM_TOTAL_GB}" \
  --params-b "${MODEL_PARAMS_B:-7.61}" \
  --weight-dtype "${WEIGHT_DTYPE:-bfloat16}" \
  --kv-cache-dtype "${KV_CACHE_DTYPE:-auto}" \
  --num-layers "${MODEL_NUM_LAYERS:-28}" \
  --num-kv-heads "${MODEL_NUM_KV_HEADS:-4}" \
  --head-dim "${MODEL_HEAD_DIM:-128}" \
  --max-model-len "${MAX_MODEL_LEN:-4096}" \
  --max-num-seqs "${MAX_NUM_SEQS:-16}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-1}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.88}" \
  --profiling-overhead-gb "${PROFILING_OVERHEAD_GB:-2.5}" \
  --runtime-overhead-ratio "${RUNTIME_OVERHEAD_RATIO:-0.15}" \
  --vllm-supported "${MODEL_VLLM_SUPPORTED:-true}" \
  --model-license "${MODEL_LICENSE:-Apache-2.0}" \
  --output "${ARTIFACT_DIR}/model_fit_check.json"

echo "[4/4] Environment verification complete. Artifacts written to ${ARTIFACT_DIR}"
