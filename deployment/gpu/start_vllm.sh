#!/usr/bin/env bash
set -euo pipefail

# Start a dedicated vLLM OpenAI-compatible server with preflight fit checks.
# Never silently restarts an existing server. Never writes secrets to command logs.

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
PID_FILE="${SCRIPT_DIR}/.vllm.pid"
LOG_FILE="${ARTIFACT_DIR}/vllm_server.log"
CMD_FILE="${ARTIFACT_DIR}/last_vllm_launch_command.txt"

mkdir -p "${ARTIFACT_DIR}"

if [[ -f "${PID_FILE}" ]]; then
  EXISTING_PID="$(cat "${PID_FILE}")"
  if [[ -n "${EXISTING_PID}" ]] && kill -0 "${EXISTING_PID}" 2>/dev/null; then
    echo "ERROR: vLLM appears to be already running (PID ${EXISTING_PID}). Run stop_vllm.sh first." >&2
    exit 1
  fi
fi

if [[ -f "${VENV_PATH}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${VENV_PATH}/bin/activate"
fi

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-7B-Instruct}"
WEIGHT_DTYPE="${WEIGHT_DTYPE:-bfloat16}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.88}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8000}"

# Preflight VRAM check before launch.
VRAM_TOTAL_GB="$(python3 -c '
import pynvml
pynvml.nvmlInit()
try:
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    print(round(pynvml.nvmlDeviceGetMemoryInfo(h).total / (1024**3), 3))
finally:
    pynvml.nvmlShutdown()
')"

python3 "${SCRIPT_DIR}/check_model_fit.py" \
  --model-name "${MODEL_NAME}" \
  --vram-total-gb "${VRAM_TOTAL_GB}" \
  --params-b "${MODEL_PARAMS_B:-7.61}" \
  --weight-dtype "${WEIGHT_DTYPE}" \
  --kv-cache-dtype "${KV_CACHE_DTYPE}" \
  --num-layers "${MODEL_NUM_LAYERS:-28}" \
  --num-kv-heads "${MODEL_NUM_KV_HEADS:-4}" \
  --head-dim "${MODEL_HEAD_DIM:-128}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --profiling-overhead-gb "${PROFILING_OVERHEAD_GB:-2.5}" \
  --runtime-overhead-ratio "${RUNTIME_OVERHEAD_RATIO:-0.15}" \
  --vllm-supported "${MODEL_VLLM_SUPPORTED:-true}" \
  --model-license "${MODEL_LICENSE:-Apache-2.0}" \
  --output "${ARTIFACT_DIR}/model_fit_preflight.json"

# Build safe argument array (no string eval, no secrets stored).
CMD=(
  python3 -m vllm.entrypoints.openai.api_server
  --model "${MODEL_NAME}"
  --host "${VLLM_HOST}"
  --port "${VLLM_PORT}"
  --dtype "${WEIGHT_DTYPE}"
  --kv-cache-dtype "${KV_CACHE_DTYPE}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
)

printf '%q ' "${CMD[@]}" > "${CMD_FILE}"
printf '\n' >> "${CMD_FILE}"
echo "Launch command (secret-free) recorded to ${CMD_FILE}"

# Record session start timestamp for cost tracking.
date -u +"%Y-%m-%dT%H:%M:%SZ" > "${ARTIFACT_DIR}/vllm_start_time.txt"

nohup "${CMD[@]}" > "${LOG_FILE}" 2>&1 &
VLLM_PID=$!
echo "${VLLM_PID}" > "${PID_FILE}"
echo "Started vLLM PID=${VLLM_PID} (logs: ${LOG_FILE}). Waiting for readiness..."

BASE_URL="http://${VLLM_HOST}:${VLLM_PORT}"
READY=0
for _ in $(seq 1 120); do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM exited prematurely. Tail of ${LOG_FILE}:" >&2
    tail -n 40 "${LOG_FILE}" >&2 || true
    rm -f "${PID_FILE}"
    exit 1
  fi
  if curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 2
done

if [[ "${READY}" -ne 1 ]]; then
  echo "ERROR: Timed out waiting for ${BASE_URL}/health." >&2
  exit 1
fi

echo "vLLM is healthy at ${BASE_URL}. Running verification checks..."
python3 "${SCRIPT_DIR}/verify_vllm_server.py" \
  --base-url "${BASE_URL}" \
  --model-name "${MODEL_NAME}" \
  --output "${ARTIFACT_DIR}/vllm_verification.json"
