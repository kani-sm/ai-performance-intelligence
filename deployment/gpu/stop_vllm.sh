#!/usr/bin/env bash
set -euo pipefail

# Gracefully stop the vLLM server tracked by deployment/gpu/.vllm.pid only.
# Never terminates unrelated inference processes.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_FILE="${SCRIPT_DIR}/.env.gpu"

if [[ -f "${ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi

PID_FILE="${SCRIPT_DIR}/.vllm.pid"
ARTIFACT_DIR="${REPO_ROOT}/${ARTIFACT_DIR:-deployment/gpu/artifacts}"
mkdir -p "${ARTIFACT_DIR}"

if [[ ! -f "${PID_FILE}" ]]; then
  echo "No PID file found at ${PID_FILE}; nothing to stop."
  exit 0
fi

VLLM_PID="$(cat "${PID_FILE}")"
if [[ -z "${VLLM_PID}" ]] || ! kill -0 "${VLLM_PID}" 2>/dev/null; then
  echo "Process ${VLLM_PID:-<empty>} is not running; removing stale PID file."
  rm -f "${PID_FILE}"
  exit 0
fi

echo "Sending SIGTERM to vLLM PID=${VLLM_PID}..."
kill -TERM "${VLLM_PID}"

for _ in $(seq 1 30); do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "vLLM PID=${VLLM_PID} stopped gracefully."
    rm -f "${PID_FILE}"
    END_TIME="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    echo "${END_TIME}" > "${ARTIFACT_DIR}/vllm_end_time.txt"
    if [[ -f "${ARTIFACT_DIR}/vllm_start_time.txt" ]] && [[ -n "${CLOUD_PROVIDER:-}" ]]; then
      START_TIME="$(cat "${ARTIFACT_DIR}/vllm_start_time.txt")"
      python3 "${SCRIPT_DIR}/cost_tracker.py" \
        --provider "${CLOUD_PROVIDER}" \
        --gpu-instance-type "${GPU_INSTANCE_TYPE:-unknown}" \
        ${HOURLY_PRICE_USD:+--hourly-price-usd "${HOURLY_PRICE_USD}"} \
        --start-time "${START_TIME}" \
        --end-time "${END_TIME}" \
        --output "${ARTIFACT_DIR}/session_cost_estimate.json"
    fi
    exit 0
  fi
  sleep 1
done

echo "WARNING: vLLM PID=${VLLM_PID} did not stop within 30s; sending SIGKILL." >&2
kill -KILL "${VLLM_PID}" || true
rm -f "${PID_FILE}"
date -u +"%Y-%m-%dT%H:%M:%SZ" > "${ARTIFACT_DIR}/vllm_end_time.txt"
