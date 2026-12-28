# Real NVIDIA GPU Execution Environment

This directory prepares a **Linux NVIDIA GPU** host (rented cloud GPU or dedicated lab box) for real hardware validation with **vLLM**, **NVML**, and optional **DCGM / Nsight** tooling.

> [!IMPORTANT]
> These scripts are prepared for Linux GPU hosts and have **not yet been validated on physical NVIDIA GPU hardware** in this workspace. Do not claim real-GPU validation passed until executed end-to-end on actual CUDA hardware and the saved artifacts are inspected.

## Pinned Compatibility Matrix

Defined in [requirements-gpu.txt](./requirements-gpu.txt):
- **OS:** Linux x86_64 (Ubuntu 22.04+ / 24.04+)
- **NVIDIA Driver:** `>= 550.54.14` (CUDA 12.4 compatible)
- **Python:** `3.11` or `3.12` (preferred for prebuilt wheels)
- **vLLM:** `0.7.3` (pinned; do **not** assume latest vLLM matches every PyTorch/CUDA image)
- **Telemetry:** `nvidia-ml-py==12.560.30`, `psutil==6.1.1`

## Quick Start (On the Rented Linux GPU Host)

```bash
cp deployment/gpu/env.example deployment/gpu/.env.gpu
# Edit deployment/gpu/.env.gpu with model, precision, context length, and actual hourly price.
# Export HF_TOKEN only in your interactive shell if pulling gated models (never write it to files).

chmod +x deployment/gpu/*.sh
./deployment/gpu/setup.sh
./deployment/gpu/verify_environment.sh
./deployment/gpu/start_vllm.sh
```

Stop cleanly when done:

```bash
./deployment/gpu/stop_vllm.sh
```

## Model Selection & Memory Preflight

`check_model_fit.py` runs automatically in `verify_environment.sh` and `start_vllm.sh`. It refuses to launch when:
- `MODEL_VLLM_SUPPORTED` is not `true`
- `MODEL_LICENSE` is blank
- Weight memory alone exceeds usable VRAM (`vram_total_gb * gpu_memory_utilization`)
- Estimated total memory (`weights + worst-case KV cache + runtime/activation overhead + profiling headroom`) exceeds usable VRAM

All preflight memory figures are tagged `ESTIMATED` (not measured GPU memory usage).

### Suggested Starting Configurations (Verify License & Current Model Card)

| GPU VRAM | Example Open-Weight Model | Weight Dtype | `MAX_MODEL_LEN` | `MAX_NUM_SEQS` | License Note |
| --- | --- | --- | --- | --- | --- |
| 16–24 GB (e.g., L4 / A10G / RTX 4090) | `Qwen/Qwen2.5-7B-Instruct` | `bfloat16` | `4096` | `16` | Apache-2.0 (verify repo card) |
| 40–80 GB (e.g., A100 / H100) | `Qwen/Qwen2.5-14B-Instruct` or `7B` | `bfloat16` | `8192` | `32` | Apache-2.0 (verify repo card) |

## Artifacts Generated (`deployment/gpu/artifacts/`)

- `env_snapshot_setup.json` & `env_snapshot_verified.json` — GPU model/UUID, compute capability, VRAM, driver, CUDA, Python, PyTorch, vLLM, NVML, DCGM, Nsight (`nsys`/`ncu`), CPU, RAM, storage, and cost metadata.
- `model_fit_check.json` / `model_fit_preflight.json` — `ESTIMATED` VRAM breakdown and blocking reasons.
- `last_vllm_launch_command.txt` — exact launch command without secrets.
- `vllm_verification.json` — `/health`, `/version`, `/metrics`, `/v1/models`, non-streaming completion + usage, and streaming SSE + TTFT + usage verification.
- `vllm_start_time.txt`, `vllm_end_time.txt`, `session_cost_estimate.json` — rental duration and estimated cost (`UNAVAILABLE` if hourly price was omitted).

## Cost Tracking Log Template

Never fabricate hourly prices. Fill in actual values from your cloud provider receipt:

| Field | Value |
| --- | --- |
| Provider | *(e.g., RunPod / Lambda / Vast / AWS — fill in)* |
| GPU Instance Type | *(e.g., 1x A100 80GB SXM — fill in)* |
| Hourly Price (USD) | *(leave blank / `UNAVAILABLE` until known)* |
| Start Time (UTC) | *(recorded in `vllm_start_time.txt` or VM boot log)* |
| End Time (UTC) | *(recorded in `vllm_end_time.txt` or VM termination log)* |
| Estimated Cost (USD) | *(computed via `cost_tracker.py` from actual hourly price)* |

## Safe Shutdown Checklist

1. Stop the vLLM process: `./deployment/gpu/stop_vllm.sh`
2. Confirm no lingering GPU processes remain: `nvidia-smi`
3. Copy `deployment/gpu/artifacts/` and any SQLite DB / benchmark outputs off the instance to local storage.
4. Record the final `session_cost_estimate.json` (actual provider hourly rate + actual end time).
5. Remove any temporary shell tokens (`unset HF_TOKEN VLLM_API_KEY`).
6. **Terminate / destroy** (not merely stop, if disk/GPU billing continues) the rented instance in your provider console and confirm zero active billing.

## Security Notes

- Never commit `.env.gpu`, API keys, `HF_TOKEN`, or `deployment/gpu/artifacts/`.
- Keep `VLLM_HOST="127.0.0.1"` and use an SSH tunnel when inspecting from a workstation. Remember: a `localhost` tunnel URL does **not** verify co-location — run the NVML telemetry collector on the **same Linux GPU host** as vLLM.
