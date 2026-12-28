#!/usr/bin/env python3
"""Capture a portable, secret-free JSON environment snapshot on a GPU or CPU host."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _run_safe(cmd: list[str], timeout_s: float = 10.0) -> str | None:
    """Execute a fixed argument-list command safely (shell=False)."""
    if shutil.which(cmd[0]) is None:
        return None
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            shell=False,
        )
        if proc.returncode != 0:
            return None
        output = proc.stdout.strip()
        return output or None
    except (OSError, subprocess.SubprocessError):
        return None


def _get_module_version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", None)
        return str(ver) if ver is not None else "installed"
    except ImportError:
        return None


def _collect_gpu_via_nvml() -> dict[str, Any]:
    try:
        pynvml = importlib.import_module("pynvml")
    except ImportError:
        return {"available": False, "provenance": "UNAVAILABLE", "reason": "pynvml_not_installed"}

    try:
        pynvml.nvmlInit()
        count = int(pynvml.nvmlDeviceGetCount())
        devices: list[dict[str, Any]] = []
        for idx in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            raw_name = pynvml.nvmlDeviceGetName(handle)
            name = (
                raw_name.decode("utf-8", errors="replace")
                if isinstance(raw_name, bytes)
                else str(raw_name)
            )
            raw_uuid = pynvml.nvmlDeviceGetUUID(handle)
            uuid = (
                raw_uuid.decode("utf-8", errors="replace")
                if isinstance(raw_uuid, bytes)
                else str(raw_uuid)
            )
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            cc = None
            cc_fn = getattr(pynvml, "nvmlDeviceGetCudaComputeCapability", None)
            if cc_fn:
                try:
                    maj, minor = cc_fn(handle)
                    cc = f"{maj}.{minor}"
                except Exception:
                    cc = None
            devices.append(
                {
                    "index": idx,
                    "gpu_model": name,
                    "gpu_uuid": uuid,
                    "compute_capability": cc,
                    "vram_total_bytes": int(mem.total),
                    "vram_total_gb": round(int(mem.total) / (1024**3), 3),
                    "vram_used_bytes": int(mem.used),
                }
            )
        driver_raw = pynvml.nvmlSystemGetDriverVersion()
        driver_ver = (
            driver_raw.decode("utf-8", errors="replace")
            if isinstance(driver_raw, bytes)
            else str(driver_raw)
        )
        return {
            "available": True,
            "provenance": "MEASURED",
            "driver_version": driver_ver,
            "device_count": count,
            "devices": devices,
        }
    except Exception as exc:
        return {"available": False, "provenance": "UNAVAILABLE", "reason": type(exc).__name__}
    finally:
        with contextlib.suppress(Exception):
            pynvml.nvmlShutdown()


def _collect_ram() -> dict[str, Any]:
    try:
        psutil = importlib.import_module("psutil")
        vm = psutil.virtual_memory()
        return {
            "total_bytes": int(vm.total),
            "total_gb": round(int(vm.total) / (1024**3), 3),
            "available_bytes": int(vm.available),
            "provenance": "MEASURED",
        }
    except ImportError:
        return {
            "total_bytes": None,
            "total_gb": None,
            "available_bytes": None,
            "provenance": "UNAVAILABLE",
        }


def _collect_storage(path: Path) -> dict[str, Any]:
    try:
        usage = shutil.disk_usage(path)
        return {
            "path": str(path.resolve()),
            "total_gb": round(usage.total / (1024**3), 3),
            "free_gb": round(usage.free / (1024**3), 3),
            "provenance": "MEASURED",
        }
    except OSError:
        return {"path": str(path), "total_gb": None, "free_gb": None, "provenance": "UNAVAILABLE"}


def _collect_cuda_info() -> dict[str, Any]:
    torch_cuda = None
    try:
        torch = importlib.import_module("torch")
        torch_cuda = getattr(torch.version, "cuda", None)
    except ImportError:
        torch_cuda = None

    nvcc_out = _run_safe(["nvcc", "--version"])
    nvidia_smi_header = _run_safe(
        ["nvidia-smi", "--query-gpu=driver_version,name,uuid,memory.total", "--format=csv,noheader"]
    )
    return {
        "torch_cuda_version": torch_cuda,
        "nvcc_available": nvcc_out is not None,
        "nvcc_version": nvcc_out,
        "nvidia_smi_available": nvidia_smi_header is not None,
        "nvidia_smi_summary": nvidia_smi_header,
        "provenance": "MEASURED"
        if (torch_cuda or nvcc_out or nvidia_smi_header)
        else "UNAVAILABLE",
    }


def _collect_profiler_availability() -> dict[str, Any]:
    dcgmi = _run_safe(["dcgmi", "--version"])
    nsys = _run_safe(["nsys", "--version"])
    ncu = _run_safe(["ncu", "--version"])
    return {
        "dcgm_available": dcgmi is not None,
        "dcgm_version": dcgmi,
        "nsight_systems_available": nsys is not None,
        "nsight_systems_version": nsys,
        "nsight_compute_available": ncu is not None,
        "nsight_compute_version": ncu,
    }


def build_snapshot(
    *,
    storage_path: Path | None = None,
    provider: str | None = None,
    gpu_instance_type: str | None = None,
    hourly_price_usd: float | None = None,
) -> dict[str, Any]:
    """Assemble portable secret-free JSON snapshot for a host."""
    target_path = storage_path or Path(".")
    return {
        "captured_at": datetime.now(UTC).isoformat(),
        "host": {
            "hostname": socket.gethostname(),
            "os": platform.system(),
            "os_release": platform.release(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_model": platform.processor() or platform.machine() or None,
            "cpu_count_logical": os.cpu_count(),
        },
        "software": {
            "python_version": sys.version.split()[0],
            "pytorch_version": _get_module_version("torch"),
            "vllm_version": _get_module_version("vllm"),
            "pynvml_version": _get_module_version("pynvml"),
            "psutil_version": _get_module_version("psutil"),
        },
        "gpu_nvml": _collect_gpu_via_nvml(),
        "cuda": _collect_cuda_info(),
        "profilers": _collect_profiler_availability(),
        "memory_ram": _collect_ram(),
        "storage": _collect_storage(target_path),
        "cost_context": {
            "provider": provider or None,
            "gpu_instance_type": gpu_instance_type or None,
            "hourly_price_usd": hourly_price_usd,
            "provenance": "MEASURED" if hourly_price_usd is not None else "UNAVAILABLE",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture portable GPU environment snapshot JSON.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--storage-path", type=Path, default=Path("."))
    parser.add_argument("--provider", default="")
    parser.add_argument("--gpu-instance-type", default="")
    parser.add_argument("--hourly-price-usd", type=float, default=None)
    args = parser.parse_args(argv)

    snapshot = build_snapshot(
        storage_path=args.storage_path,
        provider=args.provider.strip() or None,
        gpu_instance_type=args.gpu_instance_type.strip() or None,
        hourly_price_usd=args.hourly_price_usd,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote environment snapshot to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
