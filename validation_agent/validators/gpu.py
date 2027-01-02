"""GPU Validator: hardware detection, NVML telemetry, PyTorch CUDA, and profiler readiness.

Follows AGENTS.md Sections 4, 5, 6, and 7:
- Reuses ``deployment/gpu/capture_env_snapshot.py`` and ``deployment/gpu/check_model_fit.py``
  through ``SafeSubprocessRunner`` without modifying any target project files.
- Distinguishes hardware detection from NVML telemetry availability, and distinguishes
  PyTorch package installation from functional CUDA access.
- Never fabricates or estimates physical measurements; preserves AIPI provenance tags.
- Reports missing GPU hardware cleanly as ``SKIPPED_NO_GPU`` (CPU profile) or ``BLOCKED``
  (GPU-required profile) with ``UNAVAILABLE`` provenance.
"""

from __future__ import annotations

import importlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from validation_agent.orchestrator.contracts import (
    EvidenceKind,
    ProvenanceTag,
    StageResult,
    ValidationStageId,
    ValidationStatus,
)
from validation_agent.validators.base import ValidatorContext

_SM_TO_ARCHITECTURE: dict[tuple[int, int], str] = {
    (7, 0): "Volta",
    (7, 5): "Turing",
    (8, 0): "Ampere",
    (8, 6): "Ampere",
    (8, 9): "Ada Lovelace",
    (9, 0): "Hopper",
    (10, 0): "Blackwell",
}


@dataclass(slots=True)
class ModelFitRequest:
    """Optional parameters for reusing AIPI's analytical model-fit preflight script."""

    model_name: str
    params_b: float
    weight_dtype: str = "bfloat16"
    kv_cache_dtype: str = "auto"
    num_layers: int = 28
    num_kv_heads: int = 2
    head_dim: int = 128
    max_model_len: int = 2048
    max_num_seqs: int = 64
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.85
    model_license: str = "Apache-2.0"


def _parse_optional_float(raw: str) -> float | None:
    clean = raw.strip()
    if not clean or clean.upper() in {"[N/A]", "N/A", "NONE", "[NOT SUPPORTED]"}:
        return None
    try:
        return float(clean)
    except ValueError:
        return None


def _parse_compute_capability(cc_str: str | None) -> tuple[int, int] | None:
    if not cc_str:
        return None
    clean = cc_str.strip()
    if clean.upper() in {"[N/A]", "N/A", "NONE"}:
        return None
    parts = clean.split(".")
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def parse_nvidia_smi_gpu_csv(stdout: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse ``nvidia-smi`` GPU CSV output without fabricating missing fields.

    Expected columns (9):
    ``index, name, uuid, driver_version, memory.total, memory.used,
      utilization.gpu, utilization.memory, compute_cap``
    Also accepts the 6-column subset
    ``index, name, uuid, driver_version, memory.total, compute_cap``.
    """
    devices: list[dict[str, Any]] = []
    parse_warnings: list[str] = []

    for line_no, raw_line in enumerate(stdout.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) not in {6, 9}:
            parse_warnings.append(
                f"Malformed nvidia-smi GPU CSV line {line_no} (expected 6 or 9 columns, "
                f"got {len(parts)})."
            )
            continue
        try:
            index = int(parts[0])
        except ValueError:
            parse_warnings.append(f"Invalid GPU index on line {line_no}: {parts[0]!r}.")
            continue

        gpu_model = parts[1] if parts[1] and parts[1].upper() != "[N/A]" else None
        gpu_uuid = parts[2] if parts[2] and parts[2].upper() != "[N/A]" else None
        driver_ver = parts[3] if parts[3] and parts[3].upper() != "[N/A]" else None
        vram_total_mib = _parse_optional_float(parts[4])

        if len(parts) == 9:
            vram_used_mib = _parse_optional_float(parts[5])
            gpu_sm_util_pct = _parse_optional_float(parts[6])
            nvml_mem_ctrl_util_pct = _parse_optional_float(parts[7])
            cc_raw = parts[8]
        else:
            vram_used_mib = None
            gpu_sm_util_pct = None
            nvml_mem_ctrl_util_pct = None
            cc_raw = parts[5]

        cc_tuple = _parse_compute_capability(cc_raw)
        cc_str = f"{cc_tuple[0]}.{cc_tuple[1]}" if cc_tuple else None
        arch = _SM_TO_ARCHITECTURE.get(cc_tuple) if cc_tuple else None

        vram_total_gb = (
            round(vram_total_mib / 1024.0, 3) if vram_total_mib is not None else None
        )
        vram_used_gb = (
            round(vram_used_mib / 1024.0, 3) if vram_used_mib is not None else None
        )
        vram_capacity_util_pct = (
            round((vram_used_mib / vram_total_mib) * 100.0, 2)
            if (vram_used_mib is not None and vram_total_mib and vram_total_mib > 0)
            else None
        )

        devices.append(
            {
                "index": index,
                "gpu_model": gpu_model,
                "gpu_uuid": gpu_uuid,
                "driver_version": driver_ver,
                "vram_total_mib": round(vram_total_mib, 3)
                if vram_total_mib is not None
                else None,
                "vram_total_gb": vram_total_gb,
                "vram_used_mib": round(vram_used_mib, 3)
                if vram_used_mib is not None
                else None,
                "vram_used_gb": vram_used_gb,
                "vram_capacity_utilization_pct": vram_capacity_util_pct,
                "gpu_sm_utilization_pct": gpu_sm_util_pct,
                "nvml_memory_controller_utilization_pct": nvml_mem_ctrl_util_pct,
                "compute_capability": cc_str,
                "compute_capability_tuple": list(cc_tuple) if cc_tuple else None,
                "gpu_architecture": arch,
                "gpu_architecture_provenance": (
                    ProvenanceTag.THEORETICAL.value
                    if arch
                    else ProvenanceTag.UNAVAILABLE.value
                ),
            }
        )

    return devices, parse_warnings


def parse_nvidia_smi_compute_apps(stdout: str) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory`` CSV lines."""
    apps: list[dict[str, Any]] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        apps.append(
            {
                "pid": pid,
                "gpu_uuid": parts[1],
                "used_memory_mib": _parse_optional_float(parts[2])
                if len(parts) > 2
                else None,
            }
        )
    return apps


def evaluate_precision_compatibility(cc_str: str | None) -> dict[str, Any]:
    """Derive hardware dtype compatibility from CUDA compute capability (AGENTS.md Section 7)."""
    cc = _parse_compute_capability(cc_str)
    if cc is None:
        return {
            "compute_capability": cc_str,
            "gpu_architecture": None,
            "fp16_supported": None,
            "bf16_supported": None,
            "native_fp8_supported": None,
            "provenance": ProvenanceTag.UNAVAILABLE.value,
        }
    return {
        "compute_capability": f"{cc[0]}.{cc[1]}",
        "gpu_architecture": _SM_TO_ARCHITECTURE.get(cc),
        "fp16_supported": cc >= (5, 3),
        "bf16_supported": cc >= (8, 0),
        "native_fp8_supported": cc >= (8, 9),
        "provenance": ProvenanceTag.THEORETICAL.value,
    }


def default_torch_cuda_probe() -> dict[str, Any]:
    """Read-only PyTorch CUDA probe distinguishing installation from functional CUDA access."""
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return {
            "pytorch_installed": False,
            "pytorch_version": None,
            "torch_cuda_version": None,
            "cuda_available": False,
            "device_count": 0,
            "devices": [],
            "status": "PYTORCH_NOT_INSTALLED",
            "provenance": ProvenanceTag.UNAVAILABLE.value,
        }

    torch_ver = str(getattr(torch, "__version__", "unknown"))
    cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
    try:
        cuda_ok = bool(torch.cuda.is_available())
    except (RuntimeError, OSError, AttributeError) as exc:
        return {
            "pytorch_installed": True,
            "pytorch_version": torch_ver,
            "torch_cuda_version": cuda_ver,
            "cuda_available": False,
            "device_count": 0,
            "devices": [],
            "status": "CUDA_PROBE_ERROR",
            "error": type(exc).__name__,
            "provenance": ProvenanceTag.UNAVAILABLE.value,
        }

    if not cuda_ok:
        return {
            "pytorch_installed": True,
            "pytorch_version": torch_ver,
            "torch_cuda_version": cuda_ver,
            "cuda_available": False,
            "device_count": 0,
            "devices": [],
            "status": "CUDA_UNAVAILABLE",
            "provenance": ProvenanceTag.MEASURED.value,
        }

    devices: list[dict[str, Any]] = []
    count = int(torch.cuda.device_count())
    for idx in range(count):
        name = str(torch.cuda.get_device_name(idx))
        maj, minor = torch.cuda.get_device_capability(idx)
        devices.append(
            {
                "index": idx,
                "name": name,
                "compute_capability": f"{maj}.{minor}",
            }
        )
    return {
        "pytorch_installed": True,
        "pytorch_version": torch_ver,
        "torch_cuda_version": cuda_ver,
        "cuda_available": True,
        "device_count": count,
        "devices": devices,
        "status": "AVAILABLE",
        "provenance": ProvenanceTag.MEASURED.value,
    }


def _safe_probe_command(
    context: ValidatorContext,
    argv: list[str],
    *,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Run an allowlisted probe command via SafeSubprocessRunner, catching missing binary/timeout."""
    try:
        res = context.runner.run(argv, timeout_s=timeout_s)
    except FileNotFoundError:
        return {
            "found": False,
            "returncode": None,
            "timed_out": False,
            "duration_s": 0.0,
            "stdout": "",
            "stderr": "executable_not_found",
            "secrets_redacted": [],
        }
    return {
        "found": True,
        "returncode": res.returncode,
        "timed_out": res.timed_out,
        "duration_s": res.duration_s,
        "stdout": res.stdout_redacted,
        "stderr": res.stderr_redacted,
        "secrets_redacted": res.secrets_redacted,
    }


def _make_check(
    *,
    check_id: str,
    status: ValidationStatus,
    provenance: ProvenanceTag,
    duration_s: float,
    summary: str,
    details: dict[str, Any],
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "status": status.value,
        "provenance": provenance.value,
        "timestamp": datetime.now(UTC).isoformat(),
        "duration_s": round(max(0.0, duration_s), 4),
        "summary": summary,
        "details": details,
    }


TorchProbeFn = Callable[[], dict[str, Any]]


class GPUValidator:
    """Read-only NVIDIA GPU, NVML telemetry, PyTorch CUDA, and profiler readiness validator."""

    stage_id = ValidationStageId.GPU

    def __init__(
        self,
        *,
        model_fit_request: ModelFitRequest | None = None,
        inference_pids: list[int] | None = None,
        torch_probe: TorchProbeFn | None = None,
    ) -> None:
        self.model_fit_request = model_fit_request
        self.inference_pids = inference_pids
        self._torch_probe = torch_probe or default_torch_cuda_probe

    def _run_env_snapshot_utility(self, context: ValidatorContext) -> dict[str, Any]:
        """Reuse ``deployment/gpu/capture_env_snapshot.py`` read-only into staging."""
        snap_script = (
            context.target_project_root
            / "deployment"
            / "gpu"
            / "capture_env_snapshot.py"
        )
        if not snap_script.is_file():
            return {
                "executed": False,
                "reason": "capture_env_snapshot_script_missing",
                "snapshot": None,
            }

        staged_out = context.write_fence.resolve_writable_child(
            context.staging_run_dir, "gpu/_raw_env_snapshot.json"
        )
        probe = _safe_probe_command(
            context,
            [
                context.python_executable,
                str(snap_script),
                "--output",
                str(staged_out),
                "--storage-path",
                str(context.target_project_root),
            ],
            timeout_s=30.0,
        )
        if probe["timed_out"]:
            staged_out.unlink(missing_ok=True)
            return {
                "executed": True,
                "timed_out": True,
                "returncode": None,
                "reason": "capture_env_snapshot_timed_out",
                "snapshot": None,
            }
        if probe["returncode"] != 0 or not staged_out.is_file():
            staged_out.unlink(missing_ok=True)
            return {
                "executed": True,
                "timed_out": False,
                "returncode": probe["returncode"],
                "reason": f"capture_env_snapshot_failed(rc={probe['returncode']})",
                "snapshot": None,
            }
        try:
            data = json.loads(staged_out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {
                "executed": True,
                "timed_out": False,
                "returncode": probe["returncode"],
                "reason": "capture_env_snapshot_malformed_json",
                "snapshot": None,
            }
        finally:
            staged_out.unlink(missing_ok=True)

        if not isinstance(data, dict):
            return {
                "executed": True,
                "timed_out": False,
                "returncode": probe["returncode"],
                "reason": "capture_env_snapshot_non_object_json",
                "snapshot": None,
            }
        return {
            "executed": True,
            "timed_out": False,
            "returncode": 0,
            "reason": None,
            "snapshot": data,
        }

    def run(self, context: ValidatorContext) -> StageResult:
        """Assess GPU hardware, NVML telemetry, PyTorch CUDA, and profiler readiness."""
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()
        errors: list[str] = []
        warnings: list[str] = []
        evidence_ids: list[str] = []
        checks: list[dict[str, Any]] = []

        # 1. Hardware detection via nvidia-smi.
        smi_probe = _safe_probe_command(
            context,
            [
                "nvidia-smi",
                (
                    "--query-gpu=index,name,uuid,driver_version,memory.total,memory.used,"
                    "utilization.gpu,utilization.memory,compute_cap"
                ),
                "--format=csv,noheader,nounits",
            ],
            timeout_s=15.0,
        )
        smi_devices: list[dict[str, Any]] = []
        smi_parse_warnings: list[str] = []
        if smi_probe["timed_out"]:
            warnings.append("nvidia-smi GPU query timed out.")
        elif smi_probe["found"] and smi_probe["returncode"] == 0:
            smi_devices, smi_parse_warnings = parse_nvidia_smi_gpu_csv(
                smi_probe["stdout"]
            )
            warnings.extend(smi_parse_warnings)
        elif smi_probe["found"] and smi_probe["returncode"] != 0:
            warnings.append(f"nvidia-smi exited with code {smi_probe['returncode']}.")

        # 2. Reuse deployment/gpu/capture_env_snapshot.py for NVML & CUDA telemetry status.
        snap_info = self._run_env_snapshot_utility(context)
        snap = snap_info.get("snapshot") or {}
        if snap_info.get("timed_out"):
            warnings.append("capture_env_snapshot.py timed out.")
        elif snap_info.get("executed") and snap_info.get("reason"):
            warnings.append(f"capture_env_snapshot.py issue: {snap_info['reason']}.")

        nvml_block = (
            snap.get("gpu_nvml") if isinstance(snap.get("gpu_nvml"), dict) else {}
        )
        nvml_available = bool(nvml_block.get("available", False))
        nvml_devices = (
            nvml_block.get("devices")
            if isinstance(nvml_block.get("devices"), list)
            else []
        )
        nvml_reason = nvml_block.get("reason") or (
            None if nvml_available else snap_info.get("reason") or "nvml_unavailable"
        )
        cuda_block = snap.get("cuda") if isinstance(snap.get("cuda"), dict) else {}

        # Merge hardware presence: either nvidia-smi or NVML detected a real GPU.
        gpu_available = bool(smi_devices or (nvml_available and nvml_devices))

        # 3. PyTorch CUDA probe (distinguishes installed vs functional CUDA).
        t_torch = time.perf_counter()
        torch_info = self._torch_probe()
        torch_dur = time.perf_counter() - t_torch
        if not torch_info.get("pytorch_installed", False):
            warnings.append("PyTorch is not installed in this runtime.")
            checks.append(
                _make_check(
                    check_id="gpu.pytorch_cuda",
                    status=ValidationStatus.UNAVAILABLE,
                    provenance=ProvenanceTag.UNAVAILABLE,
                    duration_s=torch_dur,
                    summary="PyTorch not installed; CUDA access cannot be verified via PyTorch.",
                    details=torch_info,
                )
            )
        elif not torch_info.get("cuda_available", False):
            if gpu_available:
                warnings.append(
                    "PyTorch is installed, but torch.cuda.is_available() is False despite GPU "
                    "hardware presence."
                )
            checks.append(
                _make_check(
                    check_id="gpu.pytorch_cuda",
                    status=ValidationStatus.FAILED
                    if gpu_available
                    else ValidationStatus.UNAVAILABLE,
                    provenance=ProvenanceTag(
                        torch_info.get("provenance", ProvenanceTag.MEASURED.value)
                    ),
                    duration_s=torch_dur,
                    summary="PyTorch installed, but functional CUDA access is unavailable.",
                    details=torch_info,
                )
            )
        else:
            checks.append(
                _make_check(
                    check_id="gpu.pytorch_cuda",
                    status=ValidationStatus.PASSED,
                    provenance=ProvenanceTag.MEASURED,
                    duration_s=torch_dur,
                    summary=(
                        f"PyTorch {torch_info.get('pytorch_version')} CUDA "
                        f"{torch_info.get('torch_cuda_version')} functional "
                        f"({torch_info.get('device_count')} device(s))."
                    ),
                    details=torch_info,
                )
            )

        # Handle absent GPU cleanly without fabricating values.
        if not gpu_available:
            reason = (
                "nvidia_smi_timed_out"
                if smi_probe["timed_out"]
                else (
                    "nvidia_smi_not_found"
                    if not smi_probe["found"]
                    else f"no_nvidia_gpu_detected(rc={smi_probe['returncode']})"
                )
            )
            hw_status = (
                ValidationStatus.BLOCKED
                if context.profile.require_gpu
                else ValidationStatus.SKIPPED_NO_GPU
            )
            checks.insert(
                0,
                _make_check(
                    check_id="gpu.hardware_detection",
                    status=hw_status,
                    provenance=ProvenanceTag.UNAVAILABLE,
                    duration_s=smi_probe["duration_s"],
                    summary=f"No NVIDIA GPU detected ({reason}).",
                    details={"reason": reason, "nvidia_smi_found": smi_probe["found"]},
                ),
            )
            checks.insert(
                1,
                _make_check(
                    check_id="gpu.nvml_telemetry",
                    status=ValidationStatus.UNAVAILABLE,
                    provenance=ProvenanceTag.UNAVAILABLE,
                    duration_s=0.0,
                    summary=f"NVML telemetry unavailable ({nvml_reason}).",
                    details={"nvml_available": False, "reason": nvml_reason},
                ),
            )

            payload = {
                "gpu_available": False,
                "nvml_available": False,
                "telemetry_status": "UNAVAILABLE",
                "provenance": ProvenanceTag.UNAVAILABLE.value,
                "reason": reason,
                "require_gpu": context.profile.require_gpu,
                "devices": [],
                "gpu_process_pids": [],
                "pytorch_cuda": torch_info,
                "cuda_runtime": cuda_block,
                "checks": checks,
                "peak_memory_bandwidth_gbps": None,
                "peak_memory_bandwidth_provenance": ProvenanceTag.UNAVAILABLE.value,
                "dram_bandwidth_achieved_gbps": None,
                "dram_bandwidth_achieved_provenance": ProvenanceTag.UNAVAILABLE.value,
            }
            ev = context.evidence_collector.collect_json(
                stage_id=self.stage_id,
                kind=EvidenceKind.JSON_ARTIFACT,
                relative_path="gpu/gpu_validation.json",
                payload=payload,
                provenance=ProvenanceTag.UNAVAILABLE,
                evidence_id="gpu-validation-summary",
            )
            evidence_ids.append(ev.evidence_id)

            completed_at = datetime.now(UTC)
            if context.profile.require_gpu:
                errors.append(
                    f"Profile requires a GPU (require_gpu=True), but no NVIDIA GPU was detected "
                    f"({reason})."
                )
                return StageResult(
                    stage_id=self.stage_id,
                    status=ValidationStatus.BLOCKED,
                    provenance=ProvenanceTag.UNAVAILABLE,
                    started_at=started_at,
                    completed_at=completed_at,
                    duration_s=round(time.perf_counter() - t0, 4),
                    summary="GPU validation blocked: no NVIDIA GPU detected in GPU profile.",
                    evidence_ids=evidence_ids,
                    warnings=warnings,
                    errors=errors,
                    details=payload,
                )

            warnings.append(
                "No NVIDIA GPU attached; GPU checks skipped cleanly (CPU-only runtime)."
            )
            return StageResult(
                stage_id=self.stage_id,
                status=ValidationStatus.SKIPPED_NO_GPU,
                provenance=ProvenanceTag.UNAVAILABLE,
                started_at=started_at,
                completed_at=completed_at,
                duration_s=round(time.perf_counter() - t0, 4),
                summary="No NVIDIA GPU attached; GPU validation skipped cleanly.",
                evidence_ids=evidence_ids,
                warnings=warnings,
                details=payload,
            )

        # Primary device selection (prefer nvidia-smi for utilization, fill gaps from NVML).
        if smi_devices:
            primary = dict(smi_devices[0])
            if nvml_devices:
                nv0 = nvml_devices[0]
                primary["gpu_model"] = primary.get("gpu_model") or nv0.get("gpu_model")
                primary["gpu_uuid"] = primary.get("gpu_uuid") or nv0.get("gpu_uuid")
                primary["compute_capability"] = primary.get(
                    "compute_capability"
                ) or nv0.get("compute_capability")
                primary["driver_version"] = primary.get(
                    "driver_version"
                ) or nvml_block.get("driver_version")
                if (
                    primary.get("vram_total_gb") is None
                    and nv0.get("vram_total_gb") is not None
                ):
                    primary["vram_total_gb"] = nv0["vram_total_gb"]
        else:
            nv0 = nvml_devices[0]
            cc_tuple = _parse_compute_capability(nv0.get("compute_capability"))
            primary = {
                "index": nv0.get("index", 0),
                "gpu_model": nv0.get("gpu_model"),
                "gpu_uuid": nv0.get("gpu_uuid"),
                "driver_version": nvml_block.get("driver_version"),
                "vram_total_gb": nv0.get("vram_total_gb"),
                "vram_used_gb": (
                    round(nv0["vram_used_bytes"] / (1024**3), 3)
                    if isinstance(nv0.get("vram_used_bytes"), (int, float))
                    else None
                ),
                "vram_capacity_utilization_pct": None,
                "gpu_sm_utilization_pct": None,
                "nvml_memory_controller_utilization_pct": None,
                "compute_capability": nv0.get("compute_capability"),
                "gpu_architecture": _SM_TO_ARCHITECTURE.get(cc_tuple)
                if cc_tuple
                else None,
            }

        missing_props = [
            k
            for k in (
                "gpu_model",
                "gpu_uuid",
                "driver_version",
                "vram_total_gb",
                "compute_capability",
            )
            if primary.get(k) is None
        ]
        if missing_props:
            warnings.append(
                f"Incomplete GPU device properties (UNAVAILABLE): {missing_props}"
            )

        checks.insert(
            0,
            _make_check(
                check_id="gpu.hardware_detection",
                status=ValidationStatus.PASSED,
                provenance=ProvenanceTag.MEASURED,
                duration_s=smi_probe["duration_s"],
                summary=(
                    f"Detected {primary.get('gpu_model') or 'UNKNOWN_GPU'} "
                    f"(UUID={primary.get('gpu_uuid') or 'UNAVAILABLE'})."
                ),
                details={
                    "primary_device": primary,
                    "missing_properties": missing_props,
                },
            ),
        )

        # Record NVML telemetry status separately from hardware detection.
        if nvml_available:
            checks.insert(
                1,
                _make_check(
                    check_id="gpu.nvml_telemetry",
                    status=ValidationStatus.PASSED,
                    provenance=ProvenanceTag.MEASURED,
                    duration_s=0.0,
                    summary=f"NVML telemetry available (driver={nvml_block.get('driver_version')}).",
                    details={"nvml_available": True, "device_count": len(nvml_devices)},
                ),
            )
        else:
            warnings.append(
                f"GPU hardware detected, but NVML telemetry is unavailable ({nvml_reason})."
            )
            checks.insert(
                1,
                _make_check(
                    check_id="gpu.nvml_telemetry",
                    status=ValidationStatus.UNAVAILABLE,
                    provenance=ProvenanceTag.UNAVAILABLE,
                    duration_s=0.0,
                    summary=f"NVML telemetry unavailable ({nvml_reason}).",
                    details={"nvml_available": False, "reason": nvml_reason},
                ),
            )

        precision_support = evaluate_precision_compatibility(
            primary.get("compute_capability")
        )
        checks.append(
            _make_check(
                check_id="gpu.precision_compatibility",
                status=(
                    ValidationStatus.PASSED
                    if precision_support["provenance"]
                    == ProvenanceTag.THEORETICAL.value
                    else ValidationStatus.UNAVAILABLE
                ),
                provenance=ProvenanceTag(precision_support["provenance"]),
                duration_s=0.0,
                summary=(
                    f"SM {precision_support['compute_capability']} "
                    f"({precision_support['gpu_architecture'] or 'Unknown'}): "
                    f"BF16={precision_support['bf16_supported']}, "
                    f"FP8={precision_support['native_fp8_supported']}."
                ),
                details=precision_support,
            )
        )

        # 4. Discover running compute processes on GPU(s) for co-location checks.
        apps_probe = _safe_probe_command(
            context,
            [
                "nvidia-smi",
                "--query-compute-apps=pid,gpu_uuid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            timeout_s=15.0,
        )
        compute_apps = (
            parse_nvidia_smi_compute_apps(apps_probe["stdout"])
            if (
                apps_probe["found"]
                and apps_probe["returncode"] == 0
                and not apps_probe["timed_out"]
            )
            else []
        )
        primary_uuid = primary.get("gpu_uuid")
        gpu_process_pids = sorted(
            {
                app["pid"]
                for app in compute_apps
                if primary_uuid is None or app["gpu_uuid"] == primary_uuid
            }
        )

        if self.inference_pids is not None:
            matched_inf_pids = sorted(set(self.inference_pids) & set(gpu_process_pids))
            checks.append(
                _make_check(
                    check_id="gpu.colocation_association",
                    status=(
                        ValidationStatus.PASSED
                        if matched_inf_pids
                        else ValidationStatus.UNAVAILABLE
                    ),
                    provenance=(
                        ProvenanceTag.MEASURED
                        if matched_inf_pids
                        else ProvenanceTag.UNAVAILABLE
                    ),
                    duration_s=apps_probe["duration_s"],
                    summary=(
                        f"Inference PID(s) {matched_inf_pids} verified on GPU {primary_uuid}."
                        if matched_inf_pids
                        else "No supplied inference PID found on GPU compute process list."
                    ),
                    details={
                        "supplied_inference_pids": sorted(set(self.inference_pids)),
                        "gpu_process_pids": gpu_process_pids,
                        "matched_pids": matched_inf_pids,
                    },
                )
            )

        # 5. Probe profiler availability & Nsight Compute counter permissions.
        dcgm_p = _safe_probe_command(context, ["dcgmi", "--version"])
        nsys_p = _safe_probe_command(context, ["nsys", "--version"])
        ncu_p = _safe_probe_command(context, ["ncu", "--version"])

        ncu_counters_permitted: bool | None = None
        ncu_permission_detail = "ncu_not_installed"
        if ncu_p["found"] and ncu_p["returncode"] == 0 and not ncu_p["timed_out"]:
            q_p = _safe_probe_command(
                context, ["ncu", "--query-metrics"], timeout_s=20.0
            )
            combined = f"{q_p['stdout']}\n{q_p['stderr']}"
            if q_p["timed_out"]:
                ncu_counters_permitted = False
                ncu_permission_detail = "ncu_query_timed_out"
                warnings.append("ncu --query-metrics timed out.")
            elif "ERR_NVGPUCTRPERM" in combined:
                ncu_counters_permitted = False
                ncu_permission_detail = "ERR_NVGPUCTRPERM"
                warnings.append(
                    "Nsight Compute hardware counters blocked (ERR_NVGPUCTRPERM). "
                    "Achieved DRAM bandwidth must remain UNAVAILABLE; never substitute NVML %."
                )
            elif q_p["returncode"] == 0:
                ncu_counters_permitted = True
                ncu_permission_detail = "permitted"
            else:
                ncu_counters_permitted = False
                ncu_permission_detail = f"ncu_query_failed(rc={q_p['returncode']})"
                warnings.append(f"ncu --query-metrics failed (rc={q_p['returncode']}).")

        profilers_info = {
            "dcgm_available": dcgm_p["found"] and dcgm_p["returncode"] == 0,
            "dcgm_version": dcgm_p["stdout"].strip() or None,
            "nsight_systems_available": nsys_p["found"] and nsys_p["returncode"] == 0,
            "nsight_systems_version": nsys_p["stdout"].strip() or None,
            "nsight_compute_available": ncu_p["found"] and ncu_p["returncode"] == 0,
            "nsight_compute_version": ncu_p["stdout"].strip() or None,
            "ncu_counters_permitted": ncu_counters_permitted,
            "ncu_permission_detail": ncu_permission_detail,
        }
        checks.append(
            _make_check(
                check_id="gpu.profiler_permissions",
                status=(
                    ValidationStatus.PASSED
                    if ncu_counters_permitted is True
                    else ValidationStatus.UNAVAILABLE
                ),
                provenance=(
                    ProvenanceTag.MEASURED
                    if ncu_counters_permitted is not None
                    else ProvenanceTag.UNAVAILABLE
                ),
                duration_s=0.0,
                summary=f"Nsight Compute counter status: {ncu_permission_detail}.",
                details=profilers_info,
            )
        )

        # 6. Optional analytical model-fit preflight (reuses deployment/gpu/check_model_fit.py).
        model_fit_result: dict[str, Any] | None = None
        if (
            self.model_fit_request is not None
            and primary.get("vram_total_gb") is not None
        ):
            fit_script = (
                context.target_project_root
                / "deployment"
                / "gpu"
                / "check_model_fit.py"
            )
            if fit_script.is_file():
                staged_fit = context.write_fence.resolve_writable_child(
                    context.staging_run_dir, "gpu/_raw_model_fit.json"
                )
                req = self.model_fit_request
                fit_p = _safe_probe_command(
                    context,
                    [
                        context.python_executable,
                        str(fit_script),
                        "--model-name",
                        req.model_name,
                        "--vram-total-gb",
                        str(primary["vram_total_gb"]),
                        "--params-b",
                        str(req.params_b),
                        "--weight-dtype",
                        req.weight_dtype,
                        "--kv-cache-dtype",
                        req.kv_cache_dtype,
                        "--num-layers",
                        str(req.num_layers),
                        "--num-kv-heads",
                        str(req.num_kv_heads),
                        "--head-dim",
                        str(req.head_dim),
                        "--max-model-len",
                        str(req.max_model_len),
                        "--max-num-seqs",
                        str(req.max_num_seqs),
                        "--tensor-parallel-size",
                        str(req.tensor_parallel_size),
                        "--gpu-memory-utilization",
                        str(req.gpu_memory_utilization),
                        "--model-license",
                        req.model_license,
                        "--output",
                        str(staged_fit),
                    ],
                    timeout_s=30.0,
                )
                if staged_fit.is_file():
                    try:
                        model_fit_result = json.loads(
                            staged_fit.read_text(encoding="utf-8")
                        )
                    except json.JSONDecodeError:
                        warnings.append("check_model_fit.py produced malformed JSON.")
                    finally:
                        staged_fit.unlink(missing_ok=True)
                    if model_fit_result is not None:
                        ev_fit = context.evidence_collector.collect_json(
                            stage_id=self.stage_id,
                            kind=EvidenceKind.JSON_ARTIFACT,
                            relative_path="gpu/model_fit_preflight.json",
                            payload=model_fit_result,
                            provenance=ProvenanceTag.ESTIMATED,
                            evidence_id="gpu-model-fit-preflight",
                        )
                        evidence_ids.append(ev_fit.evidence_id)
                        if not model_fit_result.get("fits", False):
                            errors.append(
                                f"Analytical model-fit preflight failed: "
                                f"{model_fit_result.get('blocking_reasons', [])}"
                            )
                elif fit_p["timed_out"]:
                    warnings.append("check_model_fit.py timed out.")
                elif fit_p["returncode"] != 0:
                    warnings.append(
                        f"check_model_fit.py exited with rc={fit_p['returncode']} without output."
                    )

        summary_payload = {
            "gpu_available": True,
            "nvml_available": nvml_available,
            "telemetry_status": "AVAILABLE" if nvml_available else "UNAVAILABLE",
            "device_count": len(smi_devices) if smi_devices else len(nvml_devices),
            "gpu_model": primary.get("gpu_model"),
            "gpu_uuid": primary.get("gpu_uuid"),
            "driver_version": primary.get("driver_version"),
            "compute_capability": primary.get("compute_capability"),
            "gpu_architecture": primary.get("gpu_architecture"),
            "vram_total_gb": primary.get("vram_total_gb"),
            "vram_used_gb": primary.get("vram_used_gb"),
            "vram_capacity_utilization_pct": primary.get(
                "vram_capacity_utilization_pct"
            ),
            "gpu_sm_utilization_pct": primary.get("gpu_sm_utilization_pct"),
            "nvml_memory_controller_utilization_pct": primary.get(
                "nvml_memory_controller_utilization_pct"
            ),
            "devices": smi_devices if smi_devices else nvml_devices,
            "gpu_process_pids": gpu_process_pids,
            "pytorch_cuda": torch_info,
            "cuda_runtime": cuda_block,
            "precision_support": precision_support,
            "profilers": profilers_info,
            "model_fit_preflight": model_fit_result,
            "checks": checks,
            "dram_bandwidth_achieved_gbps": None,
            "dram_bandwidth_achieved_provenance": ProvenanceTag.UNAVAILABLE.value,
        }
        ev_summary = context.evidence_collector.collect_json(
            stage_id=self.stage_id,
            kind=EvidenceKind.JSON_ARTIFACT,
            relative_path="gpu/gpu_validation.json",
            payload=summary_payload,
            provenance=ProvenanceTag.MEASURED,
            evidence_id="gpu-validation-summary",
        )
        evidence_ids.append(ev_summary.evidence_id)

        status = ValidationStatus.FAILED if errors else ValidationStatus.PASSED
        summary_msg = (
            f"GPU verified: {primary.get('gpu_model') or 'UNKNOWN'} "
            f"(UUID={primary.get('gpu_uuid') or 'UNAVAILABLE'}, "
            f"SM {primary.get('compute_capability') or 'UNAVAILABLE'}, "
            f"NVML={'AVAILABLE' if nvml_available else 'UNAVAILABLE'})."
            if status == ValidationStatus.PASSED
            else f"GPU validation failed ({len(errors)} error(s))."
        )

        completed_at = datetime.now(UTC)
        return StageResult(
            stage_id=self.stage_id,
            status=status,
            provenance=ProvenanceTag.MEASURED,
            started_at=started_at,
            completed_at=completed_at,
            duration_s=round(time.perf_counter() - t0, 4),
            summary=summary_msg,
            evidence_ids=evidence_ids,
            warnings=warnings,
            errors=errors,
            details=summary_payload,
        )
