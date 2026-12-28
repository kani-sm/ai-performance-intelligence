"""Host and NVIDIA GPU discovery with graceful CPU-only fallback and optional DCGM.

Preserves strict physical semantics:
- VRAM capacity utilization (bytes / %)
- NVML memory-controller utilization (%, NOT bandwidth)
- DCGM DRAM_ACTIVE (ratio, corroborating activity signal, NOT GB/s)
- Achieved DRAM bandwidth (GB/s, UNAVAILABLE unless validated profiler counter exists)
- Theoretical peak memory bandwidth (`peak_memory_bandwidth_gbps`, GB/s, THEORETICAL)
"""

import contextlib
import hashlib
import importlib
import os
import platform
import socket
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from app.core.enums import ProvenanceTag
from app.data.schemas import HardwareProfileCreate, MetricSampleCreate
from app.measurement.contracts import HardwareDiscoveryResult


class DCGMProvider(Protocol):
    """Optional DCGM provider interface returning corroborating activity signals."""

    def read_dram_active(self, gpu_index: int) -> float | None:
        """Return DRAM_ACTIVE fraction in [0.0, 1.0] or None when unavailable."""


def get_collector_host_identity() -> tuple[str, str]:
    """Return ``(collector_host_id, hostname)`` identifying the collector physical host."""
    hostname = socket.gethostname()
    machine_id: str | None = None

    linux_machine_id = Path("/etc/machine-id")
    if linux_machine_id.exists():
        try:
            text = linux_machine_id.read_text(encoding="utf-8").strip()
            if text:
                machine_id = text
        except OSError:
            machine_id = None

    if not machine_id:
        raw_fingerprint = f"{hostname}|{platform.system()}|{platform.machine()}|{os.name}"
        machine_id = hashlib.sha256(raw_fingerprint.encode("utf-8")).hexdigest()[:16]

    return f"{hostname}:{machine_id}", hostname


def _decode_nvml_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _safe_nvml_call(fn: Any, *args: Any) -> Any | None:
    try:
        return fn(*args)
    except Exception:
        return None


def _try_import_pynvml() -> Any | None:
    try:
        return importlib.import_module("pynvml")
    except ImportError:
        return None


def _try_import_psutil() -> Any | None:
    try:
        return importlib.import_module("psutil")
    except ImportError:
        return None


def _read_cpu_and_ram(
    psutil_mod: Any | None,
) -> tuple[str | None, float | None, int | None, int | None]:
    cpu_model = platform.processor() or platform.machine() or None
    if psutil_mod is None:
        return cpu_model, None, None, None

    try:
        cpu_util = float(psutil_mod.cpu_percent(interval=None))
    except Exception:
        cpu_util = None

    try:
        vm = psutil_mod.virtual_memory()
        ram_total = int(vm.total)
        ram_used = int(vm.used)
    except Exception:
        ram_total = None
        ram_used = None

    return cpu_model, cpu_util, ram_total, ram_used


class HardwareDiscoveryCollector:
    """Collects host CPU/RAM and NVIDIA GPU telemetry via optional NVML and DCGM."""

    def __init__(
        self,
        *,
        nvml_module: Any | None = None,
        psutil_module: Any | None = None,
        dcgm_provider: DCGMProvider | None = None,
        gpu_index: int = 0,
        load_system_modules: bool = True,
    ) -> None:
        self._nvml = (
            nvml_module
            if nvml_module is not None
            else (_try_import_pynvml() if load_system_modules else None)
        )
        self._psutil = (
            psutil_module
            if psutil_module is not None
            else (_try_import_psutil() if load_system_modules else None)
        )
        self._dcgm = dcgm_provider
        self._gpu_index = gpu_index

    def _nvml_init(self) -> tuple[bool, str | None]:
        if self._nvml is None:
            return False, "pynvml is not installed; running in CPU-only fallback mode."
        try:
            self._nvml.nvmlInit()
            return True, None
        except Exception as exc:
            return False, f"NVML initialization failed ({type(exc).__name__}); CPU-only fallback."

    def _nvml_shutdown(self) -> None:
        if self._nvml is not None:
            with contextlib.suppress(Exception):
                self._nvml.nvmlShutdown()

    def _read_gpu_process_pids(self, handle: Any) -> list[int]:
        pids: set[int] = set()
        for fn_name in (
            "nvmlDeviceGetComputeRunningProcesses",
            "nvmlDeviceGetGraphicsRunningProcesses",
        ):
            fn = getattr(self._nvml, fn_name, None)
            if fn is None:
                continue
            procs = _safe_nvml_call(fn, handle)
            if procs:
                for proc in procs:
                    pid = getattr(proc, "pid", None)
                    if isinstance(pid, int):
                        pids.add(pid)
        return sorted(pids)

    def discover(
        self,
        *,
        benchmark_id: str | None = None,
        theoretical_specs: dict[str, Any] | None = None,
        hardware_spec_source: str | None = None,
        attach_gpu_telemetry: bool = True,
    ) -> HardwareDiscoveryResult:
        """Discover host and GPU metadata separating discovered facts from theoretical specs."""
        now = datetime.now(UTC)
        host_id, _ = get_collector_host_identity()
        cpu_model, cpu_util, ram_total, ram_used = _read_cpu_and_ram(self._psutil)
        warnings: list[str] = []
        errors: list[str] = []
        samples: list[MetricSampleCreate] = []

        if self._psutil is None:
            warnings.append("psutil is not installed; CPU utilization and RAM usage unavailable.")

        if self._dcgm is None:
            warnings.append("DCGM provider not configured; DRAM_ACTIVE signal is UNAVAILABLE.")

        # Emit host CPU/RAM samples when bound to a benchmark_id.
        def _add_sample(
            name: str,
            value: float | None,
            unit: str,
            source: str,
            provenance: ProvenanceTag,
            labels: dict[str, Any] | None = None,
        ) -> None:
            if benchmark_id is None:
                return
            samples.append(
                MetricSampleCreate(
                    benchmark_id=benchmark_id,
                    metric_name=name,
                    value=None if provenance == ProvenanceTag.UNAVAILABLE else value,
                    unit=unit,
                    timestamp=now,
                    source=source,
                    provenance=provenance,
                    labels_json=labels,
                )
            )

        _add_sample(
            "cpu_utilization_pct",
            cpu_util,
            "%",
            "psutil",
            ProvenanceTag.MEASURED if cpu_util is not None else ProvenanceTag.UNAVAILABLE,
            {"collector_host_id": host_id},
        )
        _add_sample(
            "system_ram_used_bytes",
            float(ram_used) if ram_used is not None else None,
            "bytes",
            "psutil",
            ProvenanceTag.MEASURED if ram_used is not None else ProvenanceTag.UNAVAILABLE,
            {"collector_host_id": host_id},
        )
        _add_sample(
            "system_ram_total_bytes",
            float(ram_total) if ram_total is not None else None,
            "bytes",
            "psutil",
            ProvenanceTag.MEASURED if ram_total is not None else ProvenanceTag.UNAVAILABLE,
            {"collector_host_id": host_id},
        )

        # Keep theoretical specs strictly separate from discovered runtime fields.
        theo = dict(theoretical_specs or {})
        peak_bw = theo.get("peak_memory_bandwidth_gbps")
        peak_compute = theo.get("peak_compute_tflops")
        spec_provenance = ProvenanceTag.THEORETICAL if theo else ProvenanceTag.UNAVAILABLE

        if not attach_gpu_telemetry:
            warnings.append(
                "GPU telemetry attachment disabled because GPU co-location is not verified."
            )
            _add_sample(
                "dram_bandwidth_achieved_gbps",
                None,
                "GB/s",
                "hardware_profiler",
                ProvenanceTag.UNAVAILABLE,
                {"reason": "gpu_colocation_unverified"},
            )
            return HardwareDiscoveryResult(
                profile=None,
                collector_host_id=host_id,
                gpu_available=False,
                nvml_available=False,
                dcgm_available=self._dcgm is not None,
                cpu_model=cpu_model,
                system_ram_total_bytes=ram_total,
                system_ram_used_bytes=ram_used,
                warnings=warnings,
                errors=errors,
                samples=samples,
            )

        nvml_ok, nvml_err = self._nvml_init()
        if not nvml_ok:
            if nvml_err:
                warnings.append(nvml_err)
            _add_sample("gpu_sm_utilization_pct", None, "%", "nvml", ProvenanceTag.UNAVAILABLE)
            _add_sample(
                "gpu_nvml_memory_controller_utilization_pct",
                None,
                "%",
                "nvml",
                ProvenanceTag.UNAVAILABLE,
            )
            _add_sample(
                "gpu_dcgm_dram_active_ratio", None, "ratio", "dcgm", ProvenanceTag.UNAVAILABLE
            )
            _add_sample(
                "dram_bandwidth_achieved_gbps",
                None,
                "GB/s",
                "hardware_profiler",
                ProvenanceTag.UNAVAILABLE,
            )
            return HardwareDiscoveryResult(
                profile=HardwareProfileCreate(
                    gpu_model="UNAVAILABLE (CPU-only host)",
                    peak_memory_bandwidth_gbps=peak_bw,
                    peak_compute_tflops=peak_compute,
                    hardware_spec_source=hardware_spec_source,
                    hardware_spec_provenance=spec_provenance,
                    discovered_fields_json={
                        "collector_host_id": host_id,
                        "cpu_model": cpu_model,
                        "system_ram_total_bytes": ram_total,
                        "nvml_available": False,
                    },
                    theoretical_fields_json=theo or None,
                ),
                collector_host_id=host_id,
                gpu_available=False,
                nvml_available=False,
                dcgm_available=self._dcgm is not None,
                cpu_model=cpu_model,
                system_ram_total_bytes=ram_total,
                system_ram_used_bytes=ram_used,
                warnings=warnings,
                errors=errors,
                samples=samples,
            )

        try:
            count = _safe_nvml_call(self._nvml.nvmlDeviceGetCount) or 0
            if count <= self._gpu_index:
                errors.append(f"Requested GPU index {self._gpu_index} unavailable (count={count}).")
                return HardwareDiscoveryResult(
                    profile=None,
                    collector_host_id=host_id,
                    gpu_available=False,
                    nvml_available=True,
                    dcgm_available=self._dcgm is not None,
                    cpu_model=cpu_model,
                    system_ram_total_bytes=ram_total,
                    system_ram_used_bytes=ram_used,
                    warnings=warnings,
                    errors=errors,
                    samples=samples,
                )

            handle = self._nvml.nvmlDeviceGetHandleByIndex(self._gpu_index)
            raw_name = _safe_nvml_call(self._nvml.nvmlDeviceGetName, handle)
            gpu_model = _decode_nvml_str(raw_name) if raw_name is not None else "Unknown NVIDIA GPU"
            raw_uuid = _safe_nvml_call(self._nvml.nvmlDeviceGetUUID, handle)
            gpu_uuid = _decode_nvml_str(raw_uuid) if raw_uuid is not None else None

            cc_fn = getattr(self._nvml, "nvmlDeviceGetCudaComputeCapability", None)
            cc = _safe_nvml_call(cc_fn, handle) if cc_fn else None
            compute_cap = f"{cc[0]}.{cc[1]}" if cc and len(cc) == 2 else None

            arch_fn = getattr(self._nvml, "nvmlDeviceGetArchitecture", None)
            arch_raw = _safe_nvml_call(arch_fn, handle) if arch_fn else None
            gpu_arch = str(arch_raw) if arch_raw is not None else theo.get("gpu_architecture")

            mem_info = _safe_nvml_call(self._nvml.nvmlDeviceGetMemoryInfo, handle)
            vram_total = int(mem_info.total) if mem_info is not None else None
            vram_used = int(mem_info.used) if mem_info is not None else None
            vram_capacity_gb = round(vram_total / (1024**3), 3) if vram_total is not None else None
            vram_util_pct = (
                round((vram_used / vram_total) * 100.0, 3)
                if vram_total and vram_used is not None
                else None
            )

            util = _safe_nvml_call(self._nvml.nvmlDeviceGetUtilizationRates, handle)
            sm_util_pct = float(util.gpu) if util is not None else None
            # NVML memory-controller utilization is activity %, NOT achieved bandwidth in GB/s.
            nvml_mem_ctrl_util_pct = float(util.memory) if util is not None else None

            power_mw = _safe_nvml_call(self._nvml.nvmlDeviceGetPowerUsage, handle)
            power_w = round(float(power_mw) / 1000.0, 3) if power_mw is not None else None

            temp_fn = getattr(self._nvml, "nvmlDeviceGetTemperature", None)
            temp_type = getattr(self._nvml, "NVML_TEMPERATURE_GPU", 0)
            temp_c = _safe_nvml_call(temp_fn, handle, temp_type) if temp_fn else None

            clock_fn = getattr(self._nvml, "nvmlDeviceGetClockInfo", None)
            sm_clock_type = getattr(self._nvml, "NVML_CLOCK_SM", 1)
            mem_clock_type = getattr(self._nvml, "NVML_CLOCK_MEM", 2)
            sm_clock_mhz = _safe_nvml_call(clock_fn, handle, sm_clock_type) if clock_fn else None
            mem_clock_mhz = _safe_nvml_call(clock_fn, handle, mem_clock_type) if clock_fn else None

            throttle_fn = getattr(self._nvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None)
            throttle_reasons = _safe_nvml_call(throttle_fn, handle) if throttle_fn else None

            pcie_gen_fn = getattr(self._nvml, "nvmlDeviceGetCurrPcieLinkGeneration", None)
            pcie_width_fn = getattr(self._nvml, "nvmlDeviceGetCurrPcieLinkWidth", None)
            pcie_gen = _safe_nvml_call(pcie_gen_fn, handle) if pcie_gen_fn else None
            pcie_width = _safe_nvml_call(pcie_width_fn, handle) if pcie_width_fn else None

            process_pids = self._read_gpu_process_pids(handle)

            dram_active: float | None = None
            dcgm_ok = False
            if self._dcgm is not None:
                try:
                    dram_active = self._dcgm.read_dram_active(self._gpu_index)
                    dcgm_ok = dram_active is not None
                except Exception as exc:
                    errors.append(f"DCGM read failed: {type(exc).__name__}")

            gpu_labels = {"gpu_uuid": gpu_uuid, "gpu_index": self._gpu_index, "host_id": host_id}

            _add_sample(
                "gpu_sm_utilization_pct",
                sm_util_pct,
                "%",
                "nvml",
                ProvenanceTag.MEASURED if sm_util_pct is not None else ProvenanceTag.UNAVAILABLE,
                gpu_labels,
            )
            _add_sample(
                "gpu_nvml_memory_controller_utilization_pct",
                nvml_mem_ctrl_util_pct,
                "%",
                "nvml",
                ProvenanceTag.MEASURED
                if nvml_mem_ctrl_util_pct is not None
                else ProvenanceTag.UNAVAILABLE,
                {**gpu_labels, "semantics": "activity_pct_not_bandwidth"},
            )
            _add_sample(
                "gpu_vram_used_bytes",
                float(vram_used) if vram_used is not None else None,
                "bytes",
                "nvml",
                ProvenanceTag.MEASURED if vram_used is not None else ProvenanceTag.UNAVAILABLE,
                gpu_labels,
            )
            _add_sample(
                "gpu_vram_total_bytes",
                float(vram_total) if vram_total is not None else None,
                "bytes",
                "nvml",
                ProvenanceTag.MEASURED if vram_total is not None else ProvenanceTag.UNAVAILABLE,
                gpu_labels,
            )
            _add_sample(
                "gpu_vram_utilization_pct",
                vram_util_pct,
                "%",
                "nvml",
                ProvenanceTag.MEASURED if vram_util_pct is not None else ProvenanceTag.UNAVAILABLE,
                gpu_labels,
            )
            _add_sample(
                "gpu_power_watts",
                power_w,
                "W",
                "nvml",
                ProvenanceTag.MEASURED if power_w is not None else ProvenanceTag.UNAVAILABLE,
                gpu_labels,
            )
            _add_sample(
                "gpu_temperature_c",
                float(temp_c) if temp_c is not None else None,
                "C",
                "nvml",
                ProvenanceTag.MEASURED if temp_c is not None else ProvenanceTag.UNAVAILABLE,
                gpu_labels,
            )
            _add_sample(
                "gpu_clock_sm_mhz",
                float(sm_clock_mhz) if sm_clock_mhz is not None else None,
                "MHz",
                "nvml",
                ProvenanceTag.MEASURED if sm_clock_mhz is not None else ProvenanceTag.UNAVAILABLE,
                gpu_labels,
            )
            _add_sample(
                "gpu_clock_mem_mhz",
                float(mem_clock_mhz) if mem_clock_mhz is not None else None,
                "MHz",
                "nvml",
                ProvenanceTag.MEASURED if mem_clock_mhz is not None else ProvenanceTag.UNAVAILABLE,
                gpu_labels,
            )
            # DCGM DRAM_ACTIVE is corroborating activity ratio, NOT achieved bandwidth in GB/s.
            _add_sample(
                "gpu_dcgm_dram_active_ratio",
                float(dram_active) if dram_active is not None else None,
                "ratio",
                "dcgm",
                ProvenanceTag.MEASURED if dram_active is not None else ProvenanceTag.UNAVAILABLE,
                {**gpu_labels, "semantics": "corroborating_activity_not_gbps"},
            )
            # Achieved DRAM bandwidth requires validated profiler counters; never fabricated.
            _add_sample(
                "dram_bandwidth_achieved_gbps",
                None,
                "GB/s",
                "hardware_profiler",
                ProvenanceTag.UNAVAILABLE,
                {**gpu_labels, "reason": "profiler_counters_not_attached"},
            )

            discovered_fields: dict[str, Any] = {
                "collector_host_id": host_id,
                "gpu_index": self._gpu_index,
                "gpu_uuid": gpu_uuid,
                "compute_capability": compute_cap,
                "vram_total_bytes": vram_total,
                "vram_used_bytes": vram_used,
                "pcie_link_gen": pcie_gen,
                "pcie_link_width": pcie_width,
                "clock_throttle_reasons_bitmask": throttle_reasons,
                "cpu_model": cpu_model,
                "system_ram_total_bytes": ram_total,
                "nvml_available": True,
                "dcgm_available": dcgm_ok,
            }

            # Enforce disjoint discovered vs. theoretical keys by removing duplicates from theo.
            clean_theo = {k: v for k, v in theo.items() if k not in discovered_fields}
            if len(clean_theo) != len(theo):
                warnings.append(
                    "Overlapping keys removed from theoretical_fields_json to keep discovered "
                    "measurements and theoretical specs strictly separate."
                )

            profile = HardwareProfileCreate(
                gpu_model=gpu_model,
                gpu_architecture=gpu_arch,
                gpu_uuid=gpu_uuid,
                compute_capability=compute_cap,
                memory_type=clean_theo.get("memory_type"),
                memory_capacity_gb=vram_capacity_gb,
                peak_memory_bandwidth_gbps=clean_theo.get("peak_memory_bandwidth_gbps"),
                peak_compute_tflops=clean_theo.get("peak_compute_tflops"),
                precision_support=clean_theo.get("precision_support"),
                hardware_spec_source=hardware_spec_source,
                hardware_spec_provenance=(
                    ProvenanceTag.THEORETICAL if clean_theo else ProvenanceTag.UNAVAILABLE
                ),
                discovered_fields_json=discovered_fields,
                theoretical_fields_json=clean_theo or None,
            )

            return HardwareDiscoveryResult(
                profile=profile,
                collector_host_id=host_id,
                gpu_available=True,
                nvml_available=True,
                dcgm_available=dcgm_ok,
                cpu_model=cpu_model,
                system_ram_total_bytes=ram_total,
                system_ram_used_bytes=ram_used,
                gpu_process_pids=process_pids,
                warnings=warnings,
                errors=errors,
                samples=samples,
            )
        finally:
            self._nvml_shutdown()
