"""Tests for hardware discovery, DCGM semantics, co-location, and ModelSpec discovery."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.core.enums import ProvenanceTag
from app.measurement import (
    HardwareDiscoveryCollector,
    discover_model_spec,
    verify_gpu_colocation,
)


class _FakeNVML:
    NVML_TEMPERATURE_GPU = 0
    NVML_CLOCK_SM = 1
    NVML_CLOCK_MEM = 2

    def nvmlInit(self) -> None:
        pass

    def nvmlShutdown(self) -> None:
        pass

    def nvmlDeviceGetCount(self) -> int:
        return 1

    def nvmlDeviceGetHandleByIndex(self, _index: int) -> object:
        return object()

    def nvmlDeviceGetName(self, _handle: object) -> bytes:
        return b"NVIDIA Example GPU"

    def nvmlDeviceGetUUID(self, _handle: object) -> bytes:
        return b"GPU-00000000-1111-2222-3333-444444444444"

    def nvmlDeviceGetCudaComputeCapability(self, _handle: object) -> tuple[int, int]:
        return (8, 9)

    def nvmlDeviceGetMemoryInfo(self, _handle: object) -> SimpleNamespace:
        return SimpleNamespace(total=24 * 1024**3, used=8 * 1024**3)

    def nvmlDeviceGetUtilizationRates(self, _handle: object) -> SimpleNamespace:
        return SimpleNamespace(gpu=72, memory=45)

    def nvmlDeviceGetPowerUsage(self, _handle: object) -> int:
        return 215000  # mW -> 215.0 W

    def nvmlDeviceGetTemperature(self, _handle: object, _sensor: int) -> int:
        return 64

    def nvmlDeviceGetClockInfo(self, _handle: object, clock_type: int) -> int:
        return 2400 if clock_type == self.NVML_CLOCK_SM else 10501

    def nvmlDeviceGetCurrentClocksThrottleReasons(self, _handle: object) -> int:
        return 0

    def nvmlDeviceGetCurrPcieLinkGeneration(self, _handle: object) -> int:
        return 4

    def nvmlDeviceGetCurrPcieLinkWidth(self, _handle: object) -> int:
        return 16

    def nvmlDeviceGetComputeRunningProcesses(self, _handle: object) -> list[SimpleNamespace]:
        return [SimpleNamespace(pid=4242)]


class _FakeDCGM:
    def read_dram_active(self, _gpu_index: int) -> float:
        return 0.61


def test_cpu_only_fallback_when_nvml_and_dcgm_missing() -> None:
    collector = HardwareDiscoveryCollector(load_system_modules=False)
    result = collector.discover(
        benchmark_id="bench-cpu-1",
        attach_gpu_telemetry=True,
    )

    assert result.gpu_available is False
    assert result.nvml_available is False
    assert result.dcgm_available is False
    assert result.profile is not None
    assert result.profile.hardware_spec_provenance == ProvenanceTag.UNAVAILABLE
    assert any("pynvml" in w for w in result.warnings)
    assert any("DCGM" in w for w in result.warnings)

    sample_map = {s.metric_name: s for s in result.samples}
    assert sample_map["gpu_sm_utilization_pct"].provenance == ProvenanceTag.UNAVAILABLE
    assert sample_map["gpu_sm_utilization_pct"].value is None
    assert sample_map["gpu_dcgm_dram_active_ratio"].provenance == ProvenanceTag.UNAVAILABLE
    assert sample_map["dram_bandwidth_achieved_gbps"].provenance == ProvenanceTag.UNAVAILABLE


def test_gpu_discovery_separates_memory_semantics_and_provenance() -> None:
    collector = HardwareDiscoveryCollector(
        nvml_module=_FakeNVML(),
        dcgm_provider=_FakeDCGM(),
        load_system_modules=False,
    )
    result = collector.discover(
        benchmark_id="bench-gpu-1",
        theoretical_specs={
            "memory_type": "GDDR6X",
            "peak_memory_bandwidth_gbps": 1008.0,
            "peak_compute_tflops": 82.6,
            "gpu_uuid": "should-be-stripped-as-overlap",
        },
        hardware_spec_source="vendor_datasheet_fixture",
        attach_gpu_telemetry=True,
    )

    assert result.gpu_available is True
    assert result.nvml_available is True
    assert result.dcgm_available is True
    assert result.gpu_process_pids == [4242]
    assert result.profile is not None
    assert result.profile.gpu_uuid == "GPU-00000000-1111-2222-3333-444444444444"
    assert result.profile.compute_capability == "8.9"
    assert result.profile.peak_memory_bandwidth_gbps == 1008.0
    assert result.profile.hardware_spec_provenance == ProvenanceTag.THEORETICAL
    assert "gpu_uuid" not in (result.profile.theoretical_fields_json or {})
    assert any("Overlapping keys removed" in w for w in result.warnings)

    sample_map = {s.metric_name: s for s in result.samples}
    # Separate concepts preserved with exact units & provenance.
    assert sample_map["gpu_sm_utilization_pct"].value == 72.0
    assert sample_map["gpu_nvml_memory_controller_utilization_pct"].value == 45.0
    assert sample_map["gpu_nvml_memory_controller_utilization_pct"].unit == "%"
    assert sample_map["gpu_dcgm_dram_active_ratio"].value == 0.61
    assert sample_map["gpu_dcgm_dram_active_ratio"].unit == "ratio"
    assert sample_map["gpu_vram_used_bytes"].unit == "bytes"
    assert sample_map["gpu_power_watts"].value == 215.0
    # Achieved DRAM bandwidth stays UNAVAILABLE without validated profiler counters.
    assert sample_map["dram_bandwidth_achieved_gbps"].provenance == ProvenanceTag.UNAVAILABLE
    assert sample_map["dram_bandwidth_achieved_gbps"].value is None


def test_colocation_warns_on_localhost_and_requires_explicit_confirmation() -> None:
    unconfirmed = verify_gpu_colocation(
        endpoint_url="http://127.0.0.1:8000",
        explicit_colocation_confirmed=False,
        gpu_uuid="GPU-123",
        target_pid=4242,
        gpu_process_pids=[4242],
    )
    assert unconfirmed.is_localhost_url is True
    assert unconfirmed.attach_gpu_telemetry is False
    assert unconfirmed.association_status == "UNAVAILABLE"
    assert unconfirmed.provenance == ProvenanceTag.UNAVAILABLE
    assert any("SSH tunnels" in w for w in unconfirmed.warnings)
    assert any("Explicit co-location confirmation" in w for w in unconfirmed.warnings)


def test_colocation_remote_and_unmatched_pid_stay_unavailable() -> None:
    remote_no_pid = verify_gpu_colocation(
        endpoint_url="http://remote-gpu.example.com:8000",
        explicit_colocation_confirmed=True,
        gpu_uuid="GPU-local-laptop",
        target_pid=9999,
        gpu_process_pids=[1234],
    )
    assert remote_no_pid.attach_gpu_telemetry is False
    assert remote_no_pid.association_status == "UNAVAILABLE"
    assert remote_no_pid.process_gpu_associated is False
    assert any("could not be verified" in w for w in remote_no_pid.warnings)


def test_colocation_verified_when_confirmed_and_pid_on_gpu() -> None:
    verified = verify_gpu_colocation(
        endpoint_url="http://127.0.0.1:8000",
        explicit_colocation_confirmed=True,
        gpu_uuid="GPU-123",
        target_pid=4242,
        gpu_process_pids=[4242],
    )
    assert verified.attach_gpu_telemetry is True
    assert verified.association_status == "VERIFIED"
    assert verified.process_gpu_associated is True
    assert verified.provenance == ProvenanceTag.MEASURED
    # Still warns that loopback URL alone does not prove co-location.
    assert any("SSH tunnels" in w for w in verified.warnings)


def test_colocation_allowed_target_pids_rejects_unmanaged_gpu_pid() -> None:
    rejected = verify_gpu_colocation(
        endpoint_url="http://127.0.0.1:8000",
        explicit_colocation_confirmed=True,
        gpu_uuid="GPU-123",
        target_pid=9999,
        gpu_process_pids=[9999],
        allowed_target_pids={1001, 1002},
    )
    assert rejected.attach_gpu_telemetry is False
    assert rejected.association_status == "UNAVAILABLE"
    assert rejected.process_gpu_associated is False
    assert rejected.provenance == ProvenanceTag.UNAVAILABLE
    assert any("managed process tree" in w for w in rejected.warnings)

    accepted_child = verify_gpu_colocation(
        endpoint_url="http://127.0.0.1:8000",
        explicit_colocation_confirmed=True,
        gpu_uuid="GPU-123",
        target_pid=1002,
        gpu_process_pids=[1002],
        allowed_target_pids={1001, 1002},
    )
    assert accepted_child.attach_gpu_telemetry is True
    assert accepted_child.association_status == "VERIFIED"
    assert accepted_child.provenance == ProvenanceTag.MEASURED


def test_model_spec_discovery_tracks_sources_and_never_invents_fields() -> None:
    result = discover_model_spec(
        "example/llama-like",
        model_config={
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336,
            "vocab_size": 128256,
            "torch_dtype": "bfloat16",
            "_commit_hash": "abc123",
        },
        tokenizer_metadata={"_commit_hash": "tok456"},
        manual_overrides={"kv_dtype": "fp8"},
    )

    spec = result.model_spec
    assert spec.num_layers == 32
    assert spec.num_kv_heads == 8
    assert spec.head_dim is None  # Never invented even though 4096 / 32 = 128!
    assert spec.kv_dtype == "fp8"
    assert "kv_dtype" in result.manual_fields
    assert "num_layers" in result.discovered_fields
    assert "head_dim" in result.unavailable_fields
    assert any("head_dim" in w for w in result.warnings)

    with pytest.raises(ValidationError, match="num_kv_heads"):
        discover_model_spec(
            "example/invalid",
            model_config={"num_attention_heads": 32, "num_key_value_heads": 5},
        )
