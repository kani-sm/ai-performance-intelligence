"""Measurement Engine package (facts, adapters, discovery, and telemetry sampling).

This package collects and persists factual observations only. It never diagnoses
bottlenecks or recommends configuration changes.
"""

from app.measurement.adapters import (
    OpenAICompatibleAdapter,
    SyntheticAdapter,
    VLLMAdapter,
    WorkloadAdapter,
)
from app.measurement.availability import build_metric_availability_report
from app.measurement.colocation import verify_gpu_colocation
from app.measurement.contracts import (
    CoLocationVerification,
    HardwareDiscoveryResult,
    MetricAvailabilityEntry,
    MetricAvailabilityReport,
    ModelSpecDiscoveryResult,
    RawPrometheusMetric,
    RequestTiming,
    ServerVersionInfo,
    WorkloadConfig,
    WorkloadExecutionResult,
)
from app.measurement.hardware_discovery import (
    DCGMProvider,
    HardwareDiscoveryCollector,
    get_collector_host_identity,
)
from app.measurement.model_spec_discovery import (
    discover_model_spec,
    discover_model_spec_from_files,
)
from app.measurement.persistence import (
    persist_hardware_profile,
    persist_metric_samples,
    persist_model_spec,
)
from app.measurement.prometheus import map_vllm_metrics, parse_prometheus_text
from app.measurement.sampler import TelemetrySampler

__all__ = [
    "CoLocationVerification",
    "DCGMProvider",
    "HardwareDiscoveryCollector",
    "HardwareDiscoveryResult",
    "MetricAvailabilityEntry",
    "MetricAvailabilityReport",
    "ModelSpecDiscoveryResult",
    "OpenAICompatibleAdapter",
    "RawPrometheusMetric",
    "RequestTiming",
    "ServerVersionInfo",
    "SyntheticAdapter",
    "TelemetrySampler",
    "VLLMAdapter",
    "WorkloadAdapter",
    "WorkloadConfig",
    "WorkloadExecutionResult",
    "build_metric_availability_report",
    "discover_model_spec",
    "discover_model_spec_from_files",
    "get_collector_host_identity",
    "map_vllm_metrics",
    "parse_prometheus_text",
    "persist_hardware_profile",
    "persist_metric_samples",
    "persist_model_spec",
    "verify_gpu_colocation",
]
