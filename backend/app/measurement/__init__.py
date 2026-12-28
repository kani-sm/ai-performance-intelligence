"""Measurement Engine package (facts, adapters, discovery, runner, telemetry, statistics).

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
from app.measurement.runner import (
    BenchmarkRunConfig,
    BenchmarkRunner,
    BenchmarkRunResult,
    RequestExecutor,
    RequestInvocation,
    RequestObservation,
    RequestRecord,
    build_prompt_with_cache_control,
    default_environment_snapshot,
)
from app.measurement.sampler import TelemetrySampler
from app.measurement.statistics import (
    DEFAULT_HIGH_VARIANCE_CV_THRESHOLD,
    MIN_REPETITIONS_INITIAL,
    BenchmarkStatisticsSummary,
    DistributionSummary,
    RepetitionGroupSummary,
    percentile,
    statistics_to_metric_samples,
    summarize_distribution,
    summarize_repetition_group,
    validate_finite_values,
)

__all__ = [
    "BenchmarkRunConfig",
    "BenchmarkRunResult",
    "BenchmarkRunner",
    "BenchmarkStatisticsSummary",
    "CoLocationVerification",
    "DCGMProvider",
    "DEFAULT_HIGH_VARIANCE_CV_THRESHOLD",
    "DistributionSummary",
    "HardwareDiscoveryCollector",
    "HardwareDiscoveryResult",
    "MIN_REPETITIONS_INITIAL",
    "MetricAvailabilityEntry",
    "MetricAvailabilityReport",
    "ModelSpecDiscoveryResult",
    "OpenAICompatibleAdapter",
    "RawPrometheusMetric",
    "RepetitionGroupSummary",
    "RequestExecutor",
    "RequestInvocation",
    "RequestObservation",
    "RequestRecord",
    "RequestTiming",
    "ServerVersionInfo",
    "SyntheticAdapter",
    "TelemetrySampler",
    "VLLMAdapter",
    "WorkloadAdapter",
    "WorkloadConfig",
    "WorkloadExecutionResult",
    "build_metric_availability_report",
    "build_prompt_with_cache_control",
    "default_environment_snapshot",
    "discover_model_spec",
    "discover_model_spec_from_files",
    "get_collector_host_identity",
    "map_vllm_metrics",
    "parse_prometheus_text",
    "percentile",
    "persist_hardware_profile",
    "persist_metric_samples",
    "persist_model_spec",
    "statistics_to_metric_samples",
    "summarize_distribution",
    "summarize_repetition_group",
    "verify_gpu_colocation",
    "validate_finite_values",
]
