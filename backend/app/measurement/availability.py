"""Metric availability report builder summarizing factual signal coverage."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime

from app.core.enums import ProvenanceTag
from app.data.schemas import MetricSampleCreate
from app.measurement.contracts import MetricAvailabilityEntry, MetricAvailabilityReport

_SEMANTIC_LIMITATIONS: dict[str, str] = {
    "gpu_nvml_memory_controller_utilization_pct": (
        "NVML memory-controller utilization is activity %, NOT achieved DRAM bandwidth in GB/s."
    ),
    "gpu_dcgm_dram_active_ratio": (
        "DCGM DRAM_ACTIVE is a corroborating cycle-activity ratio, NOT achieved GB/s."
    ),
    "dram_bandwidth_achieved_gbps": (
        "Requires validated hardware profiler counters; marked UNAVAILABLE otherwise."
    ),
    "gpu_vram_utilization_pct": ("Measures VRAM capacity allocation only, NOT memory bandwidth."),
}


def build_metric_availability_report(
    *,
    benchmark_id: str,
    samples: Sequence[MetricSampleCreate],
    sampling_interval_ms: int | None = 500,
    collection_errors: Sequence[str] = (),
    warnings: Sequence[str] = (),
) -> MetricAvailabilityReport:
    """Summarize availability, source, unit, provenance, errors, and caveats per metric."""
    grouped: dict[tuple[str, str, str], list[MetricSampleCreate]] = defaultdict(list)
    for sample in samples:
        grouped[(sample.metric_name, sample.source, sample.unit)].append(sample)

    entries: list[MetricAvailabilityEntry] = []
    for (metric_name, source, unit), group in sorted(grouped.items()):
        available_samples = [s for s in group if s.provenance != ProvenanceTag.UNAVAILABLE]
        is_available = len(available_samples) > 0
        # Choose dominant provenance honestly (never promote UNAVAILABLE to MEASURED).
        provenance = available_samples[0].provenance if is_available else ProvenanceTag.UNAVAILABLE

        limitations: list[str] = []
        if metric_name in _SEMANTIC_LIMITATIONS:
            limitations.append(_SEMANTIC_LIMITATIONS[metric_name])
        if provenance == ProvenanceTag.SIMULATED:
            limitations.append("SIMULATED observation; not measured on physical GPU hardware.")
        if not is_available:
            limitations.append("Signal was unavailable during collection.")

        matching_errors = [
            err
            for err in collection_errors
            if metric_name.lower() in err.lower() or source.lower() in err.lower()
        ]

        entries.append(
            MetricAvailabilityEntry(
                metric_name=metric_name,
                available=is_available,
                source=source,
                unit=unit,
                sampling_interval_ms=sampling_interval_ms,
                provenance=provenance,
                sample_count=len(group),
                collection_errors=matching_errors,
                limitations=limitations,
            )
        )

    return MetricAvailabilityReport(
        benchmark_id=benchmark_id,
        generated_at=datetime.now(UTC),
        sampling_interval_ms=sampling_interval_ms,
        metrics=entries,
        warnings=list(warnings),
    )
