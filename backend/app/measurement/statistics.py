"""Descriptive statistics and independent-repetition analysis for benchmarks.

Rules (AGENTS.md Section 10):
- Reject or flag NaN and Inf values; never silently coerce them to zeros.
- Missing metrics are persisted as ``UNAVAILABLE`` with ``value=None``.
- Initial configuration comparisons require at least 3 independent repetitions.
- Never treat individual requests within a single trial as independent repetitions.
"""

import math
import statistics
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import ProvenanceTag
from app.data.schemas import MetricSampleCreate

MIN_REPETITIONS_INITIAL = 3
DEFAULT_HIGH_VARIANCE_CV_THRESHOLD = 0.15

# Two-sided 95% Student's t critical values by degrees of freedom (df = n - 1).
_T95_CRITICAL: dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    11: 2.200985,
    12: 2.178813,
    13: 2.160369,
    14: 2.144787,
    15: 2.131450,
    16: 2.119905,
    17: 2.109816,
    18: 2.100922,
    19: 2.093024,
    20: 2.085963,
    21: 2.079614,
    22: 2.073873,
    23: 2.068658,
    24: 2.063899,
    25: 2.059539,
    26: 2.055529,
    27: 2.051831,
    28: 2.048407,
    29: 2.045230,
    30: 2.042272,
}
_Z95 = 1.959964


def _t95_for_n(n: int) -> float:
    df = n - 1
    if df in _T95_CRITICAL:
        return _T95_CRITICAL[df]
    return _Z95


def validate_finite_values(
    values: Sequence[float | None],
    *,
    strict: bool = False,
) -> tuple[list[float], int]:
    """Filter valid finite floats and count invalid (NaN/Inf) entries.

    When ``strict=True``, raises ``ValueError`` if any NaN or Inf is encountered.
    ``None`` entries represent unavailable measurements and are skipped cleanly
    without incrementing ``invalid_count``.
    """
    valid: list[float] = []
    invalid_count = 0
    for val in values:
        if val is None:
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            invalid_count += 1
            if strict:
                raise ValueError(f"Non-numeric value encountered: {val!r}")
            continue
        fval = float(val)
        if not math.isfinite(fval):
            invalid_count += 1
            if strict:
                raise ValueError(f"Non-finite value encountered: {fval!r}")
            continue
        valid.append(fval)
    return valid, invalid_count


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute percentile (0..100) using linear interpolation (NIST/NumPy default)."""
    if not (0.0 <= pct <= 100.0):
        raise ValueError(f"pct must be in [0, 100], got {pct}")
    valid, invalid_count = validate_finite_values(values, strict=True)
    if invalid_count or not valid:
        raise ValueError("percentile requires at least one finite numeric value")
    ordered = sorted(valid)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    k = (n - 1) * (pct / 100.0)
    low = math.floor(k)
    high = math.ceil(k)
    if low == high:
        return ordered[int(k)]
    return ordered[low] + (k - low) * (ordered[high] - ordered[low])


class DistributionSummary(BaseModel):
    """Descriptive statistics and 95% confidence interval for a numeric sample."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(ge=0)
    invalid_count: int = Field(ge=0, default=0)
    mean: float | None = None
    median: float | None = None
    std_dev: float | None = None
    min: float | None = None
    max: float | None = None
    p50: float | None = None
    p95: float | None = None
    p99: float | None = None
    ci95_low: float | None = None
    ci95_high: float | None = None
    provenance: ProvenanceTag = ProvenanceTag.UNAVAILABLE


def summarize_distribution(
    values: Sequence[float | None],
    *,
    provenance: ProvenanceTag = ProvenanceTag.MEASURED,
    strict: bool = False,
) -> DistributionSummary:
    """Compute central tendency, dispersion, percentiles, and 95% CI."""
    valid, invalid_count = validate_finite_values(values, strict=strict)
    if not valid:
        return DistributionSummary(
            count=0,
            invalid_count=invalid_count,
            provenance=ProvenanceTag.UNAVAILABLE,
        )

    n = len(valid)
    mean_val = statistics.fmean(valid)
    median_val = statistics.median(valid)
    std_val = statistics.stdev(valid) if n >= 2 else None
    ci_low: float | None = None
    ci_high: float | None = None
    if std_val is not None:
        margin = _t95_for_n(n) * (std_val / math.sqrt(n))
        ci_low = round(mean_val - margin, 6)
        ci_high = round(mean_val + margin, 6)

    return DistributionSummary(
        count=n,
        invalid_count=invalid_count,
        mean=round(mean_val, 6),
        median=round(float(median_val), 6),
        std_dev=round(std_val, 6) if std_val is not None else None,
        min=round(min(valid), 6),
        max=round(max(valid), 6),
        p50=round(percentile(valid, 50.0), 6),
        p95=round(percentile(valid, 95.0), 6),
        p99=round(percentile(valid, 99.0), 6),
        ci95_low=ci_low,
        ci95_high=ci_high,
        provenance=provenance,
    )


class BenchmarkStatisticsSummary(BaseModel):
    """Aggregate statistics computed strictly over non-warmup measured requests."""

    model_config = ConfigDict(extra="forbid")

    benchmark_id: str
    provenance: ProvenanceTag
    duration_s: float = Field(ge=0.0)
    total_scheduled_requests: int = Field(ge=0)
    accepted_requests: int = Field(ge=0)
    completed_requests: int = Field(ge=0)
    failed_requests: int = Field(ge=0)
    dropped_requests: int = Field(ge=0)
    requests_per_sec: float | None = None
    accepted_requests_per_sec: float | None = None
    input_tokens_per_sec: float | None = None
    output_tokens_per_sec: float | None = None
    error_rate: float | None = None
    dropped_rate: float | None = None
    ttft_ms: DistributionSummary
    tpot_ms: DistributionSummary
    e2e_latency_ms: DistributionSummary
    client_queue_delay_ms: DistributionSummary
    server_queue_delay_ms: DistributionSummary
    warnings: list[str] = Field(default_factory=list)


class RepetitionGroupSummary(BaseModel):
    """Across-run summary treating each BenchmarkRun (not each request) as one observation."""

    model_config = ConfigDict(extra="forbid")

    repetition_group_id: str
    metric_name: str
    unit: str
    repetition_count: int = Field(ge=0)
    minimum_required: int = MIN_REPETITIONS_INITIAL
    meets_minimum: bool
    high_variance: bool
    cv_threshold: float
    coefficient_of_variation: float | None = None
    status: Literal[
        "INSUFFICIENT_REPETITIONS",
        "INCONCLUSIVE_HIGH_VARIANCE",
        "READY_FOR_COMPARISON",
    ]
    across_run_stats: DistributionSummary
    notes: list[str] = Field(default_factory=list)


def summarize_repetition_group(
    *,
    repetition_group_id: str,
    metric_name: str,
    unit: str,
    run_values: Sequence[float | None],
    provenance: ProvenanceTag = ProvenanceTag.MEASURED,
    minimum_required: int = MIN_REPETITIONS_INITIAL,
    cv_threshold: float = DEFAULT_HIGH_VARIANCE_CV_THRESHOLD,
) -> RepetitionGroupSummary:
    """Evaluate dispersion and sufficiency across independent benchmark repetitions."""
    stats = summarize_distribution(run_values, provenance=provenance)
    notes: list[str] = [
        "Individual requests from one trial are never treated as independent repetitions."
    ]
    meets_minimum = stats.count >= minimum_required

    cv: float | None = None
    high_variance = False
    if stats.std_dev is not None and stats.mean is not None and stats.mean != 0.0:
        cv = abs(stats.std_dev / stats.mean)
        high_variance = cv > cv_threshold

    if not meets_minimum:
        status: Literal[
            "INSUFFICIENT_REPETITIONS",
            "INCONCLUSIVE_HIGH_VARIANCE",
            "READY_FOR_COMPARISON",
        ] = "INSUFFICIENT_REPETITIONS"
        notes.append(
            f"Only {stats.count} independent repetitions recorded; at least "
            f"{minimum_required} are required for initial comparisons."
        )
    elif high_variance:
        status = "INCONCLUSIVE_HIGH_VARIANCE"
        notes.append(
            f"High variance detected (CV={cv:.3f} > {cv_threshold:.3f}). Increase independent "
            "repetitions before asserting statistical significance."
        )
    else:
        status = "READY_FOR_COMPARISON"
        notes.append(
            "Meets initial minimum repetition count, but three repetitions do not automatically "
            "prove statistical significance."
        )

    return RepetitionGroupSummary(
        repetition_group_id=repetition_group_id,
        metric_name=metric_name,
        unit=unit,
        repetition_count=stats.count,
        minimum_required=minimum_required,
        meets_minimum=meets_minimum,
        high_variance=high_variance,
        cv_threshold=cv_threshold,
        coefficient_of_variation=round(cv, 6) if cv is not None else None,
        status=status,
        across_run_stats=stats,
        notes=notes,
    )


def statistics_to_metric_samples(
    summary: BenchmarkStatisticsSummary,
    *,
    source: str,
    timestamp: datetime,
    labels: dict[str, Any] | None = None,
) -> list[MetricSampleCreate]:
    """Convert aggregate statistics into canonical MetricSampleCreate records.

    Missing values are emitted explicitly with ``provenance=UNAVAILABLE`` and ``value=None``.
    """
    base_labels = dict(labels or {})
    samples: list[MetricSampleCreate] = []

    def _emit(
        name: str,
        value: float | None,
        unit: str,
        provenance: ProvenanceTag,
        extra_labels: dict[str, Any] | None = None,
    ) -> None:
        merged = {**base_labels, **(extra_labels or {})} or None
        if value is None or not math.isfinite(value):
            samples.append(
                MetricSampleCreate(
                    benchmark_id=summary.benchmark_id,
                    metric_name=name,
                    value=None,
                    unit=unit,
                    timestamp=timestamp,
                    source=source,
                    provenance=ProvenanceTag.UNAVAILABLE,
                    labels_json=merged,
                )
            )
            return
        samples.append(
            MetricSampleCreate(
                benchmark_id=summary.benchmark_id,
                metric_name=name,
                value=round(value, 6),
                unit=unit,
                timestamp=timestamp,
                source=source,
                provenance=provenance,
                labels_json=merged,
            )
        )

    _emit("requests_per_sec", summary.requests_per_sec, "req/s", summary.provenance)
    _emit(
        "accepted_requests_per_sec",
        summary.accepted_requests_per_sec,
        "req/s",
        summary.provenance,
    )
    _emit("input_tokens_per_sec", summary.input_tokens_per_sec, "tokens/s", summary.provenance)
    _emit("output_tokens_per_sec", summary.output_tokens_per_sec, "tokens/s", summary.provenance)
    _emit("error_rate", summary.error_rate, "ratio", summary.provenance)
    _emit("dropped_rate", summary.dropped_rate, "ratio", summary.provenance)

    dist_specs: tuple[tuple[str, DistributionSummary, str], ...] = (
        ("ttft_ms", summary.ttft_ms, "ms"),
        ("tpot_ms", summary.tpot_ms, "ms"),
        ("e2e_latency_ms", summary.e2e_latency_ms, "ms"),
        ("client_queue_delay_ms", summary.client_queue_delay_ms, "ms"),
        ("server_queue_delay_ms", summary.server_queue_delay_ms, "ms"),
    )
    for prefix, dist, unit in dist_specs:
        meta = {"invalid_count": dist.invalid_count} if dist.invalid_count else None
        _emit(f"{prefix}.mean", dist.mean, unit, dist.provenance, meta)
        _emit(f"{prefix}.median", dist.median, unit, dist.provenance, meta)
        _emit(f"{prefix}.std_dev", dist.std_dev, unit, dist.provenance, meta)
        _emit(f"{prefix}.p50", dist.p50, unit, dist.provenance, meta)
        _emit(f"{prefix}.p95", dist.p95, unit, dist.provenance, meta)
        _emit(f"{prefix}.p99", dist.p99, unit, dist.provenance, meta)
        _emit(f"{prefix}.ci95_low", dist.ci95_low, unit, dist.provenance, meta)
        _emit(f"{prefix}.ci95_high", dist.ci95_high, unit, dist.provenance, meta)

    return samples
