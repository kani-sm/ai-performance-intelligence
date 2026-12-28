"""Independent trial-level statistical comparison for baseline vs. candidate experiments.

Boundary rule: consumes ONLY persisted BenchmarkRun and MetricSample records from the DB.
Never imports ``app.measurement`` collectors, adapters, or runners.

Statistical honesty rules (AGENTS.md Sections 4, 5, 10):
- Compare independent trial runs (one scalar summary per trial), never treating individual
  requests inside a single trial as independent experiment repetitions.
- Require >= 3 independent repetitions per side for initial significance claims.
- Flag noisy/high-variance comparisons (CV > 0.15 or overlapping 95% CIs) as inconclusive.
- Never substitute NVML memory-controller utilization for achieved DRAM bandwidth.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from app.core.enums import ProvenanceTag
from app.data.models import BenchmarkRun, MetricSample

MIN_INDEPENDENT_REPETITIONS = 3
DEFAULT_NOISY_CV_THRESHOLD = 0.15

# Two-sided 95% Student's t critical values by df = n - 1.
_T95_TABLE: dict[int, float] = {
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
    15: 2.131450,
    20: 2.085963,
    30: 2.042272,
}
_Z95 = 1.959964

DirectionPreference = Literal["lower_is_better", "higher_is_better", "neutral"]


class MetricSpecDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canonical_key: str
    candidate_metric_names: tuple[str, ...]
    unit: str
    aggregation: Literal["mean", "max", "last"] = "mean"
    preference: DirectionPreference


COMPARED_METRICS: tuple[MetricSpecDef, ...] = (
    MetricSpecDef(
        canonical_key="ttft_ms",
        candidate_metric_names=("client_ttft_mean_ms", "ttft_mean_ms"),
        unit="ms",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="tpot_ms",
        candidate_metric_names=("client_tpot_mean_ms", "tpot_mean_ms"),
        unit="ms",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="e2e_latency_mean_s",
        candidate_metric_names=("request_latency_seconds.mean", "e2e_latency_mean_s"),
        unit="seconds",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="e2e_latency_p50_s",
        candidate_metric_names=("request_latency_seconds.p50", "e2e_latency_p50_s"),
        unit="seconds",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="e2e_latency_p95_s",
        candidate_metric_names=("request_latency_seconds.p95", "e2e_latency_p95_s"),
        unit="seconds",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="e2e_latency_p99_s",
        candidate_metric_names=("request_latency_seconds.p99", "e2e_latency_p99_s"),
        unit="seconds",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="requests_per_sec",
        candidate_metric_names=("requests_per_sec", "throughput_rps"),
        unit="requests/s",
        preference="higher_is_better",
    ),
    MetricSpecDef(
        canonical_key="output_tokens_per_sec",
        candidate_metric_names=("output_tokens_per_sec",),
        unit="tokens/s",
        preference="higher_is_better",
    ),
    MetricSpecDef(
        canonical_key="vram_used_mib",
        candidate_metric_names=("gpu_vram_used_mib", "vram_used_mib"),
        unit="MiB",
        aggregation="max",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="gpu_sm_utilization_pct",
        candidate_metric_names=("gpu_sm_utilization_pct",),
        unit="%",
        aggregation="mean",
        preference="neutral",
    ),
    MetricSpecDef(
        canonical_key="achieved_dram_bandwidth_gbps",
        # Explicitly exclude NVML memory-controller utilization and DCGM DRAM_ACTIVE.
        candidate_metric_names=("dram_bandwidth_achieved_gbps",),
        unit="GB/s",
        aggregation="mean",
        preference="neutral",
    ),
    MetricSpecDef(
        canonical_key="gpu_power_watts",
        candidate_metric_names=("gpu_power_watts",),
        unit="W",
        aggregation="mean",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="error_rate",
        candidate_metric_names=("error_rate",),
        unit="ratio",
        aggregation="mean",
        preference="lower_is_better",
    ),
)


def _t95(df: float) -> float:
    idf = int(round(df))
    if idf <= 0:
        return _Z95
    if idf in _T95_TABLE:
        return _T95_TABLE[idf]
    for k in sorted(_T95_TABLE.keys()):
        if idf < k:
            return _T95_TABLE[k]
    return _Z95


def _extract_trial_value(
    samples: Sequence[MetricSample], spec: MetricSpecDef
) -> tuple[float | None, str]:
    """Reduce one trial's matching MetricSamples to a single value + provenance."""
    for name in spec.candidate_metric_names:
        valid = [
            s
            for s in samples
            if s.metric_name == name
            and s.provenance != ProvenanceTag.UNAVAILABLE.value
            and s.value is not None
            and math.isfinite(s.value)
        ]
        if valid:
            vals = [float(s.value) for s in valid if s.value is not None]
            if spec.aggregation == "max":
                agg = max(vals)
            elif spec.aggregation == "last":
                ordered = sorted(valid, key=lambda s: (s.timestamp, s.id))
                agg = float(ordered[-1].value) if ordered[-1].value is not None else vals[-1]
            else:
                agg = statistics.fmean(vals)
            provs = {s.provenance for s in valid}
            if ProvenanceTag.SIMULATED.value in provs:
                prov = ProvenanceTag.SIMULATED.value
            elif ProvenanceTag.MEASURED.value in provs:
                prov = ProvenanceTag.MEASURED.value
            else:
                prov = next(iter(sorted(provs)))
            return agg, prov
    return None, ProvenanceTag.UNAVAILABLE.value


def _mean_ci95(values: Sequence[float]) -> tuple[float | None, float | None, list[float] | None]:
    n = len(values)
    if n == 0:
        return None, None, None
    mean = statistics.fmean(values)
    if n == 1:
        return mean, None, None
    std = statistics.stdev(values)
    half_width = _t95(n - 1) * (std / math.sqrt(n))
    return mean, std, [mean - half_width, mean + half_width]


def _welch_diff_ci95(base_vals: Sequence[float], cand_vals: Sequence[float]) -> list[float] | None:
    n1, n2 = len(base_vals), len(cand_vals)
    if n1 < 2 or n2 < 2:
        return None
    m1, m2 = statistics.fmean(base_vals), statistics.fmean(cand_vals)
    v1, v2 = statistics.variance(base_vals), statistics.variance(cand_vals)
    se_sq = (v1 / n1) + (v2 / n2)
    diff = m2 - m1
    if se_sq == 0.0:
        return [diff, diff]
    se = math.sqrt(se_sq)
    denom = ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)
    df = (se_sq**2) / denom if denom > 0 else float(min(n1, n2) - 1)
    hw = _t95(df) * se
    return [diff - hw, diff + hw]


def _ci_overlaps(ci_a: list[float] | None, ci_b: list[float] | None) -> bool | None:
    if ci_a is None or ci_b is None:
        return None
    return max(ci_a[0], ci_b[0]) <= min(ci_a[1], ci_b[1])


def _dominant_provenance(tags: Sequence[str]) -> str:
    tag_set = {t for t in tags if t != ProvenanceTag.UNAVAILABLE.value}
    if not tag_set:
        return ProvenanceTag.UNAVAILABLE.value
    if ProvenanceTag.SIMULATED.value in tag_set:
        return ProvenanceTag.SIMULATED.value
    if ProvenanceTag.MEASURED.value in tag_set:
        return ProvenanceTag.MEASURED.value
    return next(iter(sorted(tag_set)))


def compare_metric_distributions(
    spec: MetricSpecDef,
    baseline_values: Sequence[float],
    candidate_values: Sequence[float],
    baseline_provs: Sequence[str],
    candidate_provs: Sequence[str],
    *,
    noisy_cv_threshold: float = DEFAULT_NOISY_CV_THRESHOLD,
) -> dict[str, Any]:
    """Compare independent trial summaries for one metric with uncertainty reporting."""
    n_base = len(baseline_values)
    n_cand = len(candidate_values)
    prov = _dominant_provenance([*baseline_provs, *candidate_provs])

    if n_base == 0 or n_cand == 0:
        return {
            "metric": spec.canonical_key,
            "unit": spec.unit,
            "preference": spec.preference,
            "provenance": ProvenanceTag.UNAVAILABLE.value,
            "baseline_n": n_base,
            "candidate_n": n_cand,
            "baseline_mean": None if n_base == 0 else statistics.fmean(baseline_values),
            "candidate_mean": None if n_cand == 0 else statistics.fmean(candidate_values),
            "baseline_std": None,
            "candidate_std": None,
            "baseline_ci95": None,
            "candidate_ci95": None,
            "absolute_delta": None,
            "relative_delta_pct": None,
            "diff_ci95": None,
            "ci_overlaps": None,
            "baseline_cv": None,
            "candidate_cv": None,
            "statistically_significant": False,
            "noisy_or_inconclusive": True,
            "direction": "unavailable",
        }

    b_mean, b_std, b_ci = _mean_ci95(baseline_values)
    c_mean, c_std, c_ci = _mean_ci95(candidate_values)
    assert b_mean is not None and c_mean is not None

    abs_delta = c_mean - b_mean
    rel_delta_pct = (abs_delta / b_mean * 100.0) if b_mean != 0.0 else None
    diff_ci = _welch_diff_ci95(baseline_values, candidate_values)
    overlaps = _ci_overlaps(b_ci, c_ci)

    b_cv = (b_std / abs(b_mean)) if (b_std is not None and b_mean != 0.0) else None
    c_cv = (c_std / abs(c_mean)) if (c_std is not None and c_mean != 0.0) else None
    high_variance = (b_cv is not None and b_cv > noisy_cv_threshold) or (
        c_cv is not None and c_cv > noisy_cv_threshold
    )

    enough_reps = n_base >= MIN_INDEPENDENT_REPETITIONS and n_cand >= MIN_INDEPENDENT_REPETITIONS
    diff_excludes_zero = diff_ci is not None and (diff_ci[0] > 0.0 or diff_ci[1] < 0.0)
    stat_sig = bool(enough_reps and diff_excludes_zero and not high_variance)
    noisy_or_inconclusive = not stat_sig and (
        not enough_reps or high_variance or bool(overlaps) or diff_ci is None
    )

    if abs_delta == 0.0:
        direction = "neutral"
    elif spec.preference == "neutral":
        direction = "changed" if stat_sig else "inconclusive"
    elif not stat_sig:
        direction = "inconclusive"
    elif spec.preference == "lower_is_better":
        direction = "improved" if abs_delta < 0 else "regressed"
    else:
        direction = "improved" if abs_delta > 0 else "regressed"

    return {
        "metric": spec.canonical_key,
        "unit": spec.unit,
        "preference": spec.preference,
        "provenance": prov,
        "baseline_n": n_base,
        "candidate_n": n_cand,
        "baseline_mean": round(b_mean, 6),
        "candidate_mean": round(c_mean, 6),
        "baseline_std": round(b_std, 6) if b_std is not None else None,
        "candidate_std": round(c_std, 6) if c_std is not None else None,
        "baseline_ci95": [round(x, 6) for x in b_ci] if b_ci is not None else None,
        "candidate_ci95": [round(x, 6) for x in c_ci] if c_ci is not None else None,
        "absolute_delta": round(abs_delta, 6),
        "relative_delta_pct": round(rel_delta_pct, 4) if rel_delta_pct is not None else None,
        "diff_ci95": [round(x, 6) for x in diff_ci] if diff_ci is not None else None,
        "ci_overlaps": overlaps,
        "baseline_cv": round(b_cv, 6) if b_cv is not None else None,
        "candidate_cv": round(c_cv, 6) if c_cv is not None else None,
        "statistically_significant": stat_sig,
        "noisy_or_inconclusive": noisy_or_inconclusive,
        "direction": direction,
    }


def compare_benchmark_runs(
    session: Session,
    *,
    baseline_run_ids: Sequence[str],
    candidate_run_ids: Sequence[str],
    noisy_cv_threshold: float = DEFAULT_NOISY_CV_THRESHOLD,
) -> dict[str, Any]:
    """Compare independent baseline trial runs against candidate trial runs from SQLite."""
    if not baseline_run_ids or not candidate_run_ids:
        raise ValueError("Both baseline_run_ids and candidate_run_ids must be non-empty.")

    overlap = set(baseline_run_ids) & set(candidate_run_ids)
    if overlap:
        raise ValueError(
            f"Baseline and candidate run IDs must be disjoint (overlap: {sorted(overlap)})."
        )

    base_samples_by_run: dict[str, list[MetricSample]] = {}
    for rid in baseline_run_ids:
        if session.get(BenchmarkRun, rid) is None:
            raise ValueError(f"Baseline BenchmarkRun not found: {rid}")
        base_samples_by_run[rid] = session.query(MetricSample).filter_by(benchmark_id=rid).all()

    cand_samples_by_run: dict[str, list[MetricSample]] = {}
    for rid in candidate_run_ids:
        if session.get(BenchmarkRun, rid) is None:
            raise ValueError(f"Candidate BenchmarkRun not found: {rid}")
        cand_samples_by_run[rid] = session.query(MetricSample).filter_by(benchmark_id=rid).all()

    metrics_out: dict[str, dict[str, Any]] = {}
    all_provs: list[str] = []
    warnings: list[str] = []

    if len(baseline_run_ids) < MIN_INDEPENDENT_REPETITIONS or (
        len(candidate_run_ids) < MIN_INDEPENDENT_REPETITIONS
    ):
        warnings.append(
            f"Fewer than {MIN_INDEPENDENT_REPETITIONS} independent repetitions supplied "
            f"(baseline={len(baseline_run_ids)}, candidate={len(candidate_run_ids)}). "
            "Statistical significance cannot be claimed."
        )

    for spec in COMPARED_METRICS:
        b_vals: list[float] = []
        b_provs: list[str] = []
        for samples in base_samples_by_run.values():
            val, prov = _extract_trial_value(samples, spec)
            if val is not None:
                b_vals.append(val)
                b_provs.append(prov)
        c_vals: list[float] = []
        c_provs: list[str] = []
        for samples in cand_samples_by_run.values():
            val, prov = _extract_trial_value(samples, spec)
            if val is not None:
                c_vals.append(val)
                c_provs.append(prov)

        result = compare_metric_distributions(
            spec,
            b_vals,
            c_vals,
            b_provs,
            c_provs,
            noisy_cv_threshold=noisy_cv_threshold,
        )
        metrics_out[spec.canonical_key] = result
        all_provs.append(result["provenance"])

    primary_keys = (
        "output_tokens_per_sec",
        "requests_per_sec",
        "ttft_ms",
        "tpot_ms",
        "e2e_latency_mean_s",
    )
    primary_directions = [
        metrics_out[k]["direction"]
        for k in primary_keys
        if metrics_out[k]["direction"] != "unavailable"
    ]

    if "regressed" in primary_directions and "improved" not in primary_directions:
        perf_summary = "REGRESSED"
    elif "regressed" in primary_directions and "improved" in primary_directions:
        perf_summary = "MIXED_TRADEOFF"
    elif "improved" in primary_directions:
        perf_summary = "IMPROVED"
    elif primary_directions and all(d == "neutral" for d in primary_directions):
        perf_summary = "NEUTRAL"
    else:
        perf_summary = "INCONCLUSIVE"

    noisy_metrics = [
        k
        for k, v in metrics_out.items()
        if v["direction"] != "unavailable" and v["noisy_or_inconclusive"]
    ]
    if noisy_metrics:
        warnings.append(
            f"High variance, overlapping CIs, or insufficient repetitions on: "
            f"{', '.join(noisy_metrics)}."
        )

    return {
        "baseline_run_ids": list(baseline_run_ids),
        "candidate_run_ids": list(candidate_run_ids),
        "baseline_trial_count": len(baseline_run_ids),
        "candidate_trial_count": len(candidate_run_ids),
        "min_repetitions_met": (
            len(baseline_run_ids) >= MIN_INDEPENDENT_REPETITIONS
            and len(candidate_run_ids) >= MIN_INDEPENDENT_REPETITIONS
        ),
        "performance_summary": perf_summary,
        "provenance": _dominant_provenance(all_provs),
        "metrics": metrics_out,
        "warnings": warnings,
    }
