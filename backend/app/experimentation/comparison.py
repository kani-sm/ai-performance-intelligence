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
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from app.core.enums import ProvenanceTag
from app.data.models import BenchmarkRun, MetricSample

MIN_INDEPENDENT_REPETITIONS = 3
DEFAULT_NOISY_CV_THRESHOLD = 0.15
DEFAULT_ALIAS_REL_TOL = 1e-3  # 0.1% relative agreement across competing metric aliases
DEFAULT_ALIAS_ABS_TOL = 1e-6  # Absolute tolerance near zero (canonical units)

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


class MetricSourceSpec(BaseModel):
    """Expected metric identifier, accepted unit strings, and exact conversion scale."""

    model_config = ConfigDict(extra="forbid")

    metric_name: str
    expected_units: tuple[str, ...]
    scale_to_canonical: float = 1.0


class MetricSpecDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canonical_key: str
    candidate_metric_names: tuple[str, ...]
    candidate_sources: tuple[MetricSourceSpec, ...] = ()
    unit: str
    aggregation: Literal["mean", "max", "last"] = "mean"
    preference: DirectionPreference


COMPARED_METRICS: tuple[MetricSpecDef, ...] = (
    MetricSpecDef(
        canonical_key="ttft_ms",
        candidate_metric_names=("ttft_ms.mean", "client_ttft_mean_ms", "ttft_mean_ms"),
        candidate_sources=(
            MetricSourceSpec(metric_name="ttft_ms.mean", expected_units=("ms",)),
            MetricSourceSpec(metric_name="client_ttft_mean_ms", expected_units=("ms",)),
            MetricSourceSpec(metric_name="ttft_mean_ms", expected_units=("ms",)),
        ),
        unit="ms",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="tpot_ms",
        candidate_metric_names=("tpot_ms.mean", "client_tpot_mean_ms", "tpot_mean_ms"),
        candidate_sources=(
            MetricSourceSpec(metric_name="tpot_ms.mean", expected_units=("ms",)),
            MetricSourceSpec(metric_name="client_tpot_mean_ms", expected_units=("ms",)),
            MetricSourceSpec(metric_name="tpot_mean_ms", expected_units=("ms",)),
        ),
        unit="ms",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="e2e_latency_mean_s",
        candidate_metric_names=(
            "e2e_latency_ms.mean",
            "request_latency_seconds.mean",
            "e2e_latency_mean_s",
        ),
        candidate_sources=(
            MetricSourceSpec(
                metric_name="e2e_latency_ms.mean",
                expected_units=("ms",),
                scale_to_canonical=1e-3,
            ),
            MetricSourceSpec(
                metric_name="request_latency_seconds.mean", expected_units=("seconds",)
            ),
            MetricSourceSpec(metric_name="e2e_latency_mean_s", expected_units=("seconds",)),
        ),
        unit="seconds",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="e2e_latency_p50_s",
        candidate_metric_names=(
            "e2e_latency_ms.p50",
            "request_latency_seconds.p50",
            "e2e_latency_p50_s",
        ),
        candidate_sources=(
            MetricSourceSpec(
                metric_name="e2e_latency_ms.p50",
                expected_units=("ms",),
                scale_to_canonical=1e-3,
            ),
            MetricSourceSpec(
                metric_name="request_latency_seconds.p50", expected_units=("seconds",)
            ),
            MetricSourceSpec(metric_name="e2e_latency_p50_s", expected_units=("seconds",)),
        ),
        unit="seconds",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="e2e_latency_p95_s",
        candidate_metric_names=(
            "e2e_latency_ms.p95",
            "request_latency_seconds.p95",
            "e2e_latency_p95_s",
        ),
        candidate_sources=(
            MetricSourceSpec(
                metric_name="e2e_latency_ms.p95",
                expected_units=("ms",),
                scale_to_canonical=1e-3,
            ),
            MetricSourceSpec(
                metric_name="request_latency_seconds.p95", expected_units=("seconds",)
            ),
            MetricSourceSpec(metric_name="e2e_latency_p95_s", expected_units=("seconds",)),
        ),
        unit="seconds",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="e2e_latency_p99_s",
        candidate_metric_names=(
            "e2e_latency_ms.p99",
            "request_latency_seconds.p99",
            "e2e_latency_p99_s",
        ),
        candidate_sources=(
            MetricSourceSpec(
                metric_name="e2e_latency_ms.p99",
                expected_units=("ms",),
                scale_to_canonical=1e-3,
            ),
            MetricSourceSpec(
                metric_name="request_latency_seconds.p99", expected_units=("seconds",)
            ),
            MetricSourceSpec(metric_name="e2e_latency_p99_s", expected_units=("seconds",)),
        ),
        unit="seconds",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="requests_per_sec",
        candidate_metric_names=("requests_per_sec", "throughput_rps"),
        candidate_sources=(
            MetricSourceSpec(
                metric_name="requests_per_sec", expected_units=("requests/s", "req/s")
            ),
            MetricSourceSpec(metric_name="throughput_rps", expected_units=("requests/s", "req/s")),
        ),
        unit="requests/s",
        preference="higher_is_better",
    ),
    MetricSpecDef(
        canonical_key="output_tokens_per_sec",
        candidate_metric_names=("output_tokens_per_sec",),
        candidate_sources=(
            MetricSourceSpec(metric_name="output_tokens_per_sec", expected_units=("tokens/s",)),
        ),
        unit="tokens/s",
        preference="higher_is_better",
    ),
    MetricSpecDef(
        canonical_key="vram_used_mib",
        candidate_metric_names=("gpu_vram_used_bytes", "gpu_vram_used_mib", "vram_used_mib"),
        candidate_sources=(
            MetricSourceSpec(
                metric_name="gpu_vram_used_bytes",
                expected_units=("bytes",),
                scale_to_canonical=1.0 / (1024.0 * 1024.0),
            ),
            MetricSourceSpec(metric_name="gpu_vram_used_mib", expected_units=("MiB",)),
            MetricSourceSpec(metric_name="vram_used_mib", expected_units=("MiB",)),
        ),
        unit="MiB",
        aggregation="max",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="gpu_sm_utilization_pct",
        candidate_metric_names=("gpu_sm_utilization_pct",),
        candidate_sources=(
            MetricSourceSpec(metric_name="gpu_sm_utilization_pct", expected_units=("%",)),
        ),
        unit="%",
        aggregation="mean",
        preference="neutral",
    ),
    MetricSpecDef(
        canonical_key="achieved_dram_bandwidth_gbps",
        # Explicitly exclude NVML memory-controller utilization and DCGM DRAM_ACTIVE.
        candidate_metric_names=("dram_bandwidth_achieved_gbps",),
        candidate_sources=(
            MetricSourceSpec(metric_name="dram_bandwidth_achieved_gbps", expected_units=("GB/s",)),
        ),
        unit="GB/s",
        aggregation="mean",
        preference="neutral",
    ),
    MetricSpecDef(
        canonical_key="gpu_power_watts",
        candidate_metric_names=("gpu_power_watts",),
        candidate_sources=(MetricSourceSpec(metric_name="gpu_power_watts", expected_units=("W",)),),
        unit="W",
        aggregation="mean",
        preference="lower_is_better",
    ),
    MetricSpecDef(
        canonical_key="error_rate",
        candidate_metric_names=("error_rate",),
        candidate_sources=(MetricSourceSpec(metric_name="error_rate", expected_units=("ratio",)),),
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


@dataclass(frozen=True)
class _ExtractedTrialValue:
    """Internal per-trial extraction result tracking alias agreement and ambiguity."""

    value: float | None
    provenance: str
    ambiguous: bool = False
    alias_values: dict[str, float] = field(default_factory=dict)


def _extract_trial_observation(
    samples: Sequence[MetricSample],
    spec: MetricSpecDef,
    *,
    alias_rel_tol: float = DEFAULT_ALIAS_REL_TOL,
    alias_abs_tol: float = DEFAULT_ALIAS_ABS_TOL,
) -> _ExtractedTrialValue:
    """Reduce one trial's matching, unit-verified MetricSamples across all aliases safely.

    Rules:
    - Multiple time-series samples of the SAME metric name are aggregated normally.
    - Samples with mismatched units are ignored (never mis-scaled).
    - If multiple valid aliases match and agree within ``(alias_rel_tol, alias_abs_tol)``,
      the converted value is returned with conservative fail-closed provenance across all
      contributing aliases.
    - If multiple valid aliases disagree beyond tolerance, returns ``UNAVAILABLE`` with
      ``ambiguous=True`` rather than silently choosing the first alias.
    """
    sources = spec.candidate_sources or tuple(
        MetricSourceSpec(metric_name=name, expected_units=(spec.unit,), scale_to_canonical=1.0)
        for name in spec.candidate_metric_names
    )
    matched_values: dict[str, float] = {}
    matched_provs: list[str] = []

    for src in sources:
        valid = [
            s
            for s in samples
            if s.metric_name == src.metric_name
            and s.unit in src.expected_units
            and s.provenance != ProvenanceTag.UNAVAILABLE.value
            and s.value is not None
            and math.isfinite(s.value)
        ]
        if not valid:
            continue
        vals = [float(s.value) * src.scale_to_canonical for s in valid if s.value is not None]
        if spec.aggregation == "max":
            agg = max(vals)
        elif spec.aggregation == "last":
            ordered = sorted(valid, key=lambda s: (s.timestamp, s.id))
            agg = (
                float(ordered[-1].value) * src.scale_to_canonical
                if ordered[-1].value is not None
                else vals[-1]
            )
        else:
            agg = statistics.fmean(vals)
        matched_values[src.metric_name] = agg
        matched_provs.extend(s.provenance for s in valid)

    if not matched_values:
        return _ExtractedTrialValue(value=None, provenance=ProvenanceTag.UNAVAILABLE.value)

    values_list = list(matched_values.values())
    ref_val = values_list[0]
    if len(values_list) >= 2 and any(
        not math.isclose(v, ref_val, rel_tol=alias_rel_tol, abs_tol=alias_abs_tol)
        for v in values_list[1:]
    ):
        return _ExtractedTrialValue(
            value=None,
            provenance=ProvenanceTag.UNAVAILABLE.value,
            ambiguous=True,
            alias_values={k: round(v, 6) for k, v in matched_values.items()},
        )

    return _ExtractedTrialValue(
        value=ref_val,
        provenance=_dominant_provenance(matched_provs),
        ambiguous=False,
        alias_values={k: round(v, 6) for k, v in matched_values.items()},
    )


def _extract_trial_value(
    samples: Sequence[MetricSample], spec: MetricSpecDef
) -> tuple[float | None, str]:
    """Backward-compatible wrapper returning ``(value, provenance)``."""
    obs = _extract_trial_observation(samples, spec)
    return obs.value, obs.provenance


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


_VALID_PROVENANCE_TAGS = frozenset(tag.value for tag in ProvenanceTag)


def _dominant_provenance(tags: Sequence[str]) -> str:
    """Fail-closed provenance aggregation preserving valid known tags.

    Rules:
    - Any unknown, empty, or non-string tag immediately fails closed to ``UNAVAILABLE``
      so invalid provenance can never be masked by ``MEASURED`` or break persistence.
    - Returns ``MEASURED`` only when every non-``UNAVAILABLE`` tag is exactly ``MEASURED``.
    - Preserves precedence for valid weaker tags: ``SIMULATED`` > ``ESTIMATED`` > ``THEORETICAL``.
    - Returns ``UNAVAILABLE`` when empty or containing only ``UNAVAILABLE`` tags.
    """
    for tag in tags:
        if not isinstance(tag, str) or tag not in _VALID_PROVENANCE_TAGS:
            return ProvenanceTag.UNAVAILABLE.value
    tag_set = {t for t in tags if t != ProvenanceTag.UNAVAILABLE.value}
    if not tag_set:
        return ProvenanceTag.UNAVAILABLE.value
    if tag_set == {ProvenanceTag.MEASURED.value}:
        return ProvenanceTag.MEASURED.value
    for weaker in (
        ProvenanceTag.SIMULATED.value,
        ProvenanceTag.ESTIMATED.value,
        ProvenanceTag.THEORETICAL.value,
    ):
        if weaker in tag_set:
            return weaker
    return ProvenanceTag.UNAVAILABLE.value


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
    ambiguous_metrics: list[str] = []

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
        ambiguous_trials: list[dict[str, Any]] = []
        for rid, samples in base_samples_by_run.items():
            obs = _extract_trial_observation(samples, spec)
            if obs.ambiguous:
                ambiguous_trials.append(
                    {"role": "baseline", "run_id": rid, "alias_values": obs.alias_values}
                )
            elif obs.value is not None:
                b_vals.append(obs.value)
                b_provs.append(obs.provenance)
        c_vals: list[float] = []
        c_provs: list[str] = []
        for rid, samples in cand_samples_by_run.items():
            obs = _extract_trial_observation(samples, spec)
            if obs.ambiguous:
                ambiguous_trials.append(
                    {"role": "candidate", "run_id": rid, "alias_values": obs.alias_values}
                )
            elif obs.value is not None:
                c_vals.append(obs.value)
                c_provs.append(obs.provenance)

        if ambiguous_trials:
            ambiguous_metrics.append(spec.canonical_key)
            result = compare_metric_distributions(spec, [], [], [], [])
            result["ambiguous"] = True
            result["ambiguous_trials"] = ambiguous_trials
            warnings.append(
                f"Ambiguous conflicting aliases detected for '{spec.canonical_key}' "
                f"(tolerance rel={DEFAULT_ALIAS_REL_TOL}, abs={DEFAULT_ALIAS_ABS_TOL}); "
                "marked UNAVAILABLE."
            )
        else:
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
    primary_ambiguous = [k for k in primary_keys if k in ambiguous_metrics]
    primary_directions = [
        metrics_out[k]["direction"]
        for k in primary_keys
        if metrics_out[k]["direction"] != "unavailable"
    ]

    if primary_ambiguous:
        perf_summary = "INCONCLUSIVE"
    elif "regressed" in primary_directions and "improved" not in primary_directions:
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
        "ambiguous_metrics": sorted(ambiguous_metrics),
        "metrics": metrics_out,
        "warnings": warnings,
    }
