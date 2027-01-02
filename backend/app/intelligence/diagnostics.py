"""Extended diagnostic rules and unified read-only diagnostic suite.

HARD BOUNDARY RULE:
Consumes ONLY persisted normalized records (`BenchmarkRun`, `MetricSample`,
`HardwareProfile`, `ModelSpec`, `Workload`). Never imports ``app.measurement``,
GPU collectors, benchmark runners, or adapters.

Covers:
- GPU compute saturation (`GPU_COMPUTE_SATURATION`)
- KV-cache pressure distinct from VRAM allocation and preemption (`KV_CACHE_PRESSURE`)
- Decode vs. prefill bottlenecks (`DECODE_VS_PREFILL_BOTTLENECK`)
- CPU / host-side bottlenecks (`CPU_HOST_BOTTLENECK`)
- Evidence reliability / insufficient evidence (`EVIDENCE_RELIABILITY`)
- Unified `run_diagnostic_suite()` combining existing Rules A/B/C + Phase 1 queuing rule.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.core.enums import FindingSeverity, FindingStatus, ProvenanceTag
from app.data.models import BenchmarkRun, MetricSample
from app.data.schemas import BottleneckFindingCreate
from app.intelligence.rules import (
    CategoricalConfidence,
    DiagnosticAssessment,
    _coverage_confidence,
    _dominant_provenance,
    _pick_ids,
    _select_first_available,
    _select_samples,
    evaluate_rule_a_kv_cache_and_preemption,
    evaluate_rule_b_queueing_saturation,
    evaluate_rule_c_memory_bandwidth_decode,
)
from app.intelligence.scheduler_queuing import diagnose_capacity_scheduler_queuing

COMPUTE_SATURATION_CATEGORY = "GPU_COMPUTE_SATURATION"
KV_CACHE_PRESSURE_CATEGORY = "KV_CACHE_PRESSURE"
DECODE_VS_PREFILL_CATEGORY = "DECODE_VS_PREFILL_BOTTLENECK"
CPU_HOST_BOTTLENECK_CATEGORY = "CPU_HOST_BOTTLENECK"
EVIDENCE_RELIABILITY_CATEGORY = "INSUFFICIENT_OR_UNRELIABLE_EVIDENCE"


class DiagnosticSuiteReport(BaseModel):
    """Structured diagnostic suite result returned by the engine and read-only API."""

    model_config = ConfigDict(extra="forbid")

    benchmark_id: str
    overall_provenance: ProvenanceTag
    detected_count: int
    insufficient_evidence_count: int
    healthy_count: int
    assessments: list[DiagnosticAssessment] = Field(default_factory=list)
    summary_warnings: list[str] = Field(default_factory=list)


def _has_unavailable_samples(samples: Sequence[MetricSample], metric_name: str) -> bool:
    return any(
        s.metric_name == metric_name and s.provenance == ProvenanceTag.UNAVAILABLE.value
        for s in samples
    )


def _collect_invalid_samples(samples: Sequence[MetricSample]) -> list[MetricSample]:
    invalid: list[MetricSample] = []
    for s in samples:
        if s.provenance == ProvenanceTag.UNAVAILABLE.value:
            continue
        if s.value is None or not math.isfinite(s.value):
            invalid.append(s)
            continue
        if (
            (
                s.metric_name
                in {
                    "vllm_preemptions_total",
                    "vllm_requests_running",
                    "vllm_requests_waiting",
                    "vllm_requests_waiting_by_reason",
                    "gpu_power_watts",
                    "gpu_vram_used_mib",
                    "gpu_vram_used_bytes",
                    "dram_bandwidth_achieved_gbps",
                }
                and s.value < 0
            )
            or s.metric_name
            in {
                "gpu_sm_utilization_pct",
                "gpu_nvml_memory_controller_utilization_pct",
                "cpu_utilization_pct",
            }
            and not (0.0 <= s.value <= 100.0)
            or s.metric_name == "vllm_kv_cache_usage_ratio"
            and not (0.0 <= s.value <= 1.05)
        ):
            invalid.append(s)
    return invalid


def _dedupe_samples(groups: Sequence[Sequence[MetricSample]]) -> list[MetricSample]:
    out: list[MetricSample] = []
    seen: set[str] = set()
    for grp in groups:
        for sid in _pick_ids(grp):
            if sid not in seen:
                seen.add(sid)
                out.append(next(x for x in grp if x.id == sid))
    return out


_PREFERRED_HISTOGRAM_SOURCES: tuple[str, ...] = ("colab_vllm_telemetry", "vllm_metrics")
_HISTOGRAM_COUNT_ABS_TOL = 1e-9


class HistogramWindowResult(BaseModel):
    """Structured result of strict cumulative Prometheus histogram delta evaluation.

    Validation semantics:
    - Requires >= 2 paired (_sum, _count) scrapes within the same (source, labels) series.
    - Never falls back to a single-snapshot lifetime cumulative mean (sum / count).
    - Rejects wrong units, non-finite values, duplicate timestamps, mismatched _sum/_count
      timestamps, missing series, source/label mismatches, intermediate or end-to-end
      counter resets, negative sum/count deltas, and zero count deltas.
    - When optional _bucket observations are present for the selected source, validates
      cumulative monotonicity across sorted ``le`` bounds at each scrape, presence and
      equality of the ``+Inf`` bucket against ``_count``, non-decreasing bucket counters
      across scrapes, and ``delta(+Inf) == delta(_count)``.
    - Aggregates multiple valid independent label series strictly via observation-weighted
      delta ratios: ``sum(delta_sum_i) / sum(delta_count_i)``.
    """

    model_config = ConfigDict(extra="forbid")

    histogram_base: str
    status: Literal["VALID", "INSUFFICIENT_EVIDENCE"]
    reason: str | None = None
    mean_seconds: float | None = None
    delta_sum_s: float | None = None
    delta_count: float | None = None
    window_start: datetime | None = None
    window_end: datetime | None = None
    window_duration_s: float | None = None
    scrape_count: int = 0
    max_scrape_gap_s: float | None = None
    source: str | None = None
    ignored_incomplete_sources: list[str] = Field(default_factory=list)
    detected_vllm_versions: list[str] = Field(default_factory=list)
    label_identities: list[dict[str, str]] = Field(default_factory=list)
    series_count: int = 0
    bucket_validation_status: Literal["NOT_PRESENT", "VALID", "INVALID"] = "NOT_PRESENT"
    bucket_validation_reason: str | None = None
    supporting_metric_ids: list[str] = Field(default_factory=list)
    provenance: ProvenanceTag = ProvenanceTag.UNAVAILABLE

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "histogram_base": self.histogram_base,
            "status": self.status,
            "reason": self.reason,
            "mean_seconds": round(self.mean_seconds, 9) if self.mean_seconds is not None else None,
            "delta_sum_s": round(self.delta_sum_s, 9) if self.delta_sum_s is not None else None,
            "delta_count": self.delta_count,
            "window_start": self.window_start.isoformat() if self.window_start else None,
            "window_end": self.window_end.isoformat() if self.window_end else None,
            "window_duration_s": (
                round(self.window_duration_s, 6) if self.window_duration_s is not None else None
            ),
            "scrape_count": self.scrape_count,
            "max_scrape_gap_s": (
                round(self.max_scrape_gap_s, 6) if self.max_scrape_gap_s is not None else None
            ),
            "source": self.source,
            "ignored_incomplete_sources": self.ignored_incomplete_sources,
            "detected_vllm_versions": self.detected_vllm_versions,
            "label_identities": self.label_identities,
            "series_count": self.series_count,
            "bucket_validation_status": self.bucket_validation_status,
            "bucket_validation_reason": self.bucket_validation_reason,
            "supporting_metric_ids": self.supporting_metric_ids,
            "provenance": self.provenance.value,
        }


def _histogram_label_key(
    sample: MetricSample,
    *,
    drop_le: bool = False,
) -> tuple[tuple[str, str], ...] | None:
    """Return canonical sorted label identity excluding parser-only ``_metric_type``."""
    raw = sample.labels_json
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        return None
    items: list[tuple[str, str]] = []
    for k, v in raw.items():
        key = str(k)
        if key == "_metric_type":
            continue
        if drop_le and key == "le":
            continue
        items.append((key, "" if v is None else str(v)))
    return tuple(sorted(items))


def _parse_le_bound(labels_json: Any) -> float | None:
    """Parse Prometheus cumulative histogram ``le`` boundary strictly."""
    if not isinstance(labels_json, dict) or "le" not in labels_json:
        return None
    raw_le = labels_json["le"]
    if isinstance(raw_le, bool):
        return None
    if isinstance(raw_le, (int, float)):
        val = float(raw_le)
        if math.isfinite(val) or val == math.inf:
            return val
        return None
    if not isinstance(raw_le, str):
        return None
    cleaned = raw_le.strip()
    if not cleaned:
        return None
    if cleaned.lower() in {"+inf", "inf"}:
        return math.inf
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _reject_histogram(
    histogram_base: str,
    reason: str,
    *,
    source: str | None = None,
    ignored_incomplete_sources: Sequence[str] | None = None,
    detected_vllm_versions: Sequence[str] | None = None,
    label_identities: Sequence[dict[str, str]] | None = None,
    series_count: int = 0,
    bucket_status: Literal["NOT_PRESENT", "VALID", "INVALID"] = "NOT_PRESENT",
    bucket_reason: str | None = None,
) -> HistogramWindowResult:
    return HistogramWindowResult(
        histogram_base=histogram_base,
        status="INSUFFICIENT_EVIDENCE",
        reason=reason,
        source=source,
        ignored_incomplete_sources=list(ignored_incomplete_sources or []),
        detected_vllm_versions=list(detected_vllm_versions or []),
        label_identities=list(label_identities or []),
        series_count=series_count,
        bucket_validation_status=bucket_status,
        bucket_validation_reason=bucket_reason,
        provenance=ProvenanceTag.UNAVAILABLE,
    )


def compute_histogram_window_mean(
    samples: Sequence[MetricSample],
    histogram_base: str,
) -> HistogramWindowResult:
    """Compute a strictly validated windowed mean from cumulative Prometheus histograms."""
    sum_name = f"{histogram_base}_sum"
    count_name = f"{histogram_base}_count"
    bucket_name = f"{histogram_base}_bucket"

    sum_all = [
        s
        for s in samples
        if s.metric_name == sum_name and s.provenance != ProvenanceTag.UNAVAILABLE.value
    ]
    count_all = [
        s
        for s in samples
        if s.metric_name == count_name and s.provenance != ProvenanceTag.UNAVAILABLE.value
    ]
    bucket_all = [
        s
        for s in samples
        if s.metric_name == bucket_name and s.provenance != ProvenanceTag.UNAVAILABLE.value
    ]

    all_sources = sorted(
        {s.source for s in (*sum_all, *count_all, *bucket_all) if s.source is not None}
    )
    if not sum_all and not count_all:
        if bucket_all:
            return _reject_histogram(
                histogram_base,
                "missing_sum_and_count_series",
                source=all_sources[0] if len(all_sources) == 1 else None,
            )
        return _reject_histogram(histogram_base, "missing_histogram_series")

    sum_sources = {s.source for s in sum_all}
    count_sources = {s.source for s in count_all}
    complete_sources = sum_sources & count_sources

    if not sum_all:
        return _reject_histogram(
            histogram_base,
            "missing_sum_series",
            source=all_sources[0] if len(all_sources) == 1 else None,
        )
    if not count_all:
        return _reject_histogram(
            histogram_base,
            "missing_count_series",
            source=all_sources[0] if len(all_sources) == 1 else None,
        )
    if not complete_sources:
        return _reject_histogram(histogram_base, "sum_count_source_mismatch")

    # Coherent source selection across the complete histogram family (_sum, _count, _bucket).
    # Track higher-priority preferred sources that were ignored because they lacked both
    # _sum and _count, while never pairing across sources.
    selected_source: str | None = None
    ignored_incomplete_sources: list[str] = []
    for preferred in _PREFERRED_HISTOGRAM_SOURCES:
        if preferred in complete_sources:
            selected_source = preferred
            break
        if preferred in all_sources:
            ignored_incomplete_sources.append(preferred)
    if selected_source is None:
        if len(complete_sources) > 1:
            return _reject_histogram(
                histogram_base,
                "ambiguous_multiple_sources",
                ignored_incomplete_sources=ignored_incomplete_sources,
            )
        selected_source = next(iter(complete_sources))

    sum_rows = [s for s in sum_all if s.source == selected_source]
    count_rows = [s for s in count_all if s.source == selected_source]
    bucket_rows = [s for s in bucket_all if s.source == selected_source]
    all_contributing_rows = (*sum_rows, *count_rows, *bucket_rows)

    detected_versions: list[str] = []
    label_identities_ctx: list[dict[str, str]] = []
    series_count_ctx = 0

    def _reject(
        reason: str,
        *,
        bucket_status: Literal["NOT_PRESENT", "VALID", "INVALID"] = "NOT_PRESENT",
        bucket_reason: str | None = None,
    ) -> HistogramWindowResult:
        """Centralized post-selection rejection retaining full diagnostic context."""
        return _reject_histogram(
            histogram_base,
            reason,
            source=selected_source,
            ignored_incomplete_sources=ignored_incomplete_sources,
            detected_vllm_versions=detected_versions,
            label_identities=label_identities_ctx,
            series_count=series_count_ctx,
            bucket_status=bucket_status,
            bucket_reason=bucket_reason,
        )

    # Detect _vllm_version discontinuities within the selected histogram source.
    versions_seen: set[str] = set()
    missing_version_seen = False
    for row in all_contributing_rows:
        raw_ver = (
            row.labels_json.get("_vllm_version") if isinstance(row.labels_json, dict) else None
        )
        ver = str(raw_ver).strip() if raw_ver is not None else ""
        if ver:
            versions_seen.add(ver)
        else:
            missing_version_seen = True
    detected_versions = sorted(versions_seen)
    if len(detected_versions) > 1 or (detected_versions and missing_version_seen):
        return _reject("vllm_version_discontinuity")

    # Reject wrong units or non-finite values outright rather than silently dropping them.
    for row in sum_rows:
        if row.unit != "seconds":
            return _reject("invalid_sum_unit")
        if row.value is None or not math.isfinite(row.value):
            return _reject("non_finite_sum_value")
    for row in count_rows:
        if row.unit != "count":
            return _reject("invalid_count_unit")
        if row.value is None or not math.isfinite(row.value):
            return _reject("non_finite_count_value")
    for row in bucket_rows:
        if row.unit != "count":
            return _reject(
                "invalid_bucket_unit",
                bucket_status="INVALID",
                bucket_reason="invalid_bucket_unit",
            )
        if row.value is None or not math.isfinite(row.value):
            return _reject(
                "non_finite_bucket_value",
                bucket_status="INVALID",
                bucket_reason="non_finite_bucket_value",
            )

    sum_by_label: dict[tuple[tuple[str, str], ...], list[MetricSample]] = {}
    for row in sum_rows:
        lk = _histogram_label_key(row)
        if lk is None:
            return _reject("invalid_label_metadata")
        sum_by_label.setdefault(lk, []).append(row)

    count_by_label: dict[tuple[tuple[str, str], ...], list[MetricSample]] = {}
    for row in count_rows:
        lk = _histogram_label_key(row)
        if lk is None:
            return _reject("invalid_label_metadata")
        count_by_label.setdefault(lk, []).append(row)

    all_label_keys = sorted(set(sum_by_label.keys()) | set(count_by_label.keys()))
    label_identities_ctx = [dict(lk) for lk in all_label_keys]
    series_count_ctx = len(all_label_keys)

    if set(sum_by_label.keys()) != set(count_by_label.keys()):
        return _reject("sum_count_label_mismatch")

    # Prevent double-counting from overlapping aggregate + granular label sets or
    # incomparable multi-series label key sets where mutual exclusivity is unprovable.
    sorted_label_keys = sorted(sum_by_label.keys())
    label_identities_ctx = [dict(lk) for lk in sorted_label_keys]
    series_count_ctx = len(sorted_label_keys)
    if len(sorted_label_keys) > 1:
        label_item_sets = [set(lk) for lk in sorted_label_keys]
        for i in range(len(label_item_sets)):
            for j in range(i + 1, len(label_item_sets)):
                if label_item_sets[i].issubset(label_item_sets[j]) or label_item_sets[j].issubset(
                    label_item_sets[i]
                ):
                    return _reject("overlapping_label_series")
        distinct_key_sets = {frozenset(d.keys()) for d in label_identities_ctx}
        if len(distinct_key_sets) > 1:
            return _reject("ambiguous_label_key_sets")

    bucket_by_label: dict[tuple[tuple[str, str], ...], list[MetricSample]] = {}
    for row in bucket_rows:
        lk = _histogram_label_key(row, drop_le=True)
        if lk is None:
            return _reject(
                "invalid_bucket_label_metadata",
                bucket_status="INVALID",
                bucket_reason="invalid_bucket_label_metadata",
            )
        bucket_by_label.setdefault(lk, []).append(row)

    if bucket_by_label:
        if not set(bucket_by_label.keys()).issubset(set(sum_by_label.keys())):
            return _reject(
                "bucket_label_mismatch",
                bucket_status="INVALID",
                bucket_reason="bucket_label_mismatch",
            )
        # Require complete bucket coverage across every aggregated sum/count series.
        if set(bucket_by_label.keys()) != set(sum_by_label.keys()):
            return _reject(
                "incomplete_bucket_coverage",
                bucket_status="INVALID",
                bucket_reason="incomplete_bucket_coverage",
            )

    total_delta_sum = 0.0
    total_delta_count = 0.0
    series_windows: list[tuple[datetime, datetime]] = []
    all_paired_timestamps: set[datetime] = set()
    max_gap_s = 0.0
    supporting_objs: list[MetricSample] = []
    seen_supporting_ids: set[str] = set()
    any_buckets_validated = False

    def _add_support(obj: MetricSample) -> None:
        if obj.id not in seen_supporting_ids:
            seen_supporting_ids.add(obj.id)
            supporting_objs.append(obj)

    for lk in sorted_label_keys:
        s_list = sum_by_label[lk]
        c_list = count_by_label[lk]

        s_by_ts: dict[datetime, MetricSample] = {}
        for row in s_list:
            if row.timestamp in s_by_ts:
                return _reject("duplicate_timestamps")
            s_by_ts[row.timestamp] = row

        c_by_ts: dict[datetime, MetricSample] = {}
        for row in c_list:
            if row.timestamp in c_by_ts:
                return _reject("duplicate_timestamps")
            c_by_ts[row.timestamp] = row

        if set(s_by_ts.keys()) != set(c_by_ts.keys()):
            return _reject("mismatched_sum_count_timestamps")

        ts_ordered = sorted(s_by_ts.keys())
        if len(ts_ordered) < 2:
            return _reject("single_snapshot_insufficient_window")

        # Scan every adjacent pair to detect intermediate and end-to-end counter resets.
        for idx in range(len(ts_ordered) - 1):
            t_prev, t_next = ts_ordered[idx], ts_ordered[idx + 1]
            s_prev = float(s_by_ts[t_prev].value or 0.0)
            s_next = float(s_by_ts[t_next].value or 0.0)
            c_prev = float(c_by_ts[t_prev].value or 0.0)
            c_next = float(c_by_ts[t_next].value or 0.0)
            if s_prev < 0.0 or s_next < 0.0:
                return _reject("negative_sum_value")
            if c_prev < 0.0 or c_next < 0.0:
                return _reject("negative_count_value")
            if s_next < s_prev or c_next < c_prev:
                return _reject("counter_reset_detected")
            gap_s = (t_next - t_prev).total_seconds()
            if gap_s > max_gap_s:
                max_gap_s = gap_s

        t_start, t_end = ts_ordered[0], ts_ordered[-1]
        s_start = float(s_by_ts[t_start].value or 0.0)
        s_end = float(s_by_ts[t_end].value or 0.0)
        c_start = float(c_by_ts[t_start].value or 0.0)
        c_end = float(c_by_ts[t_end].value or 0.0)

        delta_sum = s_end - s_start
        delta_count = c_end - c_start
        if delta_sum < 0.0:
            return _reject("negative_sum_delta")
        if delta_count < 0.0:
            return _reject("negative_count_delta")
        if delta_count == 0.0:
            return _reject("zero_count_delta")
        if not math.isfinite(delta_sum) or not math.isfinite(delta_count):
            return _reject("non_finite_histogram_delta")

        # Validate optional cumulative buckets strictly when present for this series.
        b_list = bucket_by_label.get(lk, [])
        inf_endpoints: list[MetricSample] = []
        if b_list:
            any_buckets_validated = True
            buckets_by_ts: dict[datetime, dict[float, MetricSample]] = {}
            for brow in b_list:
                le_bound = _parse_le_bound(brow.labels_json)
                if le_bound is None:
                    return _reject(
                        "invalid_bucket_le_bound",
                        bucket_status="INVALID",
                        bucket_reason="invalid_bucket_le_bound",
                    )
                ts_map = buckets_by_ts.setdefault(brow.timestamp, {})
                if le_bound in ts_map:
                    return _reject(
                        "duplicate_bucket_boundary",
                        bucket_status="INVALID",
                        bucket_reason="duplicate_bucket_boundary",
                    )
                ts_map[le_bound] = brow

            if not set(buckets_by_ts.keys()).issubset(set(ts_ordered)):
                return _reject(
                    "mismatched_bucket_timestamps",
                    bucket_status="INVALID",
                    bucket_reason="mismatched_bucket_timestamps",
                )
            if t_start not in buckets_by_ts or t_end not in buckets_by_ts:
                return _reject(
                    "missing_bucket_window_endpoints",
                    bucket_status="INVALID",
                    bucket_reason="missing_bucket_window_endpoints",
                )

            ordered_bucket_ts = sorted(buckets_by_ts.keys())
            expected_bounds = frozenset(buckets_by_ts[t_start].keys())
            for bt in ordered_bucket_ts[1:]:
                if frozenset(buckets_by_ts[bt].keys()) != expected_bounds:
                    return _reject(
                        "inconsistent_bucket_boundaries",
                        bucket_status="INVALID",
                        bucket_reason="inconsistent_bucket_boundaries",
                    )

            for bt in ordered_bucket_ts:
                bmap = buckets_by_ts[bt]
                sorted_bounds = sorted(bmap.keys())
                prev_bval = -1.0
                for bound in sorted_bounds:
                    bval = float(bmap[bound].value or 0.0)
                    if bval < 0.0:
                        return _reject(
                            "negative_bucket_value",
                            bucket_status="INVALID",
                            bucket_reason="negative_bucket_value",
                        )
                    if prev_bval >= 0.0 and bval < prev_bval:
                        return _reject(
                            "bucket_not_monotonic",
                            bucket_status="INVALID",
                            bucket_reason="bucket_not_monotonic",
                        )
                    prev_bval = bval

                if math.inf not in bmap:
                    return _reject(
                        "missing_inf_bucket",
                        bucket_status="INVALID",
                        bucket_reason="missing_inf_bucket",
                    )
                inf_val = float(bmap[math.inf].value or 0.0)
                cnt_val = float(c_by_ts[bt].value or 0.0)
                if not math.isclose(
                    inf_val, cnt_val, rel_tol=0.0, abs_tol=_HISTOGRAM_COUNT_ABS_TOL
                ):
                    return _reject(
                        "inf_bucket_count_mismatch",
                        bucket_status="INVALID",
                        bucket_reason="inf_bucket_count_mismatch",
                    )

            # Check cumulative bucket counter monotonicity across scrapes for shared bounds.
            for idx in range(len(ordered_bucket_ts) - 1):
                cur_map = buckets_by_ts[ordered_bucket_ts[idx]]
                nxt_map = buckets_by_ts[ordered_bucket_ts[idx + 1]]
                for bound in expected_bounds:
                    cur_val = float(cur_map[bound].value or 0.0)
                    nxt_val = float(nxt_map[bound].value or 0.0)
                    if nxt_val < cur_val:
                        return _reject(
                            "bucket_counter_reset_detected",
                            bucket_status="INVALID",
                            bucket_reason="bucket_counter_reset_detected",
                        )

            inf_delta = float(buckets_by_ts[t_end][math.inf].value or 0.0) - float(
                buckets_by_ts[t_start][math.inf].value or 0.0
            )
            if not math.isclose(
                inf_delta, delta_count, rel_tol=0.0, abs_tol=_HISTOGRAM_COUNT_ABS_TOL
            ):
                return _reject(
                    "bucket_delta_count_mismatch",
                    bucket_status="INVALID",
                    bucket_reason="bucket_delta_count_mismatch",
                )
            inf_endpoints = [buckets_by_ts[t_start][math.inf], buckets_by_ts[t_end][math.inf]]

        total_delta_sum += delta_sum
        total_delta_count += delta_count
        series_windows.append((t_start, t_end))
        all_paired_timestamps.update(ts_ordered)
        for obj in (s_by_ts[t_start], s_by_ts[t_end], c_by_ts[t_start], c_by_ts[t_end]):
            _add_support(obj)
        for obj in inf_endpoints:
            _add_support(obj)

    # Require identical [window_start, window_end] bounds across aggregated series;
    # never silently intersect, align, or truncate incompatible windows.
    if len(set(series_windows)) > 1:
        return _reject(
            "incompatible_multi_series_windows",
            bucket_status="VALID" if any_buckets_validated else "NOT_PRESENT",
        )

    if total_delta_count <= 0.0 or not math.isfinite(total_delta_sum):
        return _reject("invalid_aggregated_delta")
    weighted_mean = total_delta_sum / total_delta_count
    if not math.isfinite(weighted_mean) or weighted_mean < 0.0:
        return _reject("non_finite_histogram_mean")

    w_start, w_end = series_windows[0]
    # Conservative provenance covers ALL contributing _sum, _count, and _bucket samples
    # (including intermediate scrapes and non-+Inf buckets), not just endpoints.
    prov = _dominant_provenance(all_contributing_rows)
    return HistogramWindowResult(
        histogram_base=histogram_base,
        status="VALID",
        reason=None,
        mean_seconds=weighted_mean,
        delta_sum_s=total_delta_sum,
        delta_count=total_delta_count,
        window_start=w_start,
        window_end=w_end,
        window_duration_s=(w_end - w_start).total_seconds(),
        scrape_count=len(all_paired_timestamps),
        max_scrape_gap_s=max_gap_s,
        source=selected_source,
        ignored_incomplete_sources=ignored_incomplete_sources,
        detected_vllm_versions=detected_versions,
        label_identities=label_identities_ctx,
        series_count=series_count_ctx,
        bucket_validation_status="VALID" if any_buckets_validated else "NOT_PRESENT",
        bucket_validation_reason=None,
        supporting_metric_ids=[obj.id for obj in supporting_objs],
        provenance=prov,
    )


def evaluate_gpu_compute_saturation(
    session: Session,
    benchmark_id: str,
    *,
    high_sm_util_pct: float = 85.0,
) -> DiagnosticAssessment:
    """Evaluate GPU compute saturation without mistaking activity telemetry for FLOP/s.

    The current AIPI telemetry pipeline does NOT collect validated compute-specific
    profiler counters (e.g., achieved SM/Tensor Core FLOP/s or Nsight Compute sustained
    compute throughput). High NVML SM utilization, power draw, active requests, token
    throughput, DRAM bandwidth, or theoretical/estimated FLOPs do NOT independently
    establish compute saturation.

    Observed activity signals are preserved in ``observed_values`` and
    ``thresholds_json["observed"]`` for context, while ``supporting_metric_ids`` remains
    empty and status returns ``INSUFFICIENT_EVIDENCE`` until validated compute-specific
    profiler evidence is supported.
    """
    run = session.get(BenchmarkRun, benchmark_id)
    if run is None:
        raise ValueError(f"BenchmarkRun not found: {benchmark_id}")
    samples = session.query(MetricSample).filter_by(benchmark_id=benchmark_id).all()

    sm_samples = _select_samples(samples, "gpu_sm_utilization_pct")
    power_samples = _select_samples(samples, "gpu_power_watts")
    running_samples = _select_samples(samples, "vllm_requests_running")
    tps_samples = _select_samples(samples, "output_tokens_per_sec")
    bw_samples = _select_samples(samples, "dram_bandwidth_achieved_gbps")

    missing: list[str] = [
        "validated_compute_profiler_metrics(achieved_flops_per_s|tensor_core_throughput)"
    ]
    if not sm_samples:
        missing.append("gpu_sm_utilization_pct")

    alternatives = [
        "High SM utilization can coexist with memory stalls during latency-sensitive kernels.",
        "Thermal or power throttling can pin SM activity high while lowering actual FLOP/s.",
        "Power draw, active requests, and token throughput reflect workload activity, not "
        "compute roof utilization.",
    ]
    limitations = [
        "The current telemetry pipeline does not collect validated compute-specific profiler "
        "counters (e.g., Nsight Compute SM/Tensor Core throughput or achieved FLOP/s).",
        "GPU SM utilization, power draw, active requests, output token throughput, DRAM "
        "bandwidth, and theoretical/estimated FLOPs do NOT independently prove compute "
        "saturation.",
    ]

    sm_vals = [float(s.value) for s in sm_samples if s.value is not None]
    sm_mean = (sum(sm_vals) / len(sm_vals)) if sm_vals else None
    sm_max = max(sm_vals) if sm_vals else None
    power_mean = (
        sum(float(s.value) for s in power_samples if s.value is not None) / len(power_samples)
        if power_samples
        else None
    )
    running_max = max(
        (float(s.value) for s in running_samples if s.value is not None), default=None
    )
    tps_mean = (
        sum(float(s.value) for s in tps_samples if s.value is not None) / len(tps_samples)
        if tps_samples
        else None
    )
    peak_bw = run.hardware_profile.peak_memory_bandwidth_gbps if run.hardware_profile else None
    bw_ratio = (
        (sum(float(s.value) for s in bw_samples if s.value is not None) / len(bw_samples)) / peak_bw
        if (bw_samples and peak_bw and peak_bw > 0)
        else None
    )

    observed = {
        "gpu_sm_utilization_mean_pct": round(sm_mean, 4) if sm_mean is not None else None,
        "gpu_sm_utilization_max_pct": round(sm_max, 4) if sm_max is not None else None,
        "gpu_power_mean_watts": round(power_mean, 4) if power_mean is not None else None,
        "requests_running_max": running_max,
        "output_tokens_per_sec_mean": round(tps_mean, 4) if tps_mean is not None else None,
        "bandwidth_utilization_ratio": round(bw_ratio, 4) if bw_ratio is not None else None,
        "validated_compute_profiler_available": False,
    }
    thresholds = {
        "high_sm_util_pct_context_only": high_sm_util_pct,
        "confidence_category": "UNAVAILABLE",
        "observed": observed,
    }

    if sm_mean is not None:
        activity_context = (
            f"Observed activity context (NOT proof of compute saturation): "
            f"SM util mean={sm_mean:.1f}%, max={sm_max:.1f}%"
            + (f", power mean={power_mean:.1f} W" if power_mean is not None else "")
            + (f", running max={running_max:.1f}" if running_max is not None else "")
            + (f", DRAM BW ratio={bw_ratio * 100:.1f}%" if bw_ratio is not None else "")
            + "."
        )
    else:
        activity_context = "gpu_sm_utilization_pct is unavailable."

    next_meas = (
        "Collect validated compute-specific profiler counters (e.g., Nsight Compute SM / "
        "Tensor Core throughput and achieved FLOP/s) before evaluating compute saturation."
    )
    finding = BottleneckFindingCreate(
        benchmark_id=benchmark_id,
        category=COMPUTE_SATURATION_CATEGORY,
        severity=FindingSeverity.INFO,
        confidence=None,
        status=FindingStatus.INSUFFICIENT_EVIDENCE,
        explanation=(
            f"Insufficient evidence to determine GPU compute saturation on {benchmark_id}: "
            "validated compute-specific profiler counters are not collected by the current "
            f"telemetry pipeline. {activity_context}"
        ),
        supporting_metric_ids=[],
        thresholds_json=thresholds,
        limitations_json=limitations,
        missing_evidence_json=missing,
        alternative_explanations=alternatives,
        suggested_next_measurement=next_meas,
        provenance=ProvenanceTag.UNAVAILABLE,
    )
    return DiagnosticAssessment(
        rule_id="RULE_GPU_COMPUTE_SATURATION",
        finding=finding,
        categorical_confidence="UNAVAILABLE",
        observed_values=observed,
        alternative_explanations=alternatives,
        suggested_next_measurement=next_meas,
    )


def evaluate_kv_cache_pressure(
    session: Session,
    benchmark_id: str,
    *,
    high_kv_ratio_threshold: float = 0.85,
) -> DiagnosticAssessment:
    """Assess KV-cache pressure distinctly from VRAM allocation and preemption.

    Hard rules:
    - High GPU VRAM allocation alone MUST NOT imply KV-cache pressure.
    - High KV-cache usage alone MUST NOT imply preemption (handled separately by Rule A).
    """
    run = session.get(BenchmarkRun, benchmark_id)
    if run is None:
        raise ValueError(f"BenchmarkRun not found: {benchmark_id}")
    samples = session.query(MetricSample).filter_by(benchmark_id=benchmark_id).all()

    kv_samples = _select_samples(samples, "vllm_kv_cache_usage_ratio")
    running_samples = _select_samples(samples, "vllm_requests_running")
    cap_wait = _select_samples(samples, "vllm_requests_waiting_by_reason", reason_filter="capacity")
    vram_samples = _select_samples(samples, "gpu_vram_used_mib") or _select_samples(
        samples, "gpu_vram_used_bytes"
    )

    missing: list[str] = []
    if not kv_samples:
        missing.append("vllm_kv_cache_usage_ratio")
    if not running_samples and not cap_wait:
        missing.append("vllm_requests_running|vllm_requests_waiting_by_reason[reason=capacity]")

    alternatives = [
        "High VRAM allocation often reflects vLLM pre-allocating --gpu-memory-utilization upfront.",
        "Elevated KV-cache occupancy without capacity waiting may simply reflect efficient "
        "memory use.",
    ]
    limitations = [
        "High GPU VRAM allocation alone NEVER implies KV-cache pressure.",
        "High KV-cache usage alone NEVER implies preemption (see Rule A for preemption counters).",
    ]

    if missing:
        next_meas = (
            "Scrape vllm:kv_cache_usage_perc, vllm:num_requests_running, and waiting-by-reason "
            "metrics from vLLM /metrics."
        )
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=KV_CACHE_PRESSURE_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.INSUFFICIENT_EVIDENCE,
            explanation=(
                f"Insufficient evidence for KV-cache pressure on {benchmark_id}. "
                f"High VRAM allocation alone is excluded. Missing: {', '.join(missing)}."
            ),
            supporting_metric_ids=[],
            thresholds_json={
                "high_kv_ratio_threshold": high_kv_ratio_threshold,
                "confidence_category": "UNAVAILABLE",
                "vram_samples_seen_not_substituted": len(vram_samples),
            },
            limitations_json=limitations,
            missing_evidence_json=missing,
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=ProvenanceTag.UNAVAILABLE,
        )
        return DiagnosticAssessment(
            rule_id="RULE_KV_CACHE_PRESSURE",
            finding=finding,
            categorical_confidence="UNAVAILABLE",
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
        )

    kv_vals = [float(s.value) for s in kv_samples if s.value is not None]
    kv_max = max(kv_vals)
    kv_mean = sum(kv_vals) / len(kv_vals)
    cap_wait_max = max((float(s.value) for s in cap_wait if s.value is not None), default=0.0)
    run_max = max((float(s.value) for s in running_samples if s.value is not None), default=0.0)

    supporting = _dedupe_samples([kv_samples, running_samples, cap_wait, vram_samples])
    prov = _dominant_provenance(supporting)
    optional_present = sum(1 for g in (running_samples, cap_wait, vram_samples) if g)
    conf = _coverage_confidence(
        all_required_present=True,
        optional_present_count=optional_present,
        optional_total_count=3,
        provenance=prov,
    )
    observed = {
        "kv_cache_usage_ratio_max": round(kv_max, 6),
        "kv_cache_usage_ratio_mean": round(kv_mean, 6),
        "capacity_waiting_max": cap_wait_max if cap_wait else None,
        "requests_running_max": run_max if running_samples else None,
    }
    thresholds = {
        "high_kv_ratio_threshold": high_kv_ratio_threshold,
        "requires_capacity_wait_or_active_saturation": True,
        "confidence_category": conf,
        "observed": observed,
    }

    if kv_max >= high_kv_ratio_threshold and (cap_wait_max > 0.0 or (not cap_wait and run_max > 0)):
        severity = FindingSeverity.HIGH if cap_wait_max > 0 else FindingSeverity.MEDIUM
        next_meas = (
            "Evaluate --gpu-memory-utilization, bounded --max-model-len, or --max-num-seqs in "
            "export mode; check Rule A separately for preemption counter evidence."
        )
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=KV_CACHE_PRESSURE_CATEGORY,
            severity=severity,
            confidence=None,
            status=FindingStatus.DETECTED,
            explanation=(
                f"KV-cache pressure detected on {benchmark_id}: vllm_kv_cache_usage_ratio peaked "
                f"at {kv_max:.4f} (mean={kv_mean:.4f}) with capacity_waiting_max="
                f"{cap_wait_max if cap_wait else 'UNAVAILABLE'} and running_max={run_max:.1f}. "
                "This finding does NOT claim preemption occurred."
            ),
            supporting_metric_ids=[s.id for s in supporting],
            thresholds_json=thresholds,
            limitations_json=limitations,
            missing_evidence_json=[],
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=prov,
        )
    else:
        next_meas = None
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=KV_CACHE_PRESSURE_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED,
            explanation=(
                f"No significant KV-cache pressure detected on {benchmark_id}: peak "
                f"vllm_kv_cache_usage_ratio={kv_max:.4f}, capacity_waiting_max="
                f"{cap_wait_max if cap_wait else 'UNAVAILABLE'}."
            ),
            supporting_metric_ids=[s.id for s in supporting],
            thresholds_json=thresholds,
            limitations_json=limitations,
            missing_evidence_json=[],
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=prov,
        )

    return DiagnosticAssessment(
        rule_id="RULE_KV_CACHE_PRESSURE",
        finding=finding,
        categorical_confidence=conf,
        observed_values=observed,
        alternative_explanations=alternatives,
        suggested_next_measurement=next_meas,
    )


def evaluate_decode_vs_prefill_bottleneck(
    session: Session,
    benchmark_id: str,
    *,
    dominance_ratio_threshold: float = 0.65,
) -> DiagnosticAssessment:
    """Distinguish prefill-dominated vs. decode-dominated latency from phase timing evidence."""
    run = session.get(BenchmarkRun, benchmark_id)
    if run is None:
        raise ValueError(f"BenchmarkRun not found: {benchmark_id}")
    samples = session.query(MetricSample).filter_by(benchmark_id=benchmark_id).all()

    prefill_hist = compute_histogram_window_mean(samples, "vllm_request_prefill_time_seconds")
    decode_hist = compute_histogram_window_mean(samples, "vllm_request_decode_time_seconds")
    sample_by_id = {s.id: s for s in samples}

    ttft_samples = _select_first_available(
        samples, ("ttft_ms.mean", "client_ttft_mean_ms"), expected_unit="ms"
    )
    tpot_samples = _select_first_available(
        samples, ("tpot_ms.mean", "client_tpot_mean_ms"), expected_unit="ms"
    )
    wl = run.workload
    out_len = wl.output_length if (wl and wl.output_length) else None

    source_mode = "UNAVAILABLE"
    prefill_ms: float | None = None
    decode_total_ms: float | None = None
    supporting_groups: list[Sequence[MetricSample]] = []
    histogram_rejection_reasons: dict[str, str] = {}
    if (
        prefill_hist.status != "VALID"
        and prefill_hist.reason
        and prefill_hist.reason != "missing_histogram_series"
    ):
        histogram_rejection_reasons["prefill"] = prefill_hist.reason
    if (
        decode_hist.status != "VALID"
        and decode_hist.reason
        and decode_hist.reason != "missing_histogram_series"
    ):
        histogram_rejection_reasons["decode"] = decode_hist.reason

    if (
        prefill_hist.status == "VALID"
        and decode_hist.status == "VALID"
        and prefill_hist.mean_seconds is not None
        and decode_hist.mean_seconds is not None
        and (prefill_hist.mean_seconds + decode_hist.mean_seconds) > 0
    ):
        prefill_ms = prefill_hist.mean_seconds * 1000.0
        decode_total_ms = decode_hist.mean_seconds * 1000.0
        source_mode = "VLLM_PHASE_HISTOGRAMS"
        hist_objs = [
            sample_by_id[sid]
            for sid in (*prefill_hist.supporting_metric_ids, *decode_hist.supporting_metric_ids)
            if sid in sample_by_id
        ]
        supporting_groups.append(hist_objs)
    elif ttft_samples and tpot_samples and out_len and out_len > 1:
        prefill_ms = float(ttft_samples[-1].value or 0.0)
        decode_total_ms = float(tpot_samples[-1].value or 0.0) * float(out_len - 1)
        source_mode = "CLIENT_STREAMING_TTFT_TPOT"
        supporting_groups.extend([ttft_samples, tpot_samples])

    alternatives = [
        "Queueing wait time inside TTFT can inflate apparent prefill duration under load.",
        "Mixed prompt/output lengths within a single run shift the aggregate phase balance.",
    ]
    limitations = [
        "Aggregate phase share does not distinguish scheduler queueing from compute time.",
        "Requires server prefill/decode histograms or streaming TTFT+TPOT with known "
        "output length.",
    ]
    if histogram_rejection_reasons:
        limitations.append(
            "Phase histogram window rejected: "
            + ", ".join(f"{k}={v}" for k, v in sorted(histogram_rejection_reasons.items()))
            + "."
        )

    if prefill_ms is None or decode_total_ms is None or (prefill_ms + decode_total_ms) <= 0:
        missing = [
            "vllm_request_prefill_time_seconds_{sum,count} & "
            "vllm_request_decode_time_seconds_{sum,count}"
            " OR ((ttft_ms.mean|client_ttft_mean_ms) + "
            "(tpot_ms.mean|client_tpot_mean_ms) + workload.output_length)"
        ]
        if histogram_rejection_reasons:
            missing.append(
                "valid_histogram_window("
                + ",".join(f"{k}:{v}" for k, v in sorted(histogram_rejection_reasons.items()))
                + ")"
            )
        next_meas = (
            "Run a streaming benchmark capturing client TTFT/TPOT or enable vLLM prefill/decode "
            "phase time histograms."
        )
        observed_unavail: dict[str, Any] = {
            "source_mode": "UNAVAILABLE",
            "histogram_rejection_reasons": histogram_rejection_reasons or None,
        }
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=DECODE_VS_PREFILL_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.INSUFFICIENT_EVIDENCE,
            explanation=(
                f"Insufficient phase-timing evidence to classify decode vs. prefill balance on "
                f"{benchmark_id}."
            ),
            supporting_metric_ids=[],
            thresholds_json={
                "dominance_ratio_threshold": dominance_ratio_threshold,
                "confidence_category": "UNAVAILABLE",
                "observed": observed_unavail,
            },
            limitations_json=limitations,
            missing_evidence_json=missing,
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=ProvenanceTag.UNAVAILABLE,
        )
        return DiagnosticAssessment(
            rule_id="RULE_DECODE_VS_PREFILL",
            finding=finding,
            categorical_confidence="UNAVAILABLE",
            observed_values=observed_unavail,
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
        )

    total_ms = prefill_ms + decode_total_ms
    prefill_share = prefill_ms / total_ms
    decode_share = decode_total_ms / total_ms
    supporting: list[MetricSample] = []
    seen_sids: set[str] = set()
    for grp in supporting_groups:
        for obj in grp:
            if obj.id not in seen_sids:
                seen_sids.add(obj.id)
                supporting.append(obj)
    prov = _dominant_provenance(supporting)
    if source_mode == "CLIENT_STREAMING_TTFT_TPOT" and prov == ProvenanceTag.MEASURED:
        # Phase decomposition from TTFT/TPOT * (N-1) includes approximation assumptions.
        prov = ProvenanceTag.ESTIMATED
    conf = _coverage_confidence(
        all_required_present=True,
        optional_present_count=1 if (source_mode == "VLLM_PHASE_HISTOGRAMS") else 0,
        optional_total_count=1,
        provenance=prov,
    )

    dominant_phase = (
        "PREFILL_DOMINATED"
        if prefill_share >= dominance_ratio_threshold
        else ("DECODE_DOMINATED" if decode_share >= dominance_ratio_threshold else "BALANCED")
    )
    observed = {
        "source_mode": source_mode,
        "prefill_mean_ms": round(prefill_ms, 4),
        "decode_total_mean_ms": round(decode_total_ms, 4),
        "prefill_share": round(prefill_share, 4),
        "decode_share": round(decode_share, 4),
        "dominant_phase": dominant_phase,
    }
    if source_mode == "VLLM_PHASE_HISTOGRAMS":
        observed["prefill_histogram"] = prefill_hist.to_metadata_dict()
        observed["decode_histogram"] = decode_hist.to_metadata_dict()
    elif histogram_rejection_reasons:
        observed["histogram_rejection_reasons"] = histogram_rejection_reasons
    thresholds = {
        "dominance_ratio_threshold": dominance_ratio_threshold,
        "confidence_category": conf,
        "observed": observed,
    }

    if dominant_phase in {"PREFILL_DOMINATED", "DECODE_DOMINATED"}:
        # Phase dominance is a workload characteristic, NOT automatically a bottleneck.
        next_meas = (
            "For prefill-dominated runs, inspect chunked prefill & prompt caching hit rate; "
            "for decode-dominated runs, collect achieved DRAM bandwidth & sweep batch size."
        )
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=DECODE_VS_PREFILL_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED,
            explanation=(
                f"Workload characterization on {benchmark_id}: {dominant_phase} "
                f"({source_mode}): prefill={prefill_ms:.1f} ms ({prefill_share * 100:.1f}%), "
                f"decode={decode_total_ms:.1f} ms ({decode_share * 100:.1f}%). "
                "Phase dominance alone is a workload characteristic, not a performance bottleneck."
            ),
            supporting_metric_ids=[s.id for s in supporting],
            thresholds_json=thresholds,
            limitations_json=limitations,
            missing_evidence_json=[],
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=prov,
        )
    else:
        next_meas = None
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=DECODE_VS_PREFILL_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED,
            explanation=(
                f"Balanced prefill/decode profile on {benchmark_id}: "
                f"prefill={prefill_share * 100:.1f}%, decode={decode_share * 100:.1f}%."
            ),
            supporting_metric_ids=[s.id for s in supporting],
            thresholds_json=thresholds,
            limitations_json=limitations,
            missing_evidence_json=[],
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=prov,
        )

    return DiagnosticAssessment(
        rule_id="RULE_DECODE_VS_PREFILL",
        finding=finding,
        categorical_confidence=conf,
        observed_values=observed,
        alternative_explanations=alternatives,
        suggested_next_measurement=next_meas,
    )


def evaluate_cpu_host_bottleneck(
    session: Session,
    benchmark_id: str,
    *,
    high_cpu_pct: float = 85.0,
    low_gpu_sm_pct: float = 50.0,
) -> DiagnosticAssessment:
    """Detect CPU/host-side bottlenecks requiring BOTH high host CPU and low GPU SM util.

    Never infers a CPU bottleneck from high CPU alone or low GPU utilization alone.
    """
    run = session.get(BenchmarkRun, benchmark_id)
    if run is None:
        raise ValueError(f"BenchmarkRun not found: {benchmark_id}")
    samples = session.query(MetricSample).filter_by(benchmark_id=benchmark_id).all()

    cpu_samples = _select_samples(samples, "cpu_utilization_pct")
    sm_samples = _select_samples(samples, "gpu_sm_utilization_pct")
    running_samples = _select_samples(samples, "vllm_requests_running")
    client_q = _select_samples(samples, "client_queue_delay_ms.max") or _select_samples(
        samples, "client_queue_delay_ms.mean"
    )

    missing: list[str] = []
    if not cpu_samples:
        missing.append("cpu_utilization_pct")
    if not sm_samples:
        missing.append("gpu_sm_utilization_pct")

    alternatives = [
        "Background host processes or co-located benchmark client can elevate CPU utilization.",
        "Low GPU SM utilization under light traffic reflects under-load, not a CPU bottleneck.",
    ]
    limitations = [
        "Host-aggregate CPU % does not isolate Python GIL contention, tokenization, or IPC.",
        "Requires active workload evidence (running requests or client queue delay) to avoid "
        "false positives during idle windows.",
    ]

    if missing:
        next_meas = (
            "Collect host cpu_utilization_pct alongside gpu_sm_utilization_pct and active "
            "vLLM request counts (e.g., via psutil on the server host)."
        )
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=CPU_HOST_BOTTLENECK_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.INSUFFICIENT_EVIDENCE,
            explanation=(
                f"Insufficient evidence for CPU/host bottleneck diagnosis on {benchmark_id}. "
                f"Missing: {', '.join(missing)}."
            ),
            supporting_metric_ids=[],
            thresholds_json={
                "high_cpu_pct": high_cpu_pct,
                "low_gpu_sm_pct": low_gpu_sm_pct,
                "confidence_category": "UNAVAILABLE",
            },
            limitations_json=limitations,
            missing_evidence_json=missing,
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=ProvenanceTag.UNAVAILABLE,
        )
        return DiagnosticAssessment(
            rule_id="RULE_CPU_HOST_BOTTLENECK",
            finding=finding,
            categorical_confidence="UNAVAILABLE",
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
        )

    cpu_mean = sum(float(s.value) for s in cpu_samples if s.value is not None) / len(cpu_samples)
    sm_mean = sum(float(s.value) for s in sm_samples if s.value is not None) / len(sm_samples)
    running_max = max(
        (float(s.value) for s in running_samples if s.value is not None), default=None
    )
    client_q_max = max((float(s.value) for s in client_q if s.value is not None), default=None)

    supporting = _dedupe_samples([cpu_samples, sm_samples, running_samples, client_q])
    prov = _dominant_provenance(supporting)
    optional_present = sum(1 for g in (running_samples, client_q) if g)
    conf = _coverage_confidence(
        all_required_present=True,
        optional_present_count=optional_present,
        optional_total_count=2,
        provenance=prov,
    )
    observed = {
        "cpu_utilization_mean_pct": round(cpu_mean, 4),
        "gpu_sm_utilization_mean_pct": round(sm_mean, 4),
        "requests_running_max": running_max,
        "client_queue_delay_ms_max": client_q_max,
    }
    thresholds = {
        "high_cpu_pct": high_cpu_pct,
        "low_gpu_sm_pct": low_gpu_sm_pct,
        "confidence_category": conf,
        "observed": observed,
    }

    has_active_work = (running_max is not None and running_max > 0) or (
        client_q_max is not None and client_q_max > 0
    )
    if cpu_mean >= high_cpu_pct and sm_mean <= low_gpu_sm_pct and has_active_work:
        next_meas = (
            "Profile host Python scheduler/tokenization (py-spy / cProfile) and separate load "
            "generator host from the inference server host."
        )
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=CPU_HOST_BOTTLENECK_CATEGORY,
            severity=FindingSeverity.MEDIUM,
            confidence=None,
            status=FindingStatus.DETECTED,
            explanation=(
                f"CPU/host-side bottleneck indicated on {benchmark_id}: host CPU averaged "
                f"{cpu_mean:.1f}% while GPU SM utilization stayed at {sm_mean:.1f}% during "
                "active request execution."
            ),
            supporting_metric_ids=[s.id for s in supporting],
            thresholds_json=thresholds,
            limitations_json=limitations,
            missing_evidence_json=[],
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=prov,
        )
    else:
        next_meas = None
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=CPU_HOST_BOTTLENECK_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED,
            explanation=(
                f"No CPU/host bottleneck indicated on {benchmark_id}: CPU mean={cpu_mean:.1f}%, "
                f"GPU SM mean={sm_mean:.1f}%, active_work_corroborated={has_active_work}."
            ),
            supporting_metric_ids=[s.id for s in supporting],
            thresholds_json=thresholds,
            limitations_json=limitations,
            missing_evidence_json=[],
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=prov,
        )

    return DiagnosticAssessment(
        rule_id="RULE_CPU_HOST_BOTTLENECK",
        finding=finding,
        categorical_confidence=conf,
        observed_values=observed,
        alternative_explanations=alternatives,
        suggested_next_measurement=next_meas,
    )


def evaluate_evidence_reliability(
    session: Session,
    benchmark_id: str,
    *,
    max_unavailable_ratio: float = 0.40,
) -> DiagnosticAssessment:
    """Flag runs with missing, non-finite, negative-counter, or mixed-provenance telemetry."""
    run = session.get(BenchmarkRun, benchmark_id)
    if run is None:
        raise ValueError(f"BenchmarkRun not found: {benchmark_id}")
    samples = session.query(MetricSample).filter_by(benchmark_id=benchmark_id).all()

    total = len(samples)
    unavailable = [s for s in samples if s.provenance == ProvenanceTag.UNAVAILABLE.value]
    invalid = _collect_invalid_samples(samples)
    provs = sorted({s.provenance for s in samples})
    mixed_sim_meas = (
        ProvenanceTag.SIMULATED.value in provs and ProvenanceTag.MEASURED.value in provs
    )

    unavail_ratio = (len(unavailable) / total) if total > 0 else 1.0
    observed = {
        "total_samples": total,
        "unavailable_samples": len(unavailable),
        "unavailable_ratio": round(unavail_ratio, 4),
        "invalid_samples": len(invalid),
        "provenance_tags_present": provs,
        "mixed_simulated_and_measured": mixed_sim_meas,
        "colocation_host_recorded": run.collector_host_id is not None,
    }
    limitations = [
        "Reliability check surfaces data-quality problems before acting on automated findings."
    ]
    alternatives = ["Partial collector startup or optional DCGM absence can add UNAVAILABLE rows."]

    if total == 0:
        next_meas = "Re-run benchmark with TelemetrySampler and vLLM /metrics enabled."
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=EVIDENCE_RELIABILITY_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.INSUFFICIENT_EVIDENCE,
            explanation=f"No MetricSample records exist for {benchmark_id}.",
            supporting_metric_ids=[],
            thresholds_json={"max_unavailable_ratio": max_unavailable_ratio, "observed": observed},
            limitations_json=limitations,
            missing_evidence_json=["metric_samples"],
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=ProvenanceTag.UNAVAILABLE,
        )
        return DiagnosticAssessment(
            rule_id="RULE_EVIDENCE_RELIABILITY",
            finding=finding,
            categorical_confidence="UNAVAILABLE",
            observed_values=observed,
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
        )

    issues: list[str] = []
    if invalid:
        issues.append(f"{len(invalid)} invalid/out-of-range/non-finite samples")
    if unavail_ratio > max_unavailable_ratio:
        issues.append(
            f"UNAVAILABLE sample ratio {unavail_ratio * 100:.1f}% exceeds "
            f"{max_unavailable_ratio * 100:.1f}%"
        )
    if mixed_sim_meas:
        issues.append("mixed SIMULATED and MEASURED provenance inside the same run")

    supporting = (invalid + unavailable + samples)[:8]
    prov = _dominant_provenance(samples)

    if issues:
        next_meas = "Inspect collector errors, invalid counter mappings, and provenance tags."
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=EVIDENCE_RELIABILITY_CATEGORY,
            severity=FindingSeverity.MEDIUM,
            confidence=None,
            status=FindingStatus.DETECTED,
            explanation=(
                f"Measurement reliability issues detected on {benchmark_id}: "
                + "; ".join(issues)
                + "."
            ),
            supporting_metric_ids=[s.id for s in supporting],
            thresholds_json={"max_unavailable_ratio": max_unavailable_ratio, "observed": observed},
            limitations_json=limitations,
            missing_evidence_json=issues,
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=prov,
        )
        conf: CategoricalConfidence = "HIGH" if prov == ProvenanceTag.MEASURED else "LOW"
    else:
        next_meas = None
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=EVIDENCE_RELIABILITY_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED,
            explanation=(
                f"Telemetry reliability checks passed on {benchmark_id} "
                f"({total} samples, {len(unavailable)} UNAVAILABLE, {len(invalid)} invalid)."
            ),
            supporting_metric_ids=[s.id for s in supporting],
            thresholds_json={"max_unavailable_ratio": max_unavailable_ratio, "observed": observed},
            limitations_json=limitations,
            missing_evidence_json=[],
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=prov,
        )
        conf = "HIGH" if prov == ProvenanceTag.MEASURED else "LOW"

    return DiagnosticAssessment(
        rule_id="RULE_EVIDENCE_RELIABILITY",
        finding=finding,
        categorical_confidence=conf,
        observed_values=observed,
        alternative_explanations=alternatives,
        suggested_next_measurement=next_meas,
    )


def run_diagnostic_suite(session: Session, benchmark_id: str) -> DiagnosticSuiteReport:
    """Run all evidence-based diagnostic rules read-only against a persisted BenchmarkRun."""
    cap_finding = diagnose_capacity_scheduler_queuing(session, benchmark_id)
    cap_conf: CategoricalConfidence = (
        "UNAVAILABLE"
        if cap_finding.status == FindingStatus.INSUFFICIENT_EVIDENCE
        else ("LOW" if cap_finding.provenance == ProvenanceTag.SIMULATED else "MEDIUM")
    )
    cap_assessment = DiagnosticAssessment(
        rule_id="RULE_CAPACITY_RELATED_SCHEDULER_QUEUING",
        finding=cap_finding,
        categorical_confidence=cap_conf,
        alternative_explanations=cap_finding.alternative_explanations or [],
        suggested_next_measurement=cap_finding.suggested_next_measurement,
    )

    assessments = [
        evaluate_evidence_reliability(session, benchmark_id),
        evaluate_gpu_compute_saturation(session, benchmark_id),
        evaluate_rule_c_memory_bandwidth_decode(session, benchmark_id),
        evaluate_kv_cache_pressure(session, benchmark_id),
        evaluate_rule_a_kv_cache_and_preemption(session, benchmark_id),
        cap_assessment,
        evaluate_rule_b_queueing_saturation(session, benchmark_id),
        evaluate_decode_vs_prefill_bottleneck(session, benchmark_id),
        evaluate_cpu_host_bottleneck(session, benchmark_id),
    ]

    provs = {a.finding.provenance for a in assessments}
    if ProvenanceTag.SIMULATED in provs:
        overall_prov = ProvenanceTag.SIMULATED
    elif ProvenanceTag.MEASURED in provs:
        overall_prov = ProvenanceTag.MEASURED
    elif ProvenanceTag.ESTIMATED in provs:
        overall_prov = ProvenanceTag.ESTIMATED
    else:
        overall_prov = ProvenanceTag.UNAVAILABLE

    warnings: list[str] = []
    if assessments[0].finding.status == FindingStatus.DETECTED:
        warnings.append(assessments[0].finding.explanation)

    return DiagnosticSuiteReport(
        benchmark_id=benchmark_id,
        overall_provenance=overall_prov,
        detected_count=sum(1 for a in assessments if a.finding.status == FindingStatus.DETECTED),
        insufficient_evidence_count=sum(
            1 for a in assessments if a.finding.status == FindingStatus.INSUFFICIENT_EVIDENCE
        ),
        healthy_count=sum(
            1
            for a in assessments
            if a.finding.status == FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED
        ),
        assessments=assessments,
        summary_warnings=warnings,
    )
