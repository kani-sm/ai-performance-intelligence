"""Evidence-based diagnostic for ``CAPACITY_RELATED_SCHEDULER_QUEUING``.

HARD BOUNDARY RULE:
This module consumes ONLY persisted normalized records (`BenchmarkRun`, `MetricSample`,
`HardwareProfile`, `ModelSpec`, `Workload`). It never imports ``app.measurement``,
GPU collectors, benchmark runners, or Prometheus scrapers.

Constraints:
- Never invent a universal KV-cache threshold.
- Never infer cache exhaustion, memory-bandwidth limits, or compute limits.
- Never report preemption when the measured preemption counter delta is zero.
- Never conflate deferred waiting with capacity waiting.
- Never treat observational correlation as proof of sole causality.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.core.enums import FindingSeverity, FindingStatus, ProvenanceTag
from app.data.models import BenchmarkRun, BottleneckFinding, MetricSample
from app.data.schemas import BottleneckFindingCreate

CATEGORY_CAPACITY_SCHEDULER_QUEUING = "CAPACITY_RELATED_SCHEDULER_QUEUING"
_PREFERRED_TS_SOURCES = frozenset({"colab_vllm_telemetry", "vllm_metrics"})


def _ts_key(ts: datetime) -> str:
    return ts.isoformat()


def _select_time_series(
    samples: Sequence[MetricSample],
    metric_name: str,
    *,
    reason_filter: str | None = None,
) -> list[MetricSample]:
    """Select finite non-UNAVAILABLE time-series samples (prefer live telemetry over snapshots)."""
    candidates = [
        s
        for s in samples
        if s.metric_name == metric_name
        and s.provenance != ProvenanceTag.UNAVAILABLE.value
        and s.value is not None
        and (
            reason_filter is None
            or (isinstance(s.labels_json, dict) and s.labels_json.get("reason") == reason_filter)
        )
    ]
    preferred = [s for s in candidates if s.source in _PREFERRED_TS_SOURCES]
    chosen = preferred if preferred else candidates
    return sorted(chosen, key=lambda s: (s.timestamp, s.id))


def _pick_representative_ids(samples: Sequence[MetricSample]) -> list[str]:
    """Return compact auditable sample IDs (first, min, max, last) without duplicates."""
    if not samples:
        return []
    picks = [
        samples[0],
        min(samples, key=lambda s: s.value if s.value is not None else float("inf")),
        max(samples, key=lambda s: s.value if s.value is not None else float("-inf")),
        samples[-1],
    ]
    seen: set[str] = set()
    result: list[str] = []
    for item in picks:
        if item.id not in seen:
            seen.add(item.id)
            result.append(item.id)
    return result


def _dominant_provenance(samples: Sequence[MetricSample]) -> ProvenanceTag:
    tags = {s.provenance for s in samples}
    if ProvenanceTag.SIMULATED.value in tags:
        return ProvenanceTag.SIMULATED
    if ProvenanceTag.MEASURED.value in tags:
        return ProvenanceTag.MEASURED
    if ProvenanceTag.ESTIMATED.value in tags:
        return ProvenanceTag.ESTIMATED
    return ProvenanceTag.UNAVAILABLE


def diagnose_capacity_scheduler_queuing(
    session: Session,
    benchmark_id: str,
) -> BottleneckFindingCreate:
    """Evaluate persisted evidence for ``CAPACITY_RELATED_SCHEDULER_QUEUING``."""
    run = session.get(BenchmarkRun, benchmark_id)
    if run is None:
        raise ValueError(f"BenchmarkRun not found: {benchmark_id}")

    samples = session.query(MetricSample).filter_by(benchmark_id=benchmark_id).all()

    kv_samples = _select_time_series(samples, "vllm_kv_cache_usage_ratio")
    running_samples = _select_time_series(samples, "vllm_requests_running")
    waiting_samples = _select_time_series(samples, "vllm_requests_waiting")
    cap_wait_samples = _select_time_series(
        samples, "vllm_requests_waiting_by_reason", reason_filter="capacity"
    )
    def_wait_samples = _select_time_series(
        samples, "vllm_requests_waiting_by_reason", reason_filter="deferred"
    )
    preempt_samples = _select_time_series(samples, "vllm_preemptions_total")

    missing_evidence: list[str] = []
    if not kv_samples:
        missing_evidence.append("vllm_kv_cache_usage_ratio")
    if not running_samples:
        missing_evidence.append("vllm_requests_running")
    if not cap_wait_samples:
        missing_evidence.append("vllm_requests_waiting_by_reason[reason=capacity]")
    if not preempt_samples:
        missing_evidence.append("vllm_preemptions_total")

    # Surface additional context gaps honestly (do not block if core 4 are present).
    context_gaps: list[str] = []
    if not def_wait_samples:
        context_gaps.append("vllm_requests_waiting_by_reason[reason=deferred]")
    if run.collector_host_id is None:
        context_gaps.append("collector_host_id")
    if run.full_vllm_launch_command is None:
        context_gaps.append("full_vllm_launch_command")
    has_ttft = any(
        s.metric_name in {"ttft_ms.mean", "client_ttft_mean_ms"}
        and s.unit == "ms"
        and s.provenance != ProvenanceTag.UNAVAILABLE.value
        and s.value is not None
        and math.isfinite(s.value)
        for s in samples
    )
    if not has_ttft:
        context_gaps.append("ttft_ms.mean|client_ttft_mean_ms")

    base_limitations = [
        "No universal KV-cache utilization threshold is asserted or applied.",
        (
            "This diagnostic does not prove KV-cache exhaustion, memory-bandwidth limits, "
            "or compute limits."
        ),
        (
            "Observational correlation between KV-cache usage and capacity waiting does not "
            "prove sole causality."
        ),
        (
            "Preemption is never inferred from histogram sample counts or when the counter "
            "delta is zero."
        ),
        "Deferred waiting is tracked strictly separately from capacity waiting.",
    ]

    model_name = run.model_spec.model_name if run.model_spec else "unknown_model"
    gpu_model = run.hardware_profile.gpu_model if run.hardware_profile else "unknown_gpu"
    context_desc = (
        f"model={model_name}, gpu={gpu_model}, experiment={run.experiment_id or 'unspecified'}, "
        f"configuration={run.configuration_label or 'unspecified'}, "
        f"concurrency={run.concurrency if run.concurrency is not None else 'unknown'}"
    )

    if missing_evidence:
        return BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=CATEGORY_CAPACITY_SCHEDULER_QUEUING,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.INSUFFICIENT_EVIDENCE,
            explanation=(
                f"Insufficient persisted evidence to evaluate capacity-related scheduler queuing "
                f"for {run.id} ({context_desc}). Missing required signals: "
                f"{', '.join(missing_evidence)}."
            ),
            supporting_metric_ids=[],
            thresholds_json={
                "rule": "requires_kv_usage_running_capacity_waiting_and_preemption_counter",
                "universal_kv_threshold_applied": False,
            },
            limitations_json=base_limitations,
            missing_evidence_json=missing_evidence + context_gaps,
            provenance=ProvenanceTag.UNAVAILABLE,
        )

    kv_by_ts = {_ts_key(s.timestamp): s for s in kv_samples}
    cap_positive = [s for s in cap_wait_samples if s.value is not None and s.value > 0.0]
    def_positive = [s for s in def_wait_samples if s.value is not None and s.value > 0.0]

    co_observed_kv = [
        kv_by_ts[_ts_key(s.timestamp)] for s in cap_positive if _ts_key(s.timestamp) in kv_by_ts
    ]

    preempt_vals = [float(s.value) for s in preempt_samples if s.value is not None]
    preempt_delta = max(preempt_vals) - min(preempt_vals)
    kv_all_vals = [float(s.value) for s in kv_samples if s.value is not None]
    run_all_vals = [float(s.value) for s in running_samples if s.value is not None]
    cap_all_vals = [float(s.value) for s in cap_wait_samples if s.value is not None]
    def_all_vals = [float(s.value) for s in def_wait_samples if s.value is not None]
    wait_all_vals = [float(s.value) for s in waiting_samples if s.value is not None]

    evidence_summary: dict[str, Any] = {
        "rule": "capacity_waiting_co_observed_with_kv_usage_and_active_scheduler",
        "universal_kv_threshold_applied": False,
        "sample_counts": {
            "kv_cache_usage_ratio": len(kv_samples),
            "requests_running": len(running_samples),
            "requests_waiting": len(waiting_samples),
            "waiting_capacity": len(cap_wait_samples),
            "waiting_deferred": len(def_wait_samples),
            "preemptions_total": len(preempt_samples),
        },
        "observed": {
            "kv_cache_usage_ratio_min": round(min(kv_all_vals), 6),
            "kv_cache_usage_ratio_max": round(max(kv_all_vals), 6),
            "kv_cache_usage_during_capacity_wait_min": (
                round(min(float(s.value) for s in co_observed_kv if s.value is not None), 6)
                if co_observed_kv
                else None
            ),
            "kv_cache_usage_during_capacity_wait_max": (
                round(max(float(s.value) for s in co_observed_kv if s.value is not None), 6)
                if co_observed_kv
                else None
            ),
            "requests_running_max": max(run_all_vals),
            "requests_waiting_max": max(wait_all_vals) if wait_all_vals else None,
            "capacity_waiting_samples_positive": len(cap_positive),
            "capacity_waiting_max": max(cap_all_vals),
            "deferred_waiting_samples_positive": len(def_positive),
            "deferred_waiting_max": max(def_all_vals) if def_all_vals else None,
            "preemption_counter_min": min(preempt_vals),
            "preemption_counter_max": max(preempt_vals),
            "preemption_counter_delta": preempt_delta,
        },
    }

    supporting_objs: list[MetricSample] = []
    seen_ids: set[str] = set()
    for group in (
        kv_samples,
        running_samples,
        cap_wait_samples,
        def_wait_samples,
        preempt_samples,
        waiting_samples,
    ):
        for s_id in _pick_representative_ids(group):
            if s_id not in seen_ids:
                seen_ids.add(s_id)
                match = next((obj for obj in group if obj.id == s_id), None)
                if match is not None:
                    supporting_objs.append(match)

    supporting_ids = [s.id for s in supporting_objs]
    provenance = _dominant_provenance(supporting_objs)

    if cap_positive and co_observed_kv:
        co_kv_vals = [float(s.value) for s in co_observed_kv if s.value is not None]
        preempt_note = (
            f"Measured preemption counter delta is {preempt_delta:.1f} (preemptions occurred)."
            if preempt_delta > 0.0
            else "Measured preemption counter delta is 0.0 (no preemptions observed)."
        )
        deferred_note = (
            f"Deferred waiting reached {max(def_all_vals):.1f} requests across "
            f"{len(def_positive)} positive samples (tracked separately from capacity waiting)."
            if def_all_vals
            else "Deferred waiting counter was not exposed."
        )
        explanation = (
            f"Capacity-related scheduler queuing observed for {run.id} ({context_desc}): "
            f"waiting_by_reason[reason=capacity] was positive in {len(cap_positive)} of "
            f"{len(cap_wait_samples)} samples (max={max(cap_all_vals):.1f} requests) while "
            f"requests_running peaked at {max(run_all_vals):.1f} and kv_cache_usage_ratio "
            f"ranged from {min(co_kv_vals):.4f} to {max(co_kv_vals):.4f} during capacity waiting "
            f"(overall max={max(kv_all_vals):.4f}). {preempt_note} {deferred_note} "
            "This reflects observational correlation under the tested workload and does not prove "
            "sole causality, cache exhaustion, or memory-bandwidth/compute bottlenecks."
        )
        return BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=CATEGORY_CAPACITY_SCHEDULER_QUEUING,
            severity=FindingSeverity.HIGH if preempt_delta > 0.0 else FindingSeverity.MEDIUM,
            confidence=None,
            status=FindingStatus.DETECTED,
            explanation=explanation,
            supporting_metric_ids=supporting_ids,
            thresholds_json=evidence_summary,
            limitations_json=base_limitations,
            missing_evidence_json=context_gaps,
            provenance=provenance,
        )

    # All required signals present, no capacity waiting co-observed with KV usage.
    deferred_suffix = (
        f" Note: deferred waiting reached {max(def_all_vals):.1f} requests and is tracked "
        "separately from capacity waiting."
        if def_positive
        else ""
    )
    explanation = (
        f"No capacity-related scheduler queuing detected for {run.id} ({context_desc}): "
        f"waiting_by_reason[reason=capacity] stayed at {max(cap_all_vals):.1f} across "
        f"{len(cap_wait_samples)} samples while kv_cache_usage_ratio peaked at "
        f"{max(kv_all_vals):.4f} and preemption counter delta was {preempt_delta:.1f}."
        f"{deferred_suffix}"
    )
    return BottleneckFindingCreate(
        benchmark_id=benchmark_id,
        category=CATEGORY_CAPACITY_SCHEDULER_QUEUING,
        severity=FindingSeverity.INFO,
        confidence=None,
        status=FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED,
        explanation=explanation,
        supporting_metric_ids=supporting_ids,
        thresholds_json=evidence_summary,
        limitations_json=base_limitations,
        missing_evidence_json=context_gaps,
        provenance=provenance,
    )


def persist_finding(
    session: Session,
    finding: BottleneckFindingCreate,
) -> BottleneckFinding:
    """Persist or update a finding deterministically keyed by ``(benchmark_id, category)``."""
    existing = (
        session.query(BottleneckFinding)
        .filter_by(benchmark_id=finding.benchmark_id, category=finding.category)
        .first()
    )
    payload = finding.model_dump(mode="python")
    payload["severity"] = finding.severity.value
    payload["status"] = finding.status.value
    payload["provenance"] = finding.provenance.value

    if existing is None:
        record = BottleneckFinding(**payload)
        session.add(record)
        session.commit()
        session.refresh(record)
        return record

    for field, value in payload.items():
        setattr(existing, field, value)
    session.commit()
    session.refresh(existing)
    return existing
