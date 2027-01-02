"""Trace-supported diagnostic rules (Rule A, Rule B, Rule C) with coverage-based confidence.

HARD BOUNDARY RULE:
Consumes ONLY persisted normalized records (`BenchmarkRun`, `MetricSample`,
`HardwareProfile`, `ModelSpec`, `Workload`). Never imports ``app.measurement``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.core.enums import FindingSeverity, FindingStatus, ProvenanceTag
from app.data.models import BenchmarkRun, MetricSample
from app.data.schemas import BottleneckFindingCreate

RULE_A_CATEGORY = "KV_CACHE_PRESSURE_AND_PREEMPTION"
RULE_B_CATEGORY = "QUEUEING_AND_SCHEDULING_SATURATION"
RULE_C_CATEGORY = "MEMORY_BANDWIDTH_BOUND_DECODE"

_PREFERRED_TS_SOURCES = frozenset({"colab_vllm_telemetry", "vllm_metrics"})
CategoricalConfidence = Literal["HIGH", "MEDIUM", "LOW", "UNAVAILABLE"]


class DiagnosticAssessment(BaseModel):
    """Rich evidence-linked diagnostic output wrapping BottleneckFindingCreate."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    finding: BottleneckFindingCreate
    categorical_confidence: CategoricalConfidence
    observed_values: dict[str, Any] = Field(default_factory=dict)
    alternative_explanations: list[str] = Field(default_factory=list)
    suggested_next_measurement: str | None = None


def _select_samples(
    samples: Sequence[MetricSample],
    metric_name: str,
    *,
    reason_filter: str | None = None,
    expected_unit: str | None = None,
) -> list[MetricSample]:
    matches = [
        s
        for s in samples
        if s.metric_name == metric_name
        and (expected_unit is None or s.unit == expected_unit)
        and s.provenance != ProvenanceTag.UNAVAILABLE.value
        and s.value is not None
        and math.isfinite(s.value)
        and (
            reason_filter is None
            or (isinstance(s.labels_json, dict) and s.labels_json.get("reason") == reason_filter)
        )
    ]
    preferred = [s for s in matches if s.source in _PREFERRED_TS_SOURCES]
    return sorted(preferred if preferred else matches, key=lambda s: (s.timestamp, s.id))


def _select_first_available(
    samples: Sequence[MetricSample],
    metric_names: Sequence[str],
    *,
    expected_unit: str | None = None,
) -> list[MetricSample]:
    """Return samples for the first matching canonical name preserving unit semantics."""
    for name in metric_names:
        found = _select_samples(samples, name, expected_unit=expected_unit)
        if found:
            return found
    return []


def _pick_ids(samples: Sequence[MetricSample]) -> list[str]:
    if not samples:
        return []
    picks = [
        samples[0],
        min(samples, key=lambda s: s.value if s.value is not None else float("inf")),
        max(samples, key=lambda s: s.value if s.value is not None else float("-inf")),
        samples[-1],
    ]
    out: list[str] = []
    seen: set[str] = set()
    for s in picks:
        if s.id not in seen:
            seen.add(s.id)
            out.append(s.id)
    return out


def _dominant_provenance(samples: Sequence[MetricSample]) -> ProvenanceTag:
    tags = {s.provenance for s in samples}
    if ProvenanceTag.SIMULATED.value in tags:
        return ProvenanceTag.SIMULATED
    if ProvenanceTag.MEASURED.value in tags:
        return ProvenanceTag.MEASURED
    if ProvenanceTag.ESTIMATED.value in tags:
        return ProvenanceTag.ESTIMATED
    return ProvenanceTag.UNAVAILABLE


def _coverage_confidence(
    *,
    all_required_present: bool,
    optional_present_count: int,
    optional_total_count: int,
    provenance: ProvenanceTag,
) -> CategoricalConfidence:
    if not all_required_present or provenance == ProvenanceTag.UNAVAILABLE:
        return "UNAVAILABLE"
    if provenance == ProvenanceTag.SIMULATED:
        return "LOW"
    if optional_total_count > 0 and optional_present_count == optional_total_count:
        return "HIGH"
    if optional_present_count > 0:
        return "MEDIUM"
    return "LOW"


def evaluate_rule_a_kv_cache_and_preemption(
    session: Session,
    benchmark_id: str,
) -> DiagnosticAssessment:
    """Rule A: require direct preemption counter evidence before diagnosing preemption.

    Never infers preemption from VRAM usage alone or from histogram sample counts.
    """
    run = session.get(BenchmarkRun, benchmark_id)
    if run is None:
        raise ValueError(f"BenchmarkRun not found: {benchmark_id}")
    samples = session.query(MetricSample).filter_by(benchmark_id=benchmark_id).all()

    kv_samples = _select_samples(samples, "vllm_kv_cache_usage_ratio")
    preempt_samples = _select_samples(samples, "vllm_preemptions_total")
    cap_wait_samples = _select_samples(
        samples, "vllm_requests_waiting_by_reason", reason_filter="capacity"
    )
    running_samples = _select_samples(samples, "vllm_requests_running")
    vram_samples = _select_samples(samples, "gpu_vram_used_mib") or _select_samples(
        samples, "gpu_vram_used_bytes"
    )

    missing: list[str] = []
    if not kv_samples:
        missing.append("vllm_kv_cache_usage_ratio")
    if not preempt_samples:
        missing.append("vllm_preemptions_total")

    alternatives = [
        (
            "High KV-cache usage may reflect vLLM pre-allocation or long sequence retention "
            "without eviction."
        ),
        "Admission queueing may hold waiting requests back before preemption is triggered.",
    ]
    limitations = [
        "Preemption is NEVER inferred from VRAM usage alone or histogram count.",
        "Positive preemption detection strictly requires measured preemption counter delta > 0.",
    ]

    if missing:
        next_meas = "Scrape vllm:kv_cache_usage_perc and vllm:num_preemptions_total during the run."
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=RULE_A_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.INSUFFICIENT_EVIDENCE,
            explanation=(
                f"Insufficient evidence for KV-cache preemption diagnosis on {benchmark_id}. "
                f"Missing required signals: {', '.join(missing)}."
            ),
            supporting_metric_ids=[],
            thresholds_json={
                "requires_preemption_counter_delta_gt": 0.0,
                "confidence_category": "UNAVAILABLE",
            },
            limitations_json=limitations,
            missing_evidence_json=missing,
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=ProvenanceTag.UNAVAILABLE,
        )
        return DiagnosticAssessment(
            rule_id="RULE_A_KV_CACHE_PRESSURE_AND_PREEMPTION",
            finding=finding,
            categorical_confidence="UNAVAILABLE",
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
        )

    preempt_vals = [float(s.value) for s in preempt_samples if s.value is not None]
    preempt_delta = max(preempt_vals) - min(preempt_vals)
    kv_vals = [float(s.value) for s in kv_samples if s.value is not None]
    cap_wait_max = max(
        (float(s.value) for s in cap_wait_samples if s.value is not None), default=None
    )
    run_max = max((float(s.value) for s in running_samples if s.value is not None), default=None)

    supporting_objs: list[MetricSample] = []
    seen_ids: set[str] = set()
    for grp in (kv_samples, preempt_samples, cap_wait_samples, running_samples, vram_samples):
        for sid in _pick_ids(grp):
            if sid not in seen_ids:
                seen_ids.add(sid)
                supporting_objs.append(next(x for x in grp if x.id == sid))

    prov = _dominant_provenance(supporting_objs)
    optional_present = sum(1 for g in (cap_wait_samples, running_samples, vram_samples) if g)
    conf = _coverage_confidence(
        all_required_present=True,
        optional_present_count=optional_present,
        optional_total_count=3,
        provenance=prov,
    )
    observed = {
        "kv_cache_usage_ratio_max": round(max(kv_vals), 6),
        "kv_cache_usage_ratio_min": round(min(kv_vals), 6),
        "preemption_counter_min": min(preempt_vals),
        "preemption_counter_max": max(preempt_vals),
        "preemption_counter_delta": preempt_delta,
        "capacity_waiting_max": cap_wait_max,
        "requests_running_max": run_max,
    }
    thresholds = {
        "preemption_counter_delta_gt": 0.0,
        "confidence_category": conf,
        "observed": observed,
    }

    if preempt_delta > 0.0:
        next_meas = (
            "Profile request token lengths and test --gpu-memory-utilization / "
            "--max-model-len in export mode."
        )
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=RULE_A_CATEGORY,
            severity=FindingSeverity.HIGH,
            confidence=None,
            status=FindingStatus.DETECTED,
            explanation=(
                f"Actual KV-cache preemption detected on {benchmark_id}: measured "
                f"vllm_preemptions_total increased by {preempt_delta:.1f} while "
                f"kv_cache_usage_ratio peaked at {max(kv_vals):.4f}."
            ),
            supporting_metric_ids=[s.id for s in supporting_objs],
            thresholds_json=thresholds,
            limitations_json=limitations,
            missing_evidence_json=[],
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=prov,
        )
    else:
        next_meas = (
            "If validating preemption behavior, increase concurrent token demand or reduce "
            "memory budget on an isolated candidate server."
        )
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=RULE_A_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED,
            explanation=(
                f"No KV-cache preemption detected on {benchmark_id}: measured "
                f"vllm_preemptions_total delta is 0.0 (peak kv_cache_usage_ratio="
                f"{max(kv_vals):.4f}). High KV-cache or VRAM usage alone does not prove eviction."
            ),
            supporting_metric_ids=[s.id for s in supporting_objs],
            thresholds_json=thresholds,
            limitations_json=limitations,
            missing_evidence_json=[],
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=prov,
        )

    return DiagnosticAssessment(
        rule_id="RULE_A_KV_CACHE_PRESSURE_AND_PREEMPTION",
        finding=finding,
        categorical_confidence=conf,
        observed_values=observed,
        alternative_explanations=alternatives,
        suggested_next_measurement=next_meas,
    )


def evaluate_rule_b_queueing_saturation(
    session: Session,
    benchmark_id: str,
    *,
    server_waiting_min: float = 1.0,
    min_positive_ticks: int = 1,
    client_queue_delay_ms_threshold: float = 5.0,
) -> DiagnosticAssessment:
    """Rule B: distinguish client-side queueing/drops from server-side waiting queues."""
    run = session.get(BenchmarkRun, benchmark_id)
    if run is None:
        raise ValueError(f"BenchmarkRun not found: {benchmark_id}")
    samples = session.query(MetricSample).filter_by(benchmark_id=benchmark_id).all()

    wait_samples = _select_samples(samples, "vllm_requests_waiting")
    cap_wait = _select_samples(samples, "vllm_requests_waiting_by_reason", reason_filter="capacity")
    def_wait = _select_samples(samples, "vllm_requests_waiting_by_reason", reason_filter="deferred")
    run_samples = _select_samples(samples, "vllm_requests_running")
    client_q = _select_samples(samples, "client_queue_delay_ms.max") or _select_samples(
        samples, "client_queue_delay_ms.mean"
    )
    dropped = _select_samples(samples, "dropped_rate")
    ttft = _select_first_available(
        samples, ("ttft_ms.mean", "client_ttft_mean_ms"), expected_unit="ms"
    )
    tpot = _select_first_available(
        samples, ("tpot_ms.mean", "client_tpot_mean_ms"), expected_unit="ms"
    )

    has_server_path = bool(wait_samples or cap_wait or def_wait)
    has_client_path = bool(client_q or dropped or run.target_arrival_rate_rps is not None)

    missing: list[str] = []
    if not has_server_path and not has_client_path:
        missing.extend(["vllm_requests_waiting", "client_queue_delay_ms"])
    if not ttft:
        missing.append("ttft_ms.mean|client_ttft_mean_ms")
    if not tpot:
        missing.append("tpot_ms.mean|client_tpot_mean_ms")

    alternatives = [
        (
            "Closed-loop burst dispatch above server admission limits naturally populates "
            "waiting queues."
        ),
        (
            "Client BLOCK overload policy introduces local scheduling delay distinct from "
            "server queueing."
        ),
    ]
    limitations = [
        "TTFT vs. TPOT ratio is used only as supporting evidence when streaming latencies exist.",
        "Client-side queue delay and server-side waiting requests are never conflated.",
    ]

    if not has_server_path and not has_client_path:
        next_meas = (
            "Capture open-loop arrival/dispatch rates, client queue delay, "
            "and vLLM waiting metrics."
        )
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=RULE_B_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.INSUFFICIENT_EVIDENCE,
            explanation=(
                "Insufficient evidence to evaluate queueing/scheduling saturation on "
                f"{benchmark_id}."
            ),
            supporting_metric_ids=[],
            thresholds_json={"confidence_category": "UNAVAILABLE"},
            limitations_json=limitations,
            missing_evidence_json=missing,
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=ProvenanceTag.UNAVAILABLE,
        )
        return DiagnosticAssessment(
            rule_id="RULE_B_QUEUEING_AND_SCHEDULING_SATURATION",
            finding=finding,
            categorical_confidence="UNAVAILABLE",
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
        )

    eff_wait_samples = wait_samples or cap_wait
    server_pos = [
        s for s in eff_wait_samples if s.value is not None and s.value >= server_waiting_min
    ]
    server_queueing = len(server_pos) >= min_positive_ticks

    client_q_max = max((float(s.value) for s in client_q if s.value is not None), default=None)
    dropped_max = max((float(s.value) for s in dropped if s.value is not None), default=None)
    client_queueing = (
        client_q_max is not None and client_q_max > client_queue_delay_ms_threshold
    ) or (dropped_max is not None and dropped_max > 0.0)

    ttft_val = float(ttft[-1].value) if ttft and ttft[-1].value is not None else None
    tpot_val = float(tpot[-1].value) if tpot and tpot[-1].value is not None else None
    ttft_to_tpot_ratio = (
        round(ttft_val / tpot_val, 3)
        if (ttft_val is not None and tpot_val and tpot_val > 0)
        else None
    )

    supporting_objs: list[MetricSample] = []
    seen: set[str] = set()
    for grp in (eff_wait_samples, cap_wait, def_wait, run_samples, client_q, dropped, ttft, tpot):
        for sid in _pick_ids(grp):
            if sid not in seen:
                seen.add(sid)
                supporting_objs.append(next(x for x in grp if x.id == sid))

    prov = _dominant_provenance(supporting_objs)
    optional_present = sum(1 for flag in (bool(ttft), bool(tpot), bool(run_samples)) if flag)
    conf = _coverage_confidence(
        all_required_present=True,
        optional_present_count=optional_present,
        optional_total_count=3,
        provenance=prov,
    )
    observed = {
        "server_queueing_detected": server_queueing,
        "server_waiting_positive_ticks": len(server_pos),
        "server_waiting_max": (
            max((float(s.value) for s in eff_wait_samples if s.value is not None), default=None)
        ),
        "deferred_waiting_max": (
            max((float(s.value) for s in def_wait if s.value is not None), default=None)
        ),
        "client_queueing_detected": client_queueing,
        "client_queue_delay_ms_max": client_q_max,
        "dropped_rate_max": dropped_max,
        "target_arrival_rate_rps": run.target_arrival_rate_rps,
        "actual_dispatch_rate_rps": run.actual_dispatch_rate_rps,
        "ttft_to_tpot_ratio": ttft_to_tpot_ratio,
    }
    thresholds = {
        "server_waiting_min": server_waiting_min,
        "min_positive_ticks": min_positive_ticks,
        "client_queue_delay_ms_threshold": client_queue_delay_ms_threshold,
        "confidence_category": conf,
        "observed": observed,
    }

    if server_queueing or client_queueing:
        sides = []
        if server_queueing:
            sides.append(f"server-side waiting (max={observed['server_waiting_max']})")
        if client_queueing:
            sides.append(
                f"client-side overload (queue_delay_max_ms={client_q_max}, "
                f"dropped_rate={dropped_max})"
            )
        ratio_note = (
            f" Supporting TTFT/TPOT ratio={ttft_to_tpot_ratio}."
            if ttft_to_tpot_ratio is not None
            else " Streaming TTFT/TPOT unavailable."
        )
        next_meas = "Run an open-loop arrival-rate sweep capturing streaming TTFT and TPOT."
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=RULE_B_CATEGORY,
            severity=FindingSeverity.MEDIUM,
            confidence=None,
            status=FindingStatus.DETECTED,
            explanation=(
                f"Queueing/scheduling saturation detected on {benchmark_id}: "
                + " and ".join(sides)
                + "."
                + ratio_note
            ),
            supporting_metric_ids=[s.id for s in supporting_objs],
            thresholds_json=thresholds,
            limitations_json=limitations,
            missing_evidence_json=missing,
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=prov,
        )
    else:
        next_meas = None
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=RULE_B_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED,
            explanation=(
                f"No significant client-side or server-side queueing detected on {benchmark_id}."
            ),
            supporting_metric_ids=[s.id for s in supporting_objs],
            thresholds_json=thresholds,
            limitations_json=limitations,
            missing_evidence_json=missing,
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=prov,
        )

    return DiagnosticAssessment(
        rule_id="RULE_B_QUEUEING_AND_SCHEDULING_SATURATION",
        finding=finding,
        categorical_confidence=conf,
        observed_values=observed,
        alternative_explanations=alternatives,
        suggested_next_measurement=next_meas,
    )


def evaluate_rule_c_memory_bandwidth_decode(
    session: Session,
    benchmark_id: str,
    *,
    min_bw_utilization_ratio: float = 0.70,
    max_sm_util_pct: float = 75.0,
) -> DiagnosticAssessment:
    """Rule C: require achieved DRAM bandwidth (GB/s) vs theoretical peak.

    NVML memory-controller utilization % alone is strictly insufficient.
    """
    run = session.get(BenchmarkRun, benchmark_id)
    if run is None:
        raise ValueError(f"BenchmarkRun not found: {benchmark_id}")
    samples = session.query(MetricSample).filter_by(benchmark_id=benchmark_id).all()

    raw_achieved_bw = _select_samples(samples, "dram_bandwidth_achieved_gbps", expected_unit="GB/s")
    # Isolate Rule C from raw per-kernel NCU parser records (even via alternate import paths).
    achieved_bw = [
        s
        for s in raw_achieved_bw
        if (
            s.labels_json.get("record_role") == "canonical_aggregate"
            if isinstance(s.labels_json, dict)
            and (
                s.source == "nsight_compute"
                or "ncu_invocation_id" in s.labels_json
                or "kernel_name" in s.labels_json
                or s.labels_json.get("record_role") in {"per_kernel", "per_kernel_unavailable"}
            )
            else s.source != "nsight_compute"
        )
    ]
    # Never average multiple canonical NCU replay rows as independent observations.
    ncu_canonical_rows = [s for s in achieved_bw if s.source == "nsight_compute"]
    ambiguous_multiple_ncu = len(ncu_canonical_rows) > 1
    if ambiguous_multiple_ncu:
        achieved_bw = []
    sm_util = _select_samples(samples, "gpu_sm_utilization_pct")
    dcgm_dram = _select_samples(samples, "gpu_dcgm_dram_active_ratio")
    nvml_mem = _select_samples(samples, "gpu_nvml_memory_controller_utilization_pct")
    peak_bw = run.hardware_profile.peak_memory_bandwidth_gbps if run.hardware_profile else None

    missing: list[str] = []
    if not achieved_bw:
        missing.append("dram_bandwidth_achieved_gbps")
    if peak_bw is None or peak_bw <= 0:
        missing.append("hardware_profile.peak_memory_bandwidth_gbps")
    if not sm_util:
        missing.append("gpu_sm_utilization_pct")

    limitations = [
        "NVML memory-controller utilization % is activity %, NOT achieved DRAM bandwidth in GB/s.",
        "DCGM DRAM_ACTIVE is a corroborating cycle-activity signal only, NOT achieved GB/s.",
        "Requires validated profiler counters for dram_bandwidth_achieved_gbps.",
    ]
    alternatives = [
        (
            "Small-batch kernel launch latency or CPU scheduling stalls can produce low "
            "SM utilization."
        ),
        "High NVML memory-controller % can occur during uncoalesced low-throughput accesses.",
    ]

    if missing:
        next_meas = (
            "Collect achieved DRAM bytes/sec using validated Nsight Compute / hardware "
            "profiler counters and populate verified peak_memory_bandwidth_gbps."
        )
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=RULE_C_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.INSUFFICIENT_EVIDENCE,
            explanation=(
                "Insufficient evidence to diagnose memory-bandwidth-bound decode on "
                f"{benchmark_id}. Missing required evidence: {', '.join(missing)}. "
                "NVML memory-controller utilization alone is insufficient."
            ),
            supporting_metric_ids=[],
            thresholds_json={
                "min_bw_utilization_ratio": min_bw_utilization_ratio,
                "max_sm_util_pct": max_sm_util_pct,
                "confidence_category": "UNAVAILABLE",
                "nvml_mem_ctrl_samples_seen_not_substituted": len(nvml_mem),
                "dcgm_dram_active_samples_seen": len(dcgm_dram),
            },
            limitations_json=limitations,
            missing_evidence_json=missing,
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=ProvenanceTag.UNAVAILABLE,
        )
        return DiagnosticAssessment(
            rule_id="RULE_C_MEMORY_BANDWIDTH_BOUND_DECODE",
            finding=finding,
            categorical_confidence="UNAVAILABLE",
            observed_values={
                "achieved_dram_bandwidth_samples": len(achieved_bw),
                "peak_memory_bandwidth_gbps": peak_bw,
                "nvml_mem_ctrl_samples": len(nvml_mem),
                "dcgm_dram_active_samples": len(dcgm_dram),
            },
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
        )

    assert peak_bw is not None
    bw_vals = [float(s.value) for s in achieved_bw if s.value is not None]
    sm_vals = [float(s.value) for s in sm_util if s.value is not None]
    mean_bw = sum(bw_vals) / len(bw_vals)
    mean_sm = sum(sm_vals) / len(sm_vals)
    bw_ratio = mean_bw / peak_bw
    dcgm_mean = (
        sum(float(s.value) for s in dcgm_dram if s.value is not None) / len(dcgm_dram)
        if dcgm_dram
        else None
    )

    supporting_objs = []
    seen: set[str] = set()
    for grp in (achieved_bw, sm_util, dcgm_dram):
        for sid in _pick_ids(grp):
            if sid not in seen:
                seen.add(sid)
                supporting_objs.append(next(x for x in grp if x.id == sid))

    prov = _dominant_provenance(supporting_objs)
    conf = _coverage_confidence(
        all_required_present=True,
        optional_present_count=1 if dcgm_dram else 0,
        optional_total_count=1,
        provenance=prov,
    )
    observed = {
        "achieved_dram_bandwidth_mean_gbps": round(mean_bw, 4),
        "peak_memory_bandwidth_gbps": peak_bw,
        "bandwidth_utilization_ratio": round(bw_ratio, 4),
        "gpu_sm_utilization_mean_pct": round(mean_sm, 4),
        "dcgm_dram_active_mean_ratio": round(dcgm_mean, 4) if dcgm_mean is not None else None,
    }
    thresholds = {
        "min_bw_utilization_ratio": min_bw_utilization_ratio,
        "max_sm_util_pct": max_sm_util_pct,
        "confidence_category": conf,
        "observed": observed,
    }

    if bw_ratio >= min_bw_utilization_ratio and mean_sm <= max_sm_util_pct:
        next_meas = (
            "Evaluate decode batch size sweep or weight/KV precision options in export mode."
        )
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=RULE_C_CATEGORY,
            severity=FindingSeverity.HIGH,
            confidence=None,
            status=FindingStatus.DETECTED,
            explanation=(
                f"Memory-bandwidth-bound decode detected on {benchmark_id}: achieved DRAM "
                f"bandwidth averaged {mean_bw:.2f} GB/s ({bw_ratio * 100:.1f}% of theoretical "
                f"{peak_bw:.2f} GB/s) while SM utilization averaged {mean_sm:.1f}%."
            ),
            supporting_metric_ids=[s.id for s in supporting_objs],
            thresholds_json=thresholds,
            limitations_json=limitations,
            missing_evidence_json=[],
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=prov,
        )
    elif bw_ratio >= min_bw_utilization_ratio and mean_sm > max_sm_util_pct:
        conf = "LOW"
        thresholds["confidence_category"] = conf
        next_meas = (
            "Use Nsight Compute / roofline breakdown to separate compute vs. DRAM stalls "
            "during co-saturated execution."
        )
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=RULE_C_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED,
            explanation=(
                f"Ambiguous co-saturated regime on {benchmark_id}: achieved bandwidth is high "
                f"({mean_bw:.2f}/{peak_bw:.2f} GB/s, {bw_ratio * 100:.1f}%) AND SM utilization is "
                f"also high ({mean_sm:.1f}% > {max_sm_util_pct:.1f}%). Not classified as pure "
                "memory-bandwidth-bound decode."
            ),
            supporting_metric_ids=[s.id for s in supporting_objs],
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
            category=RULE_C_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED,
            explanation=(
                f"Decode workload on {benchmark_id} did not meet memory-bandwidth-bound criteria: "
                f"achieved bandwidth={mean_bw:.2f}/{peak_bw:.2f} GB/s "
                f"({bw_ratio * 100:.1f}%), SM util={mean_sm:.1f}%."
            ),
            supporting_metric_ids=[s.id for s in supporting_objs],
            thresholds_json=thresholds,
            limitations_json=limitations,
            missing_evidence_json=[],
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
            provenance=prov,
        )

    return DiagnosticAssessment(
        rule_id="RULE_C_MEMORY_BANDWIDTH_BOUND_DECODE",
        finding=finding,
        categorical_confidence=conf,
        observed_values=observed,
        alternative_explanations=alternatives,
        suggested_next_measurement=next_meas,
    )
