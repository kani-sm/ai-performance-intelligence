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


def _histogram_mean_seconds(
    samples: Sequence[MetricSample], sum_metric: str, count_metric: str
) -> tuple[float | None, list[MetricSample]]:
    sum_samples = _select_samples(samples, sum_metric)
    cnt_samples = _select_samples(samples, count_metric)
    if not sum_samples or not cnt_samples:
        return None, []
    s_delta = float(sum_samples[-1].value or 0.0) - (
        float(sum_samples[0].value or 0.0) if len(sum_samples) > 1 else 0.0
    )
    c_delta = float(cnt_samples[-1].value or 0.0) - (
        float(cnt_samples[0].value or 0.0) if len(cnt_samples) > 1 else 0.0
    )
    # Single snapshot fallback when cumulative count > 0.
    if len(sum_samples) == 1 or len(cnt_samples) == 1 or c_delta <= 0:
        s_val = float(sum_samples[-1].value or 0.0)
        c_val = float(cnt_samples[-1].value or 0.0)
        if c_val > 0 and s_val >= 0:
            return s_val / c_val, [*sum_samples[-1:], *cnt_samples[-1:]]
        return None, []
    if s_delta >= 0 and c_delta > 0:
        return s_delta / c_delta, [sum_samples[0], sum_samples[-1], cnt_samples[0], cnt_samples[-1]]
    return None, []


def evaluate_gpu_compute_saturation(
    session: Session,
    benchmark_id: str,
    *,
    high_sm_util_pct: float = 85.0,
) -> DiagnosticAssessment:
    """Detect GPU compute saturation using SM utilization + corroborating execution signals.

    Never infers compute saturation from SM utilization alone — requires at least one
    corroborating signal (active running requests, power draw, throughput, or clocks).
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

    corroborators = [g for g in (power_samples, running_samples, tps_samples) if g]
    missing: list[str] = []
    if not sm_samples:
        missing.append("gpu_sm_utilization_pct")
    if not corroborators:
        missing.append(
            "corroborating_signal(gpu_power_watts|vllm_requests_running|output_tokens_per_sec)"
        )

    alternatives = [
        "High SM utilization can coexist with memory stalls during latency-sensitive kernels.",
        "Thermal or power throttling can pin SM activity high while lowering actual FLOP/s.",
    ]
    limitations = [
        "SM utilization alone does not measure achieved FLOP/s or Tensor Core efficiency.",
        "Requires profiler counters / roofline comparison to confirm peak compute saturation.",
    ]

    if missing:
        next_meas = (
            "Collect gpu_sm_utilization_pct alongside gpu_power_watts, active running requests, "
            "and Tensor Core profiler counters (e.g., Nsight Compute)."
        )
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=COMPUTE_SATURATION_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.INSUFFICIENT_EVIDENCE,
            explanation=(
                f"Insufficient evidence for GPU compute saturation on {benchmark_id}. "
                f"Missing: {', '.join(missing)}."
            ),
            supporting_metric_ids=[],
            thresholds_json={
                "high_sm_util_pct": high_sm_util_pct,
                "confidence_category": "UNAVAILABLE",
            },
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
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
        )

    sm_vals = [float(s.value) for s in sm_samples if s.value is not None]
    sm_mean = sum(sm_vals) / len(sm_vals)
    sm_max = max(sm_vals)
    power_mean = (
        sum(float(s.value) for s in power_samples if s.value is not None) / len(power_samples)
        if power_samples
        else None
    )
    running_max = max(
        (float(s.value) for s in running_samples if s.value is not None), default=None
    )
    peak_bw = run.hardware_profile.peak_memory_bandwidth_gbps if run.hardware_profile else None
    bw_ratio = (
        (sum(float(s.value) for s in bw_samples if s.value is not None) / len(bw_samples)) / peak_bw
        if (bw_samples and peak_bw and peak_bw > 0)
        else None
    )

    supporting = _dedupe_samples(
        [sm_samples, power_samples, running_samples, tps_samples, bw_samples]
    )
    prov = _dominant_provenance(supporting)
    optional_present = sum(
        1 for g in (power_samples, running_samples, tps_samples, bw_samples) if g
    )
    conf: CategoricalConfidence = _coverage_confidence(
        all_required_present=True,
        optional_present_count=optional_present,
        optional_total_count=4,
        provenance=prov,
    )
    if _has_unavailable_samples(samples, "gpu_sm_utilization_pct") and conf == "HIGH":
        conf = "MEDIUM"

    observed = {
        "gpu_sm_utilization_mean_pct": round(sm_mean, 4),
        "gpu_sm_utilization_max_pct": round(sm_max, 4),
        "gpu_power_mean_watts": round(power_mean, 4) if power_mean is not None else None,
        "requests_running_max": running_max,
        "bandwidth_utilization_ratio": round(bw_ratio, 4) if bw_ratio is not None else None,
    }
    thresholds = {
        "high_sm_util_pct": high_sm_util_pct,
        "confidence_category": conf,
        "observed": observed,
    }

    active_work = running_max is None or running_max > 0
    if sm_mean >= high_sm_util_pct and active_work:
        if bw_ratio is not None and bw_ratio >= 0.70:
            explanation = (
                f"High GPU SM utilization (mean={sm_mean:.1f}%, peak={sm_max:.1f}%) co-occurs with "
                f"high DRAM bandwidth utilization ({bw_ratio * 100:.1f}%) on {benchmark_id}; "
                "workload is co-saturated (compute and memory bandwidth both heavily engaged)."
            )
            conf = "LOW" if prov != ProvenanceTag.UNAVAILABLE else "UNAVAILABLE"
            thresholds["confidence_category"] = conf
        else:
            explanation = (
                f"GPU compute saturation indicated on {benchmark_id}: SM utilization averaged "
                f"{sm_mean:.1f}% (peak={sm_max:.1f}%) with active corroborating telemetry."
            )
        next_meas = (
            "Evaluate tensor-parallel scaling, compatible precision options (e.g., FP8 only on "
            "SM >= 8.9), or batch-size tuning in export mode."
        )
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=COMPUTE_SATURATION_CATEGORY,
            severity=FindingSeverity.HIGH if sm_mean >= 92.0 else FindingSeverity.MEDIUM,
            confidence=None,
            status=FindingStatus.DETECTED,
            explanation=explanation,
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
            category=COMPUTE_SATURATION_CATEGORY,
            severity=FindingSeverity.INFO,
            confidence=None,
            status=FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED,
            explanation=(
                f"No GPU compute saturation detected on {benchmark_id}: SM utilization averaged "
                f"{sm_mean:.1f}% (threshold={high_sm_util_pct:.1f}%)."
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
        rule_id="RULE_GPU_COMPUTE_SATURATION",
        finding=finding,
        categorical_confidence=conf,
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

    prefill_mean_s, prefill_src = _histogram_mean_seconds(
        samples, "vllm_request_prefill_time_seconds_sum", "vllm_request_prefill_time_seconds_count"
    )
    decode_mean_s, decode_src = _histogram_mean_seconds(
        samples, "vllm_request_decode_time_seconds_sum", "vllm_request_decode_time_seconds_count"
    )

    ttft_samples = _select_samples(samples, "client_ttft_mean_ms")
    tpot_samples = _select_samples(samples, "client_tpot_mean_ms")
    wl = run.workload
    out_len = wl.output_length if (wl and wl.output_length) else None

    source_mode = "UNAVAILABLE"
    prefill_ms: float | None = None
    decode_total_ms: float | None = None
    supporting_groups: list[Sequence[MetricSample]] = []

    if (
        prefill_mean_s is not None
        and decode_mean_s is not None
        and (prefill_mean_s + decode_mean_s) > 0
    ):
        prefill_ms = prefill_mean_s * 1000.0
        decode_total_ms = decode_mean_s * 1000.0
        source_mode = "VLLM_PHASE_HISTOGRAMS"
        supporting_groups.extend([prefill_src, decode_src])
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

    if prefill_ms is None or decode_total_ms is None or (prefill_ms + decode_total_ms) <= 0:
        missing = [
            "vllm_request_prefill_time_seconds_{sum,count} & "
            "vllm_request_decode_time_seconds_{sum,count}"
            " OR (client_ttft_mean_ms + client_tpot_mean_ms + workload.output_length)"
        ]
        next_meas = (
            "Run a streaming benchmark capturing client TTFT/TPOT or enable vLLM prefill/decode "
            "phase time histograms."
        )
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
            alternative_explanations=alternatives,
            suggested_next_measurement=next_meas,
        )

    total_ms = prefill_ms + decode_total_ms
    prefill_share = prefill_ms / total_ms
    decode_share = decode_total_ms / total_ms
    supporting = _dedupe_samples(supporting_groups)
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
    thresholds = {
        "dominance_ratio_threshold": dominance_ratio_threshold,
        "confidence_category": conf,
        "observed": observed,
    }

    if dominant_phase in {"PREFILL_DOMINATED", "DECODE_DOMINATED"}:
        next_meas = (
            "For prefill-dominated runs, inspect chunked prefill & prompt caching hit rate; "
            "for decode-dominated runs, collect achieved DRAM bandwidth & sweep batch size."
        )
        finding = BottleneckFindingCreate(
            benchmark_id=benchmark_id,
            category=DECODE_VS_PREFILL_CATEGORY,
            severity=FindingSeverity.MEDIUM,
            confidence=None,
            status=FindingStatus.DETECTED,
            explanation=(
                f"Workload on {benchmark_id} is {dominant_phase} ({source_mode}): "
                f"prefill={prefill_ms:.1f} ms ({prefill_share * 100:.1f}%), "
                f"decode={decode_total_ms:.1f} ms ({decode_share * 100:.1f}%)."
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
