"""Hardware-aware recommendation generator grounded in persisted BottleneckFindings.

Non-negotiable rules:
- Generate recommendations ONLY from real, persisted BottleneckFinding IDs.
- Never invent percentage improvements — always use ``"Unknown — requires experiment"``.
- Validate every candidate change against the capability registry (hardware, vLLM version,
  model architecture, prefix caching defaults).
- Never silently omit blocked options when hardware-incompatible alternatives are relevant:
  surface ``status="BLOCKED"`` with explicit incompatibility rationale and alternatives.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy.orm import Session

from app.core.enums import FindingStatus, ProvenanceTag, RecommendationStatus
from app.data.models import (
    BenchmarkRun,
    BottleneckFinding,
    HardwareProfile,
    ModelSpec,
    OptimizationRecommendation,
    Workload,
)
from app.experimentation.capability_registry import (
    is_prefix_caching_default_on,
    validate_vllm_config,
)

UNKNOWN_IMPACT_TEXT = "Unknown — requires experiment"


def _candidate_specs_for_finding(
    finding: BottleneckFinding,
    *,
    hardware: HardwareProfile | None,
    model_spec: ModelSpec | None,
    workload: Workload | None,
    vllm_version: str | None,
) -> list[dict[str, Any]]:
    """Return single-dimension candidate configuration proposals for a DETECTED finding."""
    category = finding.category
    candidates: list[dict[str, Any]] = []

    if category in {"CAPACITY_RELATED_SCHEDULER_QUEUING", "KV_CACHE_PRESSURE_PREEMPTION"}:
        # 1. Single-dimension KV-cache memory fraction tuning (requires server restart).
        candidates.append(
            {
                "title": "Evaluate higher --gpu-memory-utilization budget for KV cache",
                "config": {"gpu-memory-utilization": 0.90},
                "expected_direction": (
                    "More KV-cache blocks allocated; may reduce capacity-related scheduler waiting "
                    "if current deployment runs below 0.90."
                ),
                "risks": [
                    "Baseline --gpu-memory-utilization may already be >= 0.90 if full launch "
                    "command was not recorded; verify current server flag first.",
                    "Higher VRAM allocation reduces OOM headroom for CUDA graphs and activations.",
                    "Requires server restart; test on an isolated candidate process.",
                ],
                "validation_procedure": [
                    "Confirm current baseline --gpu-memory-utilization on the running server.",
                    "Launch a separate candidate vLLM process with only this flag changed.",
                    "Run at least 3 independent repetitions with identical workload and seed.",
                    "Compare vllm_kv_cache_usage_ratio, waiting_by_reason[capacity], preemptions, "
                    "TTFT, TPOT, and peak VRAM.",
                ],
            }
        )

        # 2. Bound max-model-len to actual workload length requirement when known.
        if workload and workload.prompt_length and workload.output_length:
            target_len = max(
                512, int(((workload.prompt_length + workload.output_length) * 1.25 + 63) // 64) * 64
            )
            candidates.append(
                {
                    "title": f"Bound --max-model-len to {target_len} tokens for target workload",
                    "config": {"max-model-len": target_len},
                    "expected_direction": (
                        "Lower reserved context window can free per-sequence scheduler headroom "
                        "and reduce worst-case KV-cache reservation pressure."
                    ),
                    "risks": [
                        f"Requests exceeding {target_len} total tokens will be rejected.",
                        "Verify production traffic context distribution before reducing context.",
                        "Requires server restart.",
                    ],
                    "validation_procedure": [
                        "Verify maximum prompt + output token requirement for the workload.",
                        "Launch an isolated candidate process with only --max-model-len changed.",
                        "Run >= 3 independent repetitions and verify waiting count, errors, and "
                        "output quality.",
                    ],
                }
            )

        # 3. Scheduler concurrency bound (--max-num-seqs).
        candidates.append(
            {
                "title": "Evaluate bounded --max-num-seqs to control active KV-cache demand",
                "config": {"max-num-seqs": 64},
                "expected_direction": (
                    "Lower concurrent active sequences can reduce peak KV-cache contention and "
                    "inter-token latency tail, potentially shifting waiting time upstream."
                ),
                "risks": [
                    "May lower aggregate throughput under high offered load.",
                    "May increase queue wait time for newly arriving requests.",
                    "Requires server restart.",
                ],
                "validation_procedure": [
                    "Launch an isolated candidate process changing only --max-num-seqs.",
                    "Run >= 3 independent repetitions under matched arrival rate / concurrency.",
                    "Compare throughput, TTFT, TPOT, P95/P99 latency, and capacity waiting.",
                ],
            }
        )

        # 4. FP8 KV cache option — evaluated through compatibility registry (blocked on SM < 8.9).
        candidates.append(
            {
                "title": "Evaluate FP8 KV cache (--kv-cache-dtype fp8)",
                "config": {"kv-cache-dtype": "fp8"},
                "expected_direction": (
                    "Halves KV-cache bytes per token on supported Ada/Hopper+ GPUs, increasing "
                    "effective KV-cache block capacity."
                ),
                "risks": [
                    "Requires Ada/Hopper (SM >= 8.9) hardware support; blocked on Turing/Ampere.",
                    "KV-cache quantization can degrade output quality; mandatory quality gate.",
                    "Requires server restart.",
                ],
                "validation_procedure": [
                    "Confirm GPU compute capability >= 8.9 and supported vLLM version.",
                    "Run isolated candidate process with only --kv-cache-dtype fp8 changed.",
                    "Run >= 3 independent repetitions AND full paired quality evaluation.",
                ],
            }
        )

    elif category == "QUEUEING_SCHEDULING_SATURATION":
        candidates.append(
            {
                "title": "Evaluate tuned --max-num-batched-tokens for scheduler throughput",
                "config": {"max-num-batched-tokens": 2048},
                "expected_direction": (
                    "Adjusts token batch budget per iteration; may balance prefill latency vs. "
                    "decode throughput."
                ),
                "risks": [
                    "Larger token batches can increase ITL/TPOT jitter during long prefills.",
                    "Requires server restart.",
                ],
                "validation_procedure": [
                    "Launch isolated candidate process changing only --max-num-batched-tokens.",
                    "Run >= 3 independent open-loop repetitions at the same arrival rate.",
                    "Compare client vs. server queue delay, TTFT, TPOT, and waiting requests.",
                ],
            }
        )
        # Only note prefix caching default behavior — never recommend redundant flag!
        if is_prefix_caching_default_on(vllm_version) is False:
            candidates.append(
                {
                    "title": "Evaluate --enable-prefix-caching on pre-0.8 vLLM",
                    "config": {"enable-prefix-caching": True},
                    "expected_direction": (
                        "May reduce prefill work when production prompts share common prefixes."
                    ),
                    "risks": [
                        "No benefit for unique/non-overlapping prompt prefixes.",
                        "Small memory/hash overhead per block.",
                        "Requires server restart.",
                    ],
                    "validation_procedure": [
                        "Evaluate separately with a prefix-cache-hit workload vs unique prefixes.",
                        "Measure prefix_cache_hits_total / prefix_cache_queries_total.",
                    ],
                }
            )

    elif category == "MEMORY_BANDWIDTH_BOUND_DECODE":
        # Check native FP8 W8A8 via capability registry — blocked on SM < 8.9 (e.g., A10, T4).
        candidates.append(
            {
                "title": "Evaluate native FP8 W8A8 quantization (--quantization fp8)",
                "config": {"quantization": "fp8"},
                "expected_direction": (
                    "Reduces weight/activation bytes read per decode step on SM >= 8.9 GPUs."
                ),
                "risks": [
                    "Not natively supported on Turing (7.5) or Ampere (8.0/8.6, e.g., A10/A100).",
                    "Quantization can degrade output quality; mandatory quality evaluation.",
                    "Requires server restart and compatible model checkpoint.",
                ],
                "validation_procedure": [
                    "Verify hardware compute capability >= 8.9 first.",
                    "Run >= 3 independent repetitions and paired quality evaluation.",
                ],
            }
        )
        candidates.append(
            {
                "title": "Evaluate weight-only quantization (--quantization awq)",
                "config": {"quantization": "awq"},
                "expected_direction": (
                    "Reduces weight memory footprint and bytes read per token during decode on "
                    "compatible GPUs when paired with a verified AWQ model artifact."
                ),
                "risks": [
                    "Requires a verified pre-quantized AWQ model artifact (exact artifact and "
                    "method must be recorded).",
                    "May degrade output quality; MUST pass quality gate before acceptance.",
                    "Requires server restart.",
                ],
                "validation_procedure": [
                    "Verify matching AWQ checkpoint exists for the target model revision.",
                    "Launch isolated candidate process with recorded model artifact.",
                    "Run >= 3 repetitions AND paired baseline-vs-candidate quality evaluation.",
                ],
            }
        )

    return candidates


def _build_model_compatibility(
    model_spec: ModelSpec | None, config: dict[str, Any]
) -> dict[str, Any]:
    if model_spec is None:
        return {"status": "UNVERIFIED", "notes": ["ModelSpec not available."]}
    notes: list[str] = []
    status = "COMPATIBLE"
    quant = config.get("quantization")
    if quant in {"awq", "gptq", "awq_marlin", "gptq_marlin"}:
        status = "REQUIRES_ARTIFACT"
        notes.append(
            f"Quantization '{quant}' requires a matching pre-quantized checkpoint artifact for "
            f"'{model_spec.model_name}'."
        )
    if model_spec.num_attention_heads is None or model_spec.num_kv_heads is None:
        notes.append(
            "Attention/KV head counts are missing on ModelSpec; TP divisibility and KV-cache "
            "memory sizing cannot be fully verified."
        )
        if status == "COMPATIBLE":
            status = "UNVERIFIED"
    return {
        "status": status,
        "model_name": model_spec.model_name,
        "model_revision": model_spec.model_revision,
        "weight_dtype": model_spec.weight_dtype,
        "kv_dtype": model_spec.kv_dtype,
        "notes": notes,
    }


def generate_recommendations_for_findings(
    session: Session,
    finding_ids: Sequence[str],
    *,
    available_gpu_count: int = 1,
    persist: bool = True,
) -> list[OptimizationRecommendation]:
    """Generate hardware-aware recommendations ONLY from persisted DETECTED BottleneckFindings."""
    if not finding_ids:
        raise ValueError("At least one persisted BottleneckFinding ID is required.")

    unique_ids = list(dict.fromkeys(finding_ids))
    findings: list[BottleneckFinding] = []
    for fid in unique_ids:
        row = session.get(BottleneckFinding, fid)
        if row is None:
            raise ValueError(f"BottleneckFinding not found: {fid}")
        findings.append(row)

    results: list[OptimizationRecommendation] = []
    for finding in findings:
        if finding.status != FindingStatus.DETECTED.value:
            continue
        if not finding.supporting_metric_ids:
            raise ValueError(
                f"Finding {finding.id} has no supporting_metric_ids; refusing to recommend."
            )

        run = session.get(BenchmarkRun, finding.benchmark_id)
        if run is None:
            raise ValueError(f"BenchmarkRun not found for finding {finding.id}")

        hardware = session.get(HardwareProfile, run.hardware_profile_id)
        model_spec = session.get(ModelSpec, run.model_spec_id)
        workload = session.get(Workload, run.workload_id)
        vllm_version = run.vllm_version

        proposals = _candidate_specs_for_finding(
            finding,
            hardware=hardware,
            model_spec=model_spec,
            workload=workload,
            vllm_version=vllm_version,
        )

        for prop in proposals:
            validation = validate_vllm_config(
                prop["config"],
                hardware=hardware,
                model_spec=model_spec,
                vllm_version=vllm_version,
                available_gpu_count=available_gpu_count,
            )
            hw_compat = {
                "status": validation.compatibility_status,
                "gpu_model": hardware.gpu_model if hardware else None,
                "compute_capability_checked": validation.compute_capability_checked,
                "compute_capability_source": validation.compute_capability_source,
                "memory_capacity_gb": hardware.memory_capacity_gb if hardware else None,
                "blocking_reasons": validation.blocking_reasons,
                "warnings": validation.warnings,
                "compatible_alternatives": validation.compatible_alternatives,
            }
            vllm_compat = {
                "vllm_version": vllm_version,
                "version_verified": validation.vllm_version_verified,
                "prefix_caching_default_on": is_prefix_caching_default_on(vllm_version),
                "issues": [i.model_dump() for i in validation.issues],
            }
            model_compat = _build_model_compatibility(model_spec, prop["config"])
            evidence_summary = {
                "finding_id": finding.id,
                "finding_category": finding.category,
                "finding_status": finding.status,
                "finding_provenance": finding.provenance,
                "supporting_metric_ids": list(finding.supporting_metric_ids),
                "explanation": finding.explanation,
                "limitations": finding.limitations_json,
                "missing_evidence": finding.missing_evidence_json,
            }

            rec_status = (
                RecommendationStatus.BLOCKED.value
                if not validation.compatible
                else RecommendationStatus.PROPOSED.value
            )
            rec = OptimizationRecommendation(
                baseline_benchmark_id=run.id,
                finding_ids_json=[finding.id],
                category=finding.category,
                title=prop["title"],
                evidence_summary_json=evidence_summary,
                suggested_config_change_json=validation.normalized_config or prop["config"],
                hardware_compatibility_json=hw_compat,
                vllm_compatibility_json=vllm_compat,
                model_compatibility_json=model_compat,
                requires_restart=validation.requires_restart,
                expected_direction=prop["expected_direction"],
                estimated_performance_impact=UNKNOWN_IMPACT_TEXT,
                risks_json=prop["risks"],
                validation_procedure_json=prop["validation_procedure"],
                status=rec_status,
                provenance=ProvenanceTag.ESTIMATED.value,
            )
            if persist:
                session.add(rec)
            results.append(rec)

    if persist and results:
        session.commit()
        for rec in results:
            session.refresh(rec)
    return results
