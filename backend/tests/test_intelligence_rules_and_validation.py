"""Tests for Rules A/B/C, negative control, held-out validation, and real DB integration."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.enums import BenchmarkStatus, FindingStatus, ProvenanceTag
from app.data.models import BenchmarkRun, HardwareProfile, MetricSample, ModelSpec, Workload
from app.intelligence import (
    evaluate_roofline,
    evaluate_rule_a_kv_cache_and_preemption,
    evaluate_rule_b_queueing_saturation,
    evaluate_rule_c_memory_bandwidth_decode,
    validate_rule_on_splits,
)


def _seed_run(
    session: Session,
    run_id: str,
    *,
    peak_bw: float | None = None,
) -> BenchmarkRun:
    ms = ModelSpec(model_name="example/model")
    hw = HardwareProfile(
        gpu_model="Example GPU",
        peak_memory_bandwidth_gbps=peak_bw,
        hardware_spec_provenance=(
            ProvenanceTag.THEORETICAL.value if peak_bw else ProvenanceTag.UNAVAILABLE.value
        ),
    )
    wl = Workload(workload_name=f"wl-{run_id}", workload_type="text_generation")
    session.add_all([ms, hw, wl])
    session.flush()
    run = BenchmarkRun(
        id=run_id,
        workload_id=wl.id,
        model_spec_id=ms.id,
        hardware_profile_id=hw.id,
        status=BenchmarkStatus.COMPLETED.value,
        concurrency=16,
    )
    session.add(run)
    session.commit()
    return run


def _add_sample(
    session: Session,
    benchmark_id: str,
    metric_name: str,
    value: float | None,
    unit: str,
    ts: datetime,
    *,
    source: str = "unit_test",
    provenance: ProvenanceTag = ProvenanceTag.SIMULATED,
    labels: dict[str, object] | None = None,
) -> MetricSample:
    row = MetricSample(
        benchmark_id=benchmark_id,
        metric_name=metric_name,
        value=value,
        unit=unit,
        timestamp=ts,
        source=source,
        provenance=provenance.value,
        labels_json=labels,
    )
    session.add(row)
    return row


def test_rule_a_positive_negative_and_missing(db_session: Session) -> None:
    t0 = datetime(2026, 12, 28, 0, 0, 0, tzinfo=UTC)

    # Positive preemption (delta > 0)
    r_pos = _seed_run(db_session, "rule-a-pos")
    _add_sample(db_session, r_pos.id, "vllm_kv_cache_usage_ratio", 0.90, "ratio", t0)
    _add_sample(db_session, r_pos.id, "vllm_preemptions_total", 0.0, "count", t0)
    _add_sample(
        db_session,
        r_pos.id,
        "vllm_preemptions_total",
        3.0,
        "count",
        t0 + timedelta(seconds=1),
    )
    db_session.commit()
    res_pos = evaluate_rule_a_kv_cache_and_preemption(db_session, r_pos.id)
    assert res_pos.finding.status == FindingStatus.DETECTED
    assert res_pos.finding.provenance == ProvenanceTag.SIMULATED
    assert res_pos.categorical_confidence == "LOW"  # SIMULATED honesty

    # Negative (high KV cache, zero preemption delta)
    r_neg = _seed_run(db_session, "rule-a-neg")
    _add_sample(db_session, r_neg.id, "vllm_kv_cache_usage_ratio", 0.95, "ratio", t0)
    _add_sample(db_session, r_neg.id, "vllm_preemptions_total", 0.0, "count", t0)
    db_session.commit()
    res_neg = evaluate_rule_a_kv_cache_and_preemption(db_session, r_neg.id)
    assert res_neg.finding.status == FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED

    # Missing preemption counter -> INSUFFICIENT_EVIDENCE
    r_miss = _seed_run(db_session, "rule-a-miss")
    _add_sample(db_session, r_miss.id, "vllm_kv_cache_usage_ratio", 0.95, "ratio", t0)
    db_session.commit()
    res_miss = evaluate_rule_a_kv_cache_and_preemption(db_session, r_miss.id)
    assert res_miss.finding.status == FindingStatus.INSUFFICIENT_EVIDENCE
    assert res_miss.categorical_confidence == "UNAVAILABLE"


def test_rule_b_separates_client_and_server_queueing(db_session: Session) -> None:
    t0 = datetime(2026, 12, 28, 0, 0, 0, tzinfo=UTC)
    run = _seed_run(db_session, "rule-b-client")
    _add_sample(db_session, run.id, "client_queue_delay_ms.max", 35.0, "ms", t0)
    _add_sample(db_session, run.id, "dropped_rate", 0.1, "ratio", t0)
    _add_sample(db_session, run.id, "vllm_requests_waiting", 0.0, "requests", t0)
    _add_sample(db_session, run.id, "client_ttft_mean_ms", 120.0, "ms", t0)
    _add_sample(db_session, run.id, "client_tpot_mean_ms", 15.0, "ms", t0)
    db_session.commit()

    res = evaluate_rule_b_queueing_saturation(db_session, run.id)
    assert res.finding.status == FindingStatus.DETECTED
    assert res.observed_values["client_queueing_detected"] is True
    assert res.observed_values["server_queueing_detected"] is False
    assert res.observed_values["ttft_to_tpot_ratio"] == pytest.approx(8.0)

    # Actual BenchmarkRunner-emitted names (ttft_ms.mean / tpot_ms.mean) also resolve.
    run_br = _seed_run(db_session, "rule-b-br-names")
    _add_sample(db_session, run_br.id, "client_queue_delay_ms.max", 30.0, "ms", t0)
    _add_sample(db_session, run_br.id, "ttft_ms.mean", 100.0, "ms", t0)
    _add_sample(db_session, run_br.id, "tpot_ms.mean", 20.0, "ms", t0)
    db_session.commit()
    res_br = evaluate_rule_b_queueing_saturation(db_session, run_br.id)
    assert res_br.finding.status == FindingStatus.DETECTED
    assert res_br.observed_values["ttft_to_tpot_ratio"] == pytest.approx(5.0)


def test_rule_c_rejects_nvml_only_and_detects_with_profiler_counters(db_session: Session) -> None:
    t0 = datetime(2026, 12, 28, 0, 0, 0, tzinfo=UTC)

    # NVML mem-ctrl % alone -> INSUFFICIENT_EVIDENCE
    r_nvml = _seed_run(db_session, "rule-c-nvml", peak_bw=320.0)
    _add_sample(
        db_session,
        r_nvml.id,
        "gpu_nvml_memory_controller_utilization_pct",
        92.0,
        "%",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    _add_sample(
        db_session,
        r_nvml.id,
        "gpu_sm_utilization_pct",
        35.0,
        "%",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    db_session.commit()
    res_nvml = evaluate_rule_c_memory_bandwidth_decode(db_session, r_nvml.id)
    assert res_nvml.finding.status == FindingStatus.INSUFFICIENT_EVIDENCE
    assert "dram_bandwidth_achieved_gbps" in (res_nvml.finding.missing_evidence_json or [])

    # Valid profiler achieved bandwidth -> DETECTED
    r_prof = _seed_run(db_session, "rule-c-prof", peak_bw=320.0)
    _add_sample(
        db_session,
        r_prof.id,
        "dram_bandwidth_achieved_gbps",
        270.0,
        "GB/s",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    _add_sample(
        db_session,
        r_prof.id,
        "gpu_sm_utilization_pct",
        40.0,
        "%",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    _add_sample(
        db_session,
        r_prof.id,
        "gpu_dcgm_dram_active_ratio",
        0.84,
        "ratio",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    db_session.commit()
    res_prof = evaluate_rule_c_memory_bandwidth_decode(db_session, r_prof.id)
    assert res_prof.finding.status == FindingStatus.DETECTED
    assert res_prof.categorical_confidence == "HIGH"


def test_negative_control_run_e_no_false_positives(db_session: Session) -> None:
    t0 = datetime(2026, 12, 28, 0, 0, 0, tzinfo=UTC)
    run = _seed_run(db_session, "run-e-control", peak_bw=320.0)
    _add_sample(db_session, run.id, "vllm_kv_cache_usage_ratio", 0.18, "ratio", t0)
    _add_sample(db_session, run.id, "vllm_preemptions_total", 0.0, "count", t0)
    _add_sample(db_session, run.id, "vllm_requests_waiting", 0.0, "requests", t0)
    _add_sample(db_session, run.id, "vllm_requests_running", 4.0, "requests", t0)
    _add_sample(db_session, run.id, "dram_bandwidth_achieved_gbps", 90.0, "GB/s", t0)
    _add_sample(db_session, run.id, "gpu_sm_utilization_pct", 30.0, "%", t0)
    db_session.commit()

    assert (
        evaluate_rule_a_kv_cache_and_preemption(db_session, run.id).finding.status
        == FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED
    )
    assert (
        evaluate_rule_b_queueing_saturation(db_session, run.id).finding.status
        == FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED
    )
    assert (
        evaluate_rule_c_memory_bandwidth_decode(db_session, run.id).finding.status
        == FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED
    )


def test_validation_rejects_overlapping_splits(db_session: Session) -> None:
    with pytest.raises(ValueError, match="disjoint"):
        validate_rule_on_splits(
            db_session,
            rule_id="RULE_A",
            evaluator=evaluate_rule_a_kv_cache_and_preemption,
            calibration_run_ids=["r1", "r2"],
            held_out_run_ids=["r2", "r3"],
        )


def test_real_colab_db_held_out_validation_read_only() -> None:
    db_path = Path(__file__).resolve().parents[1] / "ai_perf_intel.db"
    if not db_path.exists():
        pytest.skip("Runtime Colab DB not present.")

    engine = create_engine(f"sqlite:///file:{db_path.as_posix()}?mode=ro&uri=true", future=True)
    session = sessionmaker(bind=engine)()
    try:
        cal = ["RUN_C_CANDIDATE_R1", "RUN_C_BASELINE_R2"]
        held = [
            "RUN_C_BASELINE_R3",
            "RUN_C_BASELINE_R4",
            "RUN_C_CANDIDATE_R5",
            "RUN_C_CANDIDATE_R6",
            "RUN_B2_REPEAT_KV_PRESSURE_C80",
        ]
        if session.get(BenchmarkRun, cal[0]) is None:
            pytest.skip("Colab runs not imported in DB.")

        rep_a = validate_rule_on_splits(
            session,
            rule_id="RULE_A",
            evaluator=evaluate_rule_a_kv_cache_and_preemption,
            calibration_run_ids=cal,
            held_out_run_ids=held,
            expected_held_out_statuses={
                rid: {"NO_SIGNIFICANT_BOTTLENECK_DETECTED"} for rid in held
            },
        )
        assert rep_a.validation_status == "VALIDATED_PARTIAL"

        rep_b = validate_rule_on_splits(
            session,
            rule_id="RULE_B",
            evaluator=evaluate_rule_b_queueing_saturation,
            calibration_run_ids=cal,
            held_out_run_ids=held,
            expected_held_out_statuses={rid: {"DETECTED"} for rid in held},
        )
        assert rep_b.validation_status == "VALIDATED_PARTIAL"

        rep_c = validate_rule_on_splits(
            session,
            rule_id="RULE_C",
            evaluator=evaluate_rule_c_memory_bandwidth_decode,
            calibration_run_ids=cal,
            held_out_run_ids=held,
        )
        assert rep_c.validation_status == "INCONCLUSIVE"

        # Roofline must honestly return UNAVAILABLE until T4 & Qwen specs are populated.
        run = session.get(BenchmarkRun, "RUN_B2_REPEAT_KV_PRESSURE_C80")
        assert run is not None
        rf = evaluate_roofline(
            run.hardware_profile,
            run.model_spec,
            phase="decode",
            batch_size=80,
            prompt_length=3084,
            output_length=512,
        )
        assert rf.provenance == ProvenanceTag.UNAVAILABLE
        assert "hardware_profile.peak_memory_bandwidth_gbps" in rf.missing_inputs
    finally:
        session.close()
        engine.dispose()
