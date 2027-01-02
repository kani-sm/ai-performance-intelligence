"""Deterministic tests for Prompt 04.2 hardened diagnostics suite and API integration.

NOTE: All tests here use deterministic synthetic (``SIMULATED``) fixtures unless explicitly
testing the read-only Colab DB. Synthetic test results are NEVER real hardware validation.
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import ALEMBIC_DIR, ALEMBIC_INI_PATH
from app.core.enums import BenchmarkStatus, FindingStatus, ProvenanceTag
from app.data.database import create_db_engine, get_db
from app.data.models import BenchmarkRun, HardwareProfile, MetricSample, ModelSpec, Workload
from app.intelligence import (
    evaluate_cpu_host_bottleneck,
    evaluate_decode_vs_prefill_bottleneck,
    evaluate_evidence_reliability,
    evaluate_gpu_compute_saturation,
    evaluate_kv_cache_pressure,
    evaluate_roofline,
    evaluate_rule_c_memory_bandwidth_decode,
    run_diagnostic_suite,
)
from app.main import create_app


def _seed_run(
    session: Session,
    run_id: str,
    *,
    peak_bw: float | None = 320.0,
    peak_compute: float | None = 65.0,
    prompt_len: int = 512,
    output_len: int = 256,
    concurrency: int = 16,
    complete_model: bool = False,
) -> BenchmarkRun:
    ms = ModelSpec(
        model_name="example/fixture-model",
        num_layers=28 if complete_model else None,
        hidden_size=1536 if complete_model else None,
        num_attention_heads=12 if complete_model else None,
        num_kv_heads=2 if complete_model else None,
        head_dim=128 if complete_model else None,
        intermediate_size=8960 if complete_model else None,
        weight_dtype="float16" if complete_model else None,
        kv_dtype="float16" if complete_model else None,
    )
    hw = HardwareProfile(
        gpu_model="Example GPU",
        peak_memory_bandwidth_gbps=peak_bw,
        peak_compute_tflops=peak_compute,
        precision_support=["float16", "fp16"] if complete_model else None,
        hardware_spec_provenance=(
            ProvenanceTag.THEORETICAL.value if peak_bw else ProvenanceTag.UNAVAILABLE.value
        ),
    )
    wl = Workload(
        workload_name=f"wl-{run_id}",
        workload_type="text_generation",
        prompt_length=prompt_len,
        output_length=output_len,
        concurrency=concurrency,
    )
    session.add_all([ms, hw, wl])
    session.flush()
    run = BenchmarkRun(
        id=run_id,
        workload_id=wl.id,
        model_spec_id=ms.id,
        hardware_profile_id=hw.id,
        status=BenchmarkStatus.COMPLETED.value,
        concurrency=concurrency,
    )
    session.add(run)
    session.commit()
    return run


def _add(
    session: Session,
    benchmark_id: str,
    name: str,
    value: float | None,
    unit: str,
    ts: datetime,
    *,
    provenance: ProvenanceTag = ProvenanceTag.SIMULATED,
    labels: dict[str, object] | None = None,
    source: str = "unit_test",
) -> MetricSample:
    row = MetricSample(
        benchmark_id=benchmark_id,
        metric_name=name,
        value=value,
        unit=unit,
        timestamp=ts,
        source=source,
        provenance=provenance.value,
        labels_json=labels,
    )
    session.add(row)
    return row


def test_gpu_compute_saturation_requires_corroboration(db_session: Session) -> None:
    t0 = datetime(2026, 12, 29, 0, 0, 0, tzinfo=UTC)

    # Missing telemetry -> INSUFFICIENT_EVIDENCE (no silent zero substitution).
    r_empty = _seed_run(db_session, "comp-empty")
    res_empty = evaluate_gpu_compute_saturation(db_session, r_empty.id)
    assert res_empty.finding.status == FindingStatus.INSUFFICIENT_EVIDENCE
    assert res_empty.finding.provenance == ProvenanceTag.UNAVAILABLE
    assert res_empty.categorical_confidence == "UNAVAILABLE"
    assert res_empty.finding.supporting_metric_ids == []
    assert res_empty.observed_values["gpu_sm_utilization_mean_pct"] is None
    assert "gpu_sm_utilization_pct" in (res_empty.finding.missing_evidence_json or [])

    # SM util alone -> INSUFFICIENT_EVIDENCE.
    r_solo = _seed_run(db_session, "comp-solo")
    _add(db_session, r_solo.id, "gpu_sm_utilization_pct", 96.0, "%", t0)
    db_session.commit()
    res_solo = evaluate_gpu_compute_saturation(db_session, r_solo.id)
    assert res_solo.finding.status == FindingStatus.INSUFFICIENT_EVIDENCE
    assert res_solo.finding.supporting_metric_ids == []
    assert res_solo.observed_values["gpu_sm_utilization_mean_pct"] == 96.0

    # High SM util + power + running + throughput (no compute profiler) -> INSUFFICIENT_EVIDENCE.
    r_pos = _seed_run(db_session, "comp-pos")
    _add(
        db_session,
        r_pos.id,
        "gpu_sm_utilization_pct",
        94.0,
        "%",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    _add(
        db_session,
        r_pos.id,
        "gpu_power_watts",
        280.0,
        "W",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    _add(
        db_session,
        r_pos.id,
        "vllm_requests_running",
        16.0,
        "requests",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    _add(
        db_session,
        r_pos.id,
        "output_tokens_per_sec",
        180.0,
        "tokens/s",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    db_session.commit()
    res_pos = evaluate_gpu_compute_saturation(db_session, r_pos.id)
    assert res_pos.finding.status == FindingStatus.INSUFFICIENT_EVIDENCE
    assert res_pos.finding.provenance == ProvenanceTag.UNAVAILABLE
    assert res_pos.categorical_confidence == "UNAVAILABLE"
    assert res_pos.finding.supporting_metric_ids == []
    assert res_pos.observed_values["gpu_sm_utilization_mean_pct"] == 94.0
    assert res_pos.observed_values["gpu_power_mean_watts"] == 280.0
    assert res_pos.observed_values["requests_running_max"] == 16.0
    assert res_pos.observed_values["output_tokens_per_sec_mean"] == 180.0
    assert res_pos.observed_values["validated_compute_profiler_available"] is False

    # High SM + power + high achieved DRAM BW -> still INSUFFICIENT_EVIDENCE for compute;
    # Rule C remains unchanged and flags co-saturated ambiguity honestly.
    r_co = _seed_run(db_session, "comp-bw-co", peak_bw=320.0)
    _add(
        db_session,
        r_co.id,
        "gpu_sm_utilization_pct",
        91.0,
        "%",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    _add(
        db_session,
        r_co.id,
        "gpu_power_watts",
        290.0,
        "W",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    _add(
        db_session,
        r_co.id,
        "dram_bandwidth_achieved_gbps",
        270.0,
        "GB/s",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    db_session.commit()
    res_comp = evaluate_gpu_compute_saturation(db_session, r_co.id)
    assert res_comp.finding.status == FindingStatus.INSUFFICIENT_EVIDENCE
    assert res_comp.categorical_confidence == "UNAVAILABLE"
    assert res_comp.finding.supporting_metric_ids == []
    assert res_comp.observed_values["bandwidth_utilization_ratio"] == 0.8438

    res_bw = evaluate_rule_c_memory_bandwidth_decode(db_session, r_co.id)
    assert res_bw.finding.status == FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED
    assert "Ambiguous co-saturated" in res_bw.finding.explanation


def test_kv_cache_pressure_never_inferred_from_vram_alone(db_session: Session) -> None:
    t0 = datetime(2026, 12, 29, 0, 0, 0, tzinfo=UTC)

    # High VRAM allocation alone -> INSUFFICIENT_EVIDENCE.
    r_vram = _seed_run(db_session, "kv-vram-only")
    _add(db_session, r_vram.id, "gpu_vram_used_mib", 15000.0, "MiB", t0)
    db_session.commit()
    res_vram = evaluate_kv_cache_pressure(db_session, r_vram.id)
    assert res_vram.finding.status == FindingStatus.INSUFFICIENT_EVIDENCE

    # High KV ratio + capacity waiting -> DETECTED (without claiming preemption!).
    r_press = _seed_run(db_session, "kv-press")
    _add(db_session, r_press.id, "vllm_kv_cache_usage_ratio", 0.94, "ratio", t0)
    _add(db_session, r_press.id, "vllm_requests_running", 64.0, "requests", t0)
    _add(
        db_session,
        r_press.id,
        "vllm_requests_waiting_by_reason",
        12.0,
        "requests",
        t0,
        labels={"reason": "capacity"},
    )
    db_session.commit()
    res_press = evaluate_kv_cache_pressure(db_session, r_press.id)
    assert res_press.finding.status == FindingStatus.DETECTED
    assert "does NOT claim preemption" in res_press.finding.explanation

    # Low KV ratio + 0 capacity wait -> healthy.
    r_ok = _seed_run(db_session, "kv-ok")
    _add(db_session, r_ok.id, "vllm_kv_cache_usage_ratio", 0.22, "ratio", t0)
    _add(db_session, r_ok.id, "vllm_requests_running", 8.0, "requests", t0)
    db_session.commit()
    assert (
        evaluate_kv_cache_pressure(db_session, r_ok.id).finding.status
        == FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED
    )


def test_decode_vs_prefill_histograms_streaming_and_missing(db_session: Session) -> None:
    from app.core.enums import FindingSeverity

    t0 = datetime(2026, 12, 29, 0, 0, 0, tzinfo=UTC)

    # Server histograms (valid 2-scrape window): decode dominated is NOT a bottleneck.
    t1 = t0 + timedelta(seconds=10)
    r_dec = _seed_run(db_session, "phase-decode")
    p_s0 = _add(db_session, r_dec.id, "vllm_request_prefill_time_seconds_sum", 1.0, "seconds", t0)
    p_c0 = _add(db_session, r_dec.id, "vllm_request_prefill_time_seconds_count", 10.0, "count", t0)
    p_s1 = _add(db_session, r_dec.id, "vllm_request_prefill_time_seconds_sum", 2.0, "seconds", t1)
    p_c1 = _add(db_session, r_dec.id, "vllm_request_prefill_time_seconds_count", 20.0, "count", t1)
    d_s0 = _add(db_session, r_dec.id, "vllm_request_decode_time_seconds_sum", 9.0, "seconds", t0)
    d_c0 = _add(db_session, r_dec.id, "vllm_request_decode_time_seconds_count", 10.0, "count", t0)
    d_s1 = _add(db_session, r_dec.id, "vllm_request_decode_time_seconds_sum", 18.0, "seconds", t1)
    d_c1 = _add(db_session, r_dec.id, "vllm_request_decode_time_seconds_count", 20.0, "count", t1)
    db_session.commit()
    res_dec = evaluate_decode_vs_prefill_bottleneck(db_session, r_dec.id)
    assert res_dec.finding.severity == FindingSeverity.INFO
    assert res_dec.finding.status == FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED
    assert res_dec.observed_values["dominant_phase"] == "DECODE_DOMINATED"
    assert res_dec.observed_values["source_mode"] == "VLLM_PHASE_HISTOGRAMS"
    assert set(res_dec.finding.supporting_metric_ids) == {
        p_s0.id,
        p_s1.id,
        p_c0.id,
        p_c1.id,
        d_s0.id,
        d_s1.id,
        d_c0.id,
        d_c1.id,
    }
    assert res_dec.observed_values["prefill_histogram"]["delta_sum_s"] == pytest.approx(1.0)
    assert res_dec.observed_values["prefill_histogram"]["delta_count"] == pytest.approx(10.0)
    assert res_dec.observed_values["prefill_histogram"]["window_duration_s"] == pytest.approx(10.0)
    assert res_dec.observed_values["prefill_histogram"]["scrape_count"] == 2
    assert res_dec.observed_values["prefill_histogram"]["bucket_validation_status"] == "NOT_PRESENT"

    # Streaming TTFT/TPOT fallback -> PREFILL_DOMINATED, INFO, no bottleneck, ESTIMATED.
    r_pre = _seed_run(db_session, "phase-prefill", prompt_len=4096, output_len=16)
    _add(
        db_session,
        r_pre.id,
        "client_ttft_mean_ms",
        1800.0,
        "ms",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    _add(
        db_session,
        r_pre.id,
        "client_tpot_mean_ms",
        20.0,
        "ms",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    db_session.commit()
    res_pre = evaluate_decode_vs_prefill_bottleneck(db_session, r_pre.id)
    assert res_pre.finding.severity == FindingSeverity.INFO
    assert res_pre.finding.status == FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED
    assert res_pre.observed_values["dominant_phase"] == "PREFILL_DOMINATED"
    assert res_pre.finding.provenance == ProvenanceTag.ESTIMATED

    # BenchmarkRunner canonical emitted names (ttft_ms.mean / tpot_ms.mean) also work.
    r_br = _seed_run(db_session, "phase-br-names", prompt_len=4096, output_len=16)
    _add(
        db_session,
        r_br.id,
        "ttft_ms.mean",
        1500.0,
        "ms",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    _add(
        db_session,
        r_br.id,
        "tpot_ms.mean",
        15.0,
        "ms",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    db_session.commit()
    res_br = evaluate_decode_vs_prefill_bottleneck(db_session, r_br.id)
    assert res_br.finding.severity == FindingSeverity.INFO
    assert res_br.finding.status == FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED
    assert res_br.observed_values["dominant_phase"] == "PREFILL_DOMINATED"

    # Balanced (valid 2-scrape window) -> BALANCED, INFO, NO_SIGNIFICANT_BOTTLENECK_DETECTED.
    r_bal = _seed_run(db_session, "phase-balanced")
    _add(db_session, r_bal.id, "vllm_request_prefill_time_seconds_sum", 5.0, "seconds", t0)
    _add(db_session, r_bal.id, "vllm_request_prefill_time_seconds_count", 10.0, "count", t0)
    _add(db_session, r_bal.id, "vllm_request_prefill_time_seconds_sum", 10.0, "seconds", t1)
    _add(db_session, r_bal.id, "vllm_request_prefill_time_seconds_count", 20.0, "count", t1)
    _add(db_session, r_bal.id, "vllm_request_decode_time_seconds_sum", 5.0, "seconds", t0)
    _add(db_session, r_bal.id, "vllm_request_decode_time_seconds_count", 10.0, "count", t0)
    _add(db_session, r_bal.id, "vllm_request_decode_time_seconds_sum", 10.0, "seconds", t1)
    _add(db_session, r_bal.id, "vllm_request_decode_time_seconds_count", 20.0, "count", t1)
    db_session.commit()
    res_bal = evaluate_decode_vs_prefill_bottleneck(db_session, r_bal.id)
    assert res_bal.finding.severity == FindingSeverity.INFO
    assert res_bal.finding.status == FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED
    assert res_bal.observed_values["dominant_phase"] == "BALANCED"

    # Single-snapshot histogram WITHOUT streaming fallback must return INSUFFICIENT_EVIDENCE.
    r_single = _seed_run(db_session, "phase-single-snap")
    _add(db_session, r_single.id, "vllm_request_prefill_time_seconds_sum", 1.0, "seconds", t0)
    _add(db_session, r_single.id, "vllm_request_prefill_time_seconds_count", 10.0, "count", t0)
    _add(db_session, r_single.id, "vllm_request_decode_time_seconds_sum", 9.0, "seconds", t0)
    _add(db_session, r_single.id, "vllm_request_decode_time_seconds_count", 10.0, "count", t0)
    db_session.commit()
    res_single = evaluate_decode_vs_prefill_bottleneck(db_session, r_single.id)
    assert res_single.finding.status == FindingStatus.INSUFFICIENT_EVIDENCE
    assert res_single.finding.provenance == ProvenanceTag.UNAVAILABLE
    assert res_single.observed_values["histogram_rejection_reasons"] == {
        "prefill": "single_snapshot_insufficient_window",
        "decode": "single_snapshot_insufficient_window",
    }

    # Mismatched unit on ttft_ms.mean must not be misread as ms.
    r_unit = _seed_run(db_session, "phase-br-bad-unit", prompt_len=4096, output_len=16)
    _add(db_session, r_unit.id, "ttft_ms.mean", 1.5, "seconds", t0)
    _add(db_session, r_unit.id, "tpot_ms.mean", 0.015, "seconds", t0)
    db_session.commit()
    res_unit = evaluate_decode_vs_prefill_bottleneck(db_session, r_unit.id)
    assert res_unit.finding.status == FindingStatus.INSUFFICIENT_EVIDENCE

    # Invalid zero totals -> INSUFFICIENT_EVIDENCE.
    r_zero = _seed_run(db_session, "phase-zero", output_len=16)
    _add(db_session, r_zero.id, "ttft_ms.mean", 0.0, "ms", t0)
    _add(db_session, r_zero.id, "tpot_ms.mean", 0.0, "ms", t0)
    db_session.commit()
    assert (
        evaluate_decode_vs_prefill_bottleneck(db_session, r_zero.id).finding.status
        == FindingStatus.INSUFFICIENT_EVIDENCE
    )

    # Missing -> INSUFFICIENT_EVIDENCE.
    r_miss = _seed_run(db_session, "phase-miss")
    res_miss = evaluate_decode_vs_prefill_bottleneck(db_session, r_miss.id)
    assert res_miss.finding.status == FindingStatus.INSUFFICIENT_EVIDENCE


def test_cpu_host_bottleneck_and_false_positive_prevention(db_session: Session) -> None:
    t0 = datetime(2026, 12, 29, 0, 0, 0, tzinfo=UTC)

    # High CPU + low GPU SM + active running -> DETECTED.
    r_cpu = _seed_run(db_session, "cpu-sat")
    _add(db_session, r_cpu.id, "cpu_utilization_pct", 95.0, "%", t0)
    _add(db_session, r_cpu.id, "gpu_sm_utilization_pct", 20.0, "%", t0)
    _add(db_session, r_cpu.id, "vllm_requests_running", 12.0, "requests", t0)
    db_session.commit()
    assert evaluate_cpu_host_bottleneck(db_session, r_cpu.id).finding.status == (
        FindingStatus.DETECTED
    )

    # High CPU + low GPU SM but ZERO active work -> NO_SIGNIFICANT_BOTTLENECK_DETECTED.
    r_idle = _seed_run(db_session, "cpu-idle")
    _add(db_session, r_idle.id, "cpu_utilization_pct", 92.0, "%", t0)
    _add(db_session, r_idle.id, "gpu_sm_utilization_pct", 5.0, "%", t0)
    _add(db_session, r_idle.id, "vllm_requests_running", 0.0, "requests", t0)
    db_session.commit()
    assert evaluate_cpu_host_bottleneck(db_session, r_idle.id).finding.status == (
        FindingStatus.NO_SIGNIFICANT_BOTTLENECK_DETECTED
    )

    # Low GPU alone (missing CPU) -> INSUFFICIENT_EVIDENCE.
    r_no_cpu = _seed_run(db_session, "cpu-missing")
    _add(db_session, r_no_cpu.id, "gpu_sm_utilization_pct", 15.0, "%", t0)
    db_session.commit()
    assert evaluate_cpu_host_bottleneck(db_session, r_no_cpu.id).finding.status == (
        FindingStatus.INSUFFICIENT_EVIDENCE
    )


def test_evidence_reliability_invalid_mixed_provenance_and_empty(db_session: Session) -> None:
    t0 = datetime(2026, 12, 29, 0, 0, 0, tzinfo=UTC)

    # Empty run -> INSUFFICIENT_EVIDENCE.
    r_empty = _seed_run(db_session, "rel-empty")
    assert (
        evaluate_evidence_reliability(db_session, r_empty.id).finding.status
        == FindingStatus.INSUFFICIENT_EVIDENCE
    )

    # Negative preemption counter + mixed SIMULATED/MEASURED -> DETECTED reliability issue.
    r_bad = _seed_run(db_session, "rel-bad")
    _add(
        db_session,
        r_bad.id,
        "vllm_preemptions_total",
        -1.0,
        "count",
        t0,
        provenance=ProvenanceTag.MEASURED,
    )
    _add(
        db_session,
        r_bad.id,
        "gpu_sm_utilization_pct",
        150.0,
        "%",
        t0 + timedelta(seconds=1),
        provenance=ProvenanceTag.SIMULATED,
    )
    db_session.commit()
    res_bad = evaluate_evidence_reliability(db_session, r_bad.id)
    assert res_bad.finding.status == FindingStatus.DETECTED
    assert res_bad.observed_values["invalid_samples"] == 2
    assert res_bad.observed_values["mixed_simulated_and_measured"] is True


def test_diagnostics_and_roofline_api_endpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "diag_api.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("script_location", str(ALEMBIC_DIR))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")

    engine = create_db_engine(db_url)
    session_local = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    app = create_app()

    def _override() -> Generator[Session, None, None]:
        sess = session_local()
        try:
            yield sess
        finally:
            sess.close()

    app.dependency_overrides[get_db] = _override
    client = TestClient(app)
    try:
        with session_local() as sess:
            run = _seed_run(sess, "api-diag-1", complete_model=True)
            t0 = datetime(2026, 12, 29, 0, 0, 0, tzinfo=UTC)
            _add(
                sess,
                run.id,
                "gpu_sm_utilization_pct",
                42.0,
                "%",
                t0,
                provenance=ProvenanceTag.MEASURED,
            )
            _add(
                sess,
                run.id,
                "output_tokens_per_sec",
                55.0,
                "tokens/s",
                t0,
                provenance=ProvenanceTag.MEASURED,
            )
            sess.commit()

            # Direct suite call works identically.
            suite = run_diagnostic_suite(sess, run.id)
            assert len(suite.assessments) == 9

        with client:
            diag_resp = client.get("/api/v1/benchmarks/api-diag-1/diagnostics")
            assert diag_resp.status_code == 200
            diag = diag_resp.json()
            assert diag["benchmark_id"] == "api-diag-1"
            assert len(diag["assessments"]) == 9

            rf_resp = client.get("/api/v1/benchmarks/api-diag-1/roofline?phase=decode")
            assert rf_resp.status_code == 200
            rf = rf_resp.json()
            assert rf["compute_roof_provenance"] == "THEORETICAL"
            assert rf["memory_bandwidth_roof_provenance"] == "THEORETICAL"
            assert rf["arithmetic_intensity_provenance"] == "ESTIMATED"
            assert rf["observed_tflops_provenance"] == "ESTIMATED"

            assert client.get("/api/v1/benchmarks/missing/diagnostics").status_code == 404
            assert client.get("/api/v1/benchmarks/missing/roofline").status_code == 404
    finally:
        engine.dispose()


def test_roofline_zero_or_invalid_inputs_return_unavailable() -> None:
    ms = ModelSpec(
        id="m",
        model_name="example/m",
        num_layers=28,
        hidden_size=1536,
        num_attention_heads=12,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=8960,
        weight_dtype="float16",
        kv_dtype="float16",
    )
    hw = HardwareProfile(
        id="h",
        gpu_model="Example GPU",
        peak_compute_tflops=65.0,
        peak_memory_bandwidth_gbps=320.0,
        precision_support=["float16"],
        hardware_spec_provenance=ProvenanceTag.THEORETICAL.value,
    )
    res = evaluate_roofline(hw, ms, phase="decode", batch_size=0, prompt_length=0, output_length=0)
    assert res.provenance == ProvenanceTag.UNAVAILABLE
    assert "positive_batch_size" in res.missing_inputs


def _make_hist_sample(
    sample_id: str,
    metric_name: str,
    value: float | None,
    unit: str,
    ts: datetime,
    *,
    source: str = "vllm_metrics",
    provenance: ProvenanceTag = ProvenanceTag.MEASURED,
    labels: dict[str, object] | None = None,
) -> MetricSample:
    return MetricSample(
        id=sample_id,
        benchmark_id="hist-unit",
        metric_name=metric_name,
        value=value,
        unit=unit,
        timestamp=ts,
        source=source,
        provenance=provenance.value,
        labels_json=labels,
    )


def test_histogram_window_validation_complete_matrix() -> None:
    from app.intelligence.diagnostics import compute_histogram_window_mean

    base = "vllm_request_queue_time_seconds"
    s_name = f"{base}_sum"
    c_name = f"{base}_count"
    b_name = f"{base}_bucket"
    t0 = datetime(2027, 1, 1, 0, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(seconds=2)
    t2 = t0 + timedelta(seconds=7)
    t3 = t0 + timedelta(seconds=10)

    # 1. Valid two-scrape window + 23-26 metadata checks.
    lbl = {"model_name": "m", "engine": "0"}
    two = [
        _make_hist_sample("s0", s_name, 1.0, "seconds", t0, labels=lbl),
        _make_hist_sample("c0", c_name, 2.0, "count", t0, labels=lbl),
        _make_hist_sample("s1", s_name, 2.5, "seconds", t1, labels=lbl),
        _make_hist_sample("c1", c_name, 5.0, "count", t1, labels=lbl),
    ]
    r_two = compute_histogram_window_mean(two, base)
    assert r_two.status == "VALID"
    assert r_two.mean_seconds == pytest.approx(0.5)
    assert r_two.delta_sum_s == pytest.approx(1.5)
    assert r_two.delta_count == pytest.approx(3.0)
    assert r_two.window_start == t0
    assert r_two.window_end == t1
    assert r_two.window_duration_s == pytest.approx(2.0)
    assert r_two.scrape_count == 2
    assert r_two.max_scrape_gap_s == pytest.approx(2.0)
    assert r_two.source == "vllm_metrics"
    assert r_two.label_identities == [{"engine": "0", "model_name": "m"}]
    assert r_two.bucket_validation_status == "NOT_PRESENT"
    assert r_two.supporting_metric_ids == ["s0", "s1", "c0", "c1"]
    assert r_two.provenance == ProvenanceTag.MEASURED

    # 2. Valid multi-scrape window + scrape_count and max_scrape_gap_s.
    multi = [
        _make_hist_sample("s0", s_name, 1.0, "seconds", t0, labels=lbl),
        _make_hist_sample("c0", c_name, 2.0, "count", t0, labels=lbl),
        _make_hist_sample("s1", s_name, 1.4, "seconds", t1, labels=lbl),
        _make_hist_sample("c1", c_name, 4.0, "count", t1, labels=lbl),
        _make_hist_sample("s2", s_name, 3.0, "seconds", t2, labels=lbl),
        _make_hist_sample("c2", c_name, 8.0, "count", t2, labels=lbl),
        _make_hist_sample("s3", s_name, 4.0, "seconds", t3, labels=lbl),
        _make_hist_sample("c3", c_name, 12.0, "count", t3, labels=lbl),
    ]
    r_multi = compute_histogram_window_mean(multi, base)
    assert r_multi.status == "VALID"
    assert r_multi.mean_seconds == pytest.approx(0.3)
    assert r_multi.window_start == t0
    assert r_multi.window_end == t3
    assert r_multi.window_duration_s == pytest.approx(10.0)
    assert r_multi.scrape_count == 4
    assert r_multi.max_scrape_gap_s == pytest.approx(5.0)
    assert r_multi.supporting_metric_ids == ["s0", "s3", "c0", "c3"]

    # 3. Single-snapshot rejection.
    r_one = compute_histogram_window_mean(two[:2], base)
    assert r_one.status == "INSUFFICIENT_EVIDENCE"
    assert r_one.reason == "single_snapshot_insufficient_window"
    assert r_one.mean_seconds is None

    # 4. Zero count delta.
    r_zero_c = compute_histogram_window_mean(
        [
            _make_hist_sample("s0", s_name, 1.0, "seconds", t0),
            _make_hist_sample("c0", c_name, 5.0, "count", t0),
            _make_hist_sample("s1", s_name, 1.0, "seconds", t1),
            _make_hist_sample("c1", c_name, 5.0, "count", t1),
        ],
        base,
    )
    assert r_zero_c.status == "INSUFFICIENT_EVIDENCE"
    assert r_zero_c.reason == "zero_count_delta"

    # 5. Negative count delta (reset between first and final).
    r_neg_c = compute_histogram_window_mean(
        [
            _make_hist_sample("s0", s_name, 1.0, "seconds", t0),
            _make_hist_sample("c0", c_name, 5.0, "count", t0),
            _make_hist_sample("s1", s_name, 2.0, "seconds", t1),
            _make_hist_sample("c1", c_name, 2.0, "count", t1),
        ],
        base,
    )
    assert r_neg_c.status == "INSUFFICIENT_EVIDENCE"
    assert r_neg_c.reason == "counter_reset_detected"

    # 6. Negative sum delta.
    r_neg_s = compute_histogram_window_mean(
        [
            _make_hist_sample("s0", s_name, 5.0, "seconds", t0),
            _make_hist_sample("c0", c_name, 2.0, "count", t0),
            _make_hist_sample("s1", s_name, 1.0, "seconds", t1),
            _make_hist_sample("c1", c_name, 5.0, "count", t1),
        ],
        base,
    )
    assert r_neg_s.status == "INSUFFICIENT_EVIDENCE"
    assert r_neg_s.reason == "counter_reset_detected"

    # 7. Non-finite sum or count.
    r_nan = compute_histogram_window_mean(
        [
            _make_hist_sample("s0", s_name, 1.0, "seconds", t0),
            _make_hist_sample("c0", c_name, 2.0, "count", t0),
            _make_hist_sample("s1", s_name, float("nan"), "seconds", t1),
            _make_hist_sample("c1", c_name, 5.0, "count", t1),
        ],
        base,
    )
    assert r_nan.status == "INSUFFICIENT_EVIDENCE"
    assert r_nan.reason == "non_finite_sum_value"

    r_inf = compute_histogram_window_mean(
        [
            _make_hist_sample("s0", s_name, 1.0, "seconds", t0),
            _make_hist_sample("c0", c_name, 2.0, "count", t0),
            _make_hist_sample("s1", s_name, 2.0, "seconds", t1),
            _make_hist_sample("c1", c_name, float("inf"), "count", t1),
        ],
        base,
    )
    assert r_inf.status == "INSUFFICIENT_EVIDENCE"
    assert r_inf.reason == "non_finite_count_value"

    # 8 & 9. Intermediate reset even when endpoint > start!
    r_inter_reset = compute_histogram_window_mean(
        [
            _make_hist_sample("s0", s_name, 2.0, "seconds", t0),
            _make_hist_sample("c0", c_name, 4.0, "count", t0),
            _make_hist_sample("s1", s_name, 0.5, "seconds", t1),
            _make_hist_sample("c1", c_name, 1.0, "count", t1),
            _make_hist_sample("s2", s_name, 5.0, "seconds", t2),
            _make_hist_sample("c2", c_name, 10.0, "count", t2),
        ],
        base,
    )
    assert r_inter_reset.status == "INSUFFICIENT_EVIDENCE"
    assert r_inter_reset.reason == "counter_reset_detected"

    # 10. Sum/count source mismatch.
    r_src_mm = compute_histogram_window_mean(
        [
            _make_hist_sample("s0", s_name, 1.0, "seconds", t0, source="vllm_metrics"),
            _make_hist_sample("s1", s_name, 2.0, "seconds", t1, source="vllm_metrics"),
            _make_hist_sample("c0", c_name, 2.0, "count", t0, source="colab_vllm_telemetry"),
            _make_hist_sample("c1", c_name, 4.0, "count", t1, source="colab_vllm_telemetry"),
        ],
        base,
    )
    assert r_src_mm.status == "INSUFFICIENT_EVIDENCE"
    assert r_src_mm.reason == "sum_count_source_mismatch"

    # 11. Sum/count label mismatch.
    r_lbl_mm = compute_histogram_window_mean(
        [
            _make_hist_sample("s0", s_name, 1.0, "seconds", t0, labels={"engine": "0"}),
            _make_hist_sample("s1", s_name, 2.0, "seconds", t1, labels={"engine": "0"}),
            _make_hist_sample("c0", c_name, 2.0, "count", t0, labels={"engine": "1"}),
            _make_hist_sample("c1", c_name, 4.0, "count", t1, labels={"engine": "1"}),
        ],
        base,
    )
    assert r_lbl_mm.status == "INSUFFICIENT_EVIDENCE"
    assert r_lbl_mm.reason == "sum_count_label_mismatch"

    # 12 & 13. Missing sum or count series.
    r_no_sum = compute_histogram_window_mean(
        [
            _make_hist_sample("c0", c_name, 2.0, "count", t0),
            _make_hist_sample("c1", c_name, 4.0, "count", t1),
        ],
        base,
    )
    assert r_no_sum.status == "INSUFFICIENT_EVIDENCE"
    assert r_no_sum.reason == "missing_sum_series"

    r_no_cnt = compute_histogram_window_mean(
        [
            _make_hist_sample("s0", s_name, 1.0, "seconds", t0),
            _make_hist_sample("s1", s_name, 2.0, "seconds", t1),
        ],
        base,
    )
    assert r_no_cnt.status == "INSUFFICIENT_EVIDENCE"
    assert r_no_cnt.reason == "missing_count_series"

    # 14. Duplicate timestamps rejected.
    r_dup = compute_histogram_window_mean(
        [
            _make_hist_sample("s0a", s_name, 1.0, "seconds", t0),
            _make_hist_sample("s0b", s_name, 1.1, "seconds", t0),
            _make_hist_sample("c0", c_name, 2.0, "count", t0),
            _make_hist_sample("s1", s_name, 2.0, "seconds", t1),
            _make_hist_sample("c1", c_name, 4.0, "count", t1),
        ],
        base,
    )
    assert r_dup.status == "INSUFFICIENT_EVIDENCE"
    assert r_dup.reason == "duplicate_timestamps"

    # 15. Ambiguous mismatched timestamps between _sum and _count.
    r_ts_mm = compute_histogram_window_mean(
        [
            _make_hist_sample("s0", s_name, 1.0, "seconds", t0),
            _make_hist_sample("s1", s_name, 2.0, "seconds", t1),
            _make_hist_sample("c0", c_name, 2.0, "count", t0),
            _make_hist_sample("c2", c_name, 4.0, "count", t2),
        ],
        base,
    )
    assert r_ts_mm.status == "INSUFFICIENT_EVIDENCE"
    assert r_ts_mm.reason == "mismatched_sum_count_timestamps"

    # 16 & 17. Multiple independent series aggregated strictly by observation-weighted deltas.
    # Engine 0: delta_sum=1.0, delta_count=1.0 (mean=1.0s)
    # Engine 1: delta_sum=0.9, delta_count=9.0 (mean=0.1s)
    # Unweighted avg of means would be 0.55s; weighted must be 1.9 / 10.0 = 0.19s!
    multi_lbl = [
        _make_hist_sample("e0s0", s_name, 0.0, "seconds", t0, labels={"engine": "0"}),
        _make_hist_sample("e0c0", c_name, 0.0, "count", t0, labels={"engine": "0"}),
        _make_hist_sample("e0s1", s_name, 1.0, "seconds", t1, labels={"engine": "0"}),
        _make_hist_sample("e0c1", c_name, 1.0, "count", t1, labels={"engine": "0"}),
        _make_hist_sample("e1s0", s_name, 0.0, "seconds", t0, labels={"engine": "1"}),
        _make_hist_sample("e1c0", c_name, 0.0, "count", t0, labels={"engine": "1"}),
        _make_hist_sample("e1s1", s_name, 0.9, "seconds", t1, labels={"engine": "1"}),
        _make_hist_sample("e1c1", c_name, 9.0, "count", t1, labels={"engine": "1"}),
    ]
    r_weighted = compute_histogram_window_mean(multi_lbl, base)
    assert r_weighted.status == "VALID"
    assert r_weighted.series_count == 2
    assert r_weighted.delta_sum_s == pytest.approx(1.9)
    assert r_weighted.delta_count == pytest.approx(10.0)
    assert r_weighted.mean_seconds == pytest.approx(0.19)

    # 18-22. Bucket validation: valid, non-monotonic, missing +Inf, +Inf/count delta mismatch.
    valid_buckets = two + [
        _make_hist_sample("b0_1", b_name, 1.0, "count", t0, labels={**lbl, "le": "0.5"}),
        _make_hist_sample("b0_inf", b_name, 2.0, "count", t0, labels={**lbl, "le": "+Inf"}),
        _make_hist_sample("b1_1", b_name, 3.0, "count", t1, labels={**lbl, "le": "0.5"}),
        _make_hist_sample("b1_inf", b_name, 5.0, "count", t1, labels={**lbl, "le": "+Inf"}),
    ]
    r_b_ok = compute_histogram_window_mean(valid_buckets, base)
    assert r_b_ok.status == "VALID"
    assert r_b_ok.bucket_validation_status == "VALID"
    assert "b0_inf" in r_b_ok.supporting_metric_ids
    assert "b1_inf" in r_b_ok.supporting_metric_ids

    # Non-monotonic buckets at t1 (le=0.5 > le=1.0).
    non_mono = two + [
        _make_hist_sample("b0_1", b_name, 1.0, "count", t0, labels={**lbl, "le": "0.5"}),
        _make_hist_sample("b0_2", b_name, 2.0, "count", t0, labels={**lbl, "le": "1.0"}),
        _make_hist_sample("b0_inf", b_name, 2.0, "count", t0, labels={**lbl, "le": "+Inf"}),
        _make_hist_sample("b1_1", b_name, 4.0, "count", t1, labels={**lbl, "le": "0.5"}),
        _make_hist_sample("b1_2", b_name, 3.0, "count", t1, labels={**lbl, "le": "1.0"}),
        _make_hist_sample("b1_inf", b_name, 5.0, "count", t1, labels={**lbl, "le": "+Inf"}),
    ]
    r_nm = compute_histogram_window_mean(non_mono, base)
    assert r_nm.status == "INSUFFICIENT_EVIDENCE"
    assert r_nm.bucket_validation_status == "INVALID"
    assert r_nm.reason == "bucket_not_monotonic"

    # Missing +Inf bucket.
    no_inf = two + [
        _make_hist_sample("b0_1", b_name, 2.0, "count", t0, labels={**lbl, "le": "0.5"}),
        _make_hist_sample("b1_1", b_name, 5.0, "count", t1, labels={**lbl, "le": "0.5"}),
    ]
    r_no_inf = compute_histogram_window_mean(no_inf, base)
    assert r_no_inf.status == "INSUFFICIENT_EVIDENCE"
    assert r_no_inf.bucket_validation_status == "INVALID"
    assert r_no_inf.reason == "missing_inf_bucket"

    # +Inf bucket count / delta mismatch against _count.
    bad_inf = two + [
        _make_hist_sample("b0_inf", b_name, 2.0, "count", t0, labels={**lbl, "le": "+Inf"}),
        _make_hist_sample("b1_inf", b_name, 6.0, "count", t1, labels={**lbl, "le": "+Inf"}),
    ]
    r_bad_inf = compute_histogram_window_mean(bad_inf, base)
    assert r_bad_inf.status == "INSUFFICIENT_EVIDENCE"
    assert r_bad_inf.bucket_validation_status == "INVALID"
    assert r_bad_inf.reason == "inf_bucket_count_mismatch"

    # Legacy wrong unit on _count rejected cleanly.
    bad_unit = [
        _make_hist_sample("s0", s_name, 1.0, "seconds", t0),
        _make_hist_sample("c0", c_name, 2.0, "seconds", t0),
        _make_hist_sample("s1", s_name, 2.0, "seconds", t1),
        _make_hist_sample("c1", c_name, 4.0, "seconds", t1),
    ]
    r_bad_unit = compute_histogram_window_mean(bad_unit, base)
    assert r_bad_unit.status == "INSUFFICIENT_EVIDENCE"
    assert r_bad_unit.reason == "invalid_count_unit"

    # Provenance propagation preserves SIMULATED honesty.
    sim_two = [
        _make_hist_sample("s0", s_name, 1.0, "seconds", t0, provenance=ProvenanceTag.SIMULATED),
        _make_hist_sample("c0", c_name, 2.0, "count", t0, provenance=ProvenanceTag.SIMULATED),
        _make_hist_sample("s1", s_name, 2.0, "seconds", t1, provenance=ProvenanceTag.MEASURED),
        _make_hist_sample("c1", c_name, 4.0, "count", t1, provenance=ProvenanceTag.MEASURED),
    ]
    r_sim = compute_histogram_window_mean(sim_two, base)
    assert r_sim.status == "VALID"
    assert r_sim.provenance == ProvenanceTag.SIMULATED


def test_histogram_review_corrections_targeted_matrix() -> None:
    from app.intelligence.diagnostics import compute_histogram_window_mean

    base = "vllm_request_queue_time_seconds"
    s_name = f"{base}_sum"
    c_name = f"{base}_count"
    b_name = f"{base}_bucket"
    t0 = datetime(2027, 1, 1, 0, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(seconds=2)
    t2 = t0 + timedelta(seconds=5)
    t3 = t0 + timedelta(seconds=8)

    # 1. Mixed MEASURED endpoints + SIMULATED intermediate sample -> SIMULATED provenance.
    inter_sim = [
        _make_hist_sample("s0", s_name, 1.0, "seconds", t0, provenance=ProvenanceTag.MEASURED),
        _make_hist_sample("c0", c_name, 2.0, "count", t0, provenance=ProvenanceTag.MEASURED),
        _make_hist_sample("s1", s_name, 2.0, "seconds", t1, provenance=ProvenanceTag.SIMULATED),
        _make_hist_sample("c1", c_name, 4.0, "count", t1, provenance=ProvenanceTag.MEASURED),
        _make_hist_sample("s2", s_name, 3.0, "seconds", t2, provenance=ProvenanceTag.MEASURED),
        _make_hist_sample("c2", c_name, 6.0, "count", t2, provenance=ProvenanceTag.MEASURED),
    ]
    r_inter_sim = compute_histogram_window_mean(inter_sim, base)
    assert r_inter_sim.status == "VALID"
    assert r_inter_sim.provenance == ProvenanceTag.SIMULATED
    assert r_inter_sim.supporting_metric_ids == ["s0", "s2", "c0", "c2"]

    # Non-+Inf SIMULATED bucket with MEASURED endpoints/_sum/_count -> SIMULATED provenance.
    bkt_sim = [
        _make_hist_sample("s0", s_name, 1.0, "seconds", t0, provenance=ProvenanceTag.MEASURED),
        _make_hist_sample("c0", c_name, 2.0, "count", t0, provenance=ProvenanceTag.MEASURED),
        _make_hist_sample("s1", s_name, 2.0, "seconds", t1, provenance=ProvenanceTag.MEASURED),
        _make_hist_sample("c1", c_name, 4.0, "count", t1, provenance=ProvenanceTag.MEASURED),
        _make_hist_sample(
            "b0_1",
            b_name,
            1.0,
            "count",
            t0,
            labels={"le": "0.5"},
            provenance=ProvenanceTag.SIMULATED,
        ),
        _make_hist_sample(
            "b0_inf",
            b_name,
            2.0,
            "count",
            t0,
            labels={"le": "+Inf"},
            provenance=ProvenanceTag.MEASURED,
        ),
        _make_hist_sample(
            "b1_1",
            b_name,
            3.0,
            "count",
            t1,
            labels={"le": "0.5"},
            provenance=ProvenanceTag.MEASURED,
        ),
        _make_hist_sample(
            "b1_inf",
            b_name,
            4.0,
            "count",
            t1,
            labels={"le": "+Inf"},
            provenance=ProvenanceTag.MEASURED,
        ),
    ]
    r_bkt_sim = compute_histogram_window_mean(bkt_sim, base)
    assert r_bkt_sim.status == "VALID"
    assert r_bkt_sim.bucket_validation_status == "VALID"
    assert r_bkt_sim.provenance == ProvenanceTag.SIMULATED

    # 2. Non-aligned multi-series windows rejected (never silently intersected/truncated).
    non_aligned = [
        _make_hist_sample("a_s0", s_name, 0.0, "seconds", t0, labels={"engine": "0"}),
        _make_hist_sample("a_c0", c_name, 0.0, "count", t0, labels={"engine": "0"}),
        _make_hist_sample("a_s2", s_name, 1.0, "seconds", t2, labels={"engine": "0"}),
        _make_hist_sample("a_c2", c_name, 2.0, "count", t2, labels={"engine": "0"}),
        _make_hist_sample("b_s1", s_name, 0.0, "seconds", t1, labels={"engine": "1"}),
        _make_hist_sample("b_c1", c_name, 0.0, "count", t1, labels={"engine": "1"}),
        _make_hist_sample("b_s3", s_name, 2.0, "seconds", t3, labels={"engine": "1"}),
        _make_hist_sample("b_c3", c_name, 4.0, "count", t3, labels={"engine": "1"}),
    ]
    r_na = compute_histogram_window_mean(non_aligned, base)
    assert r_na.status == "INSUFFICIENT_EVIDENCE"
    assert r_na.reason == "incompatible_multi_series_windows"
    assert r_na.series_count == 2
    assert r_na.label_identities == [{"engine": "0"}, {"engine": "1"}]

    # 3a. Overlapping aggregate + per-engine series rejected to prevent double-counting.
    overlap = [
        _make_hist_sample("agg_s0", s_name, 0.0, "seconds", t0, labels={"model_name": "m"}),
        _make_hist_sample("agg_c0", c_name, 0.0, "count", t0, labels={"model_name": "m"}),
        _make_hist_sample("agg_s1", s_name, 1.0, "seconds", t1, labels={"model_name": "m"}),
        _make_hist_sample("agg_c1", c_name, 2.0, "count", t1, labels={"model_name": "m"}),
        _make_hist_sample(
            "e0_s0", s_name, 0.0, "seconds", t0, labels={"model_name": "m", "engine": "0"}
        ),
        _make_hist_sample(
            "e0_c0", c_name, 0.0, "count", t0, labels={"model_name": "m", "engine": "0"}
        ),
        _make_hist_sample(
            "e0_s1", s_name, 1.0, "seconds", t1, labels={"model_name": "m", "engine": "0"}
        ),
        _make_hist_sample(
            "e0_c1", c_name, 2.0, "count", t1, labels={"model_name": "m", "engine": "0"}
        ),
    ]
    r_ov = compute_histogram_window_mean(overlap, base)
    assert r_ov.status == "INSUFFICIENT_EVIDENCE"
    assert r_ov.reason == "overlapping_label_series"
    assert r_ov.series_count == 2

    # 3b. Incomparable label key sets rejected (mutual exclusivity unprovable).
    incomp_keys = [
        _make_hist_sample(
            "k1_s0", s_name, 0.0, "seconds", t0, labels={"model_name": "m", "engine": "0"}
        ),
        _make_hist_sample(
            "k1_c0", c_name, 0.0, "count", t0, labels={"model_name": "m", "engine": "0"}
        ),
        _make_hist_sample(
            "k1_s1", s_name, 1.0, "seconds", t1, labels={"model_name": "m", "engine": "0"}
        ),
        _make_hist_sample(
            "k1_c1", c_name, 2.0, "count", t1, labels={"model_name": "m", "engine": "0"}
        ),
        _make_hist_sample(
            "k2_s0", s_name, 0.0, "seconds", t0, labels={"model_name": "m", "worker": "w0"}
        ),
        _make_hist_sample(
            "k2_c0", c_name, 0.0, "count", t0, labels={"model_name": "m", "worker": "w0"}
        ),
        _make_hist_sample(
            "k2_s1", s_name, 1.0, "seconds", t1, labels={"model_name": "m", "worker": "w0"}
        ),
        _make_hist_sample(
            "k2_c1", c_name, 2.0, "count", t1, labels={"model_name": "m", "worker": "w0"}
        ),
    ]
    r_ik = compute_histogram_window_mean(incomp_keys, base)
    assert r_ik.status == "INSUFFICIENT_EVIDENCE"
    assert r_ik.reason == "ambiguous_label_key_sets"

    # 4a. Mid-window _vllm_version change rejected.
    ver_chg = [
        _make_hist_sample(
            "v1_s0",
            s_name,
            0.0,
            "seconds",
            t0,
            labels={"model_name": "m", "_vllm_version": "0.7.3"},
        ),
        _make_hist_sample(
            "v1_c0", c_name, 0.0, "count", t0, labels={"model_name": "m", "_vllm_version": "0.7.3"}
        ),
        _make_hist_sample(
            "v1_s1",
            s_name,
            1.0,
            "seconds",
            t1,
            labels={"model_name": "m", "_vllm_version": "0.7.3"},
        ),
        _make_hist_sample(
            "v1_c1", c_name, 2.0, "count", t1, labels={"model_name": "m", "_vllm_version": "0.7.3"}
        ),
        _make_hist_sample(
            "v2_s2",
            s_name,
            2.0,
            "seconds",
            t2,
            labels={"model_name": "m", "_vllm_version": "0.7.4"},
        ),
        _make_hist_sample(
            "v2_c2", c_name, 4.0, "count", t2, labels={"model_name": "m", "_vllm_version": "0.7.4"}
        ),
        _make_hist_sample(
            "v2_s3",
            s_name,
            3.0,
            "seconds",
            t3,
            labels={"model_name": "m", "_vllm_version": "0.7.4"},
        ),
        _make_hist_sample(
            "v2_c3", c_name, 6.0, "count", t3, labels={"model_name": "m", "_vllm_version": "0.7.4"}
        ),
    ]
    r_ver = compute_histogram_window_mean(ver_chg, base)
    assert r_ver.status == "INSUFFICIENT_EVIDENCE"
    assert r_ver.reason == "vllm_version_discontinuity"
    assert r_ver.detected_vllm_versions == ["0.7.3", "0.7.4"]

    # 4b. Partial missing _vllm_version rejected.
    ver_partial = [
        _make_hist_sample(
            "vp_s0",
            s_name,
            0.0,
            "seconds",
            t0,
            labels={"model_name": "m", "_vllm_version": "0.7.3"},
        ),
        _make_hist_sample(
            "vp_c0", c_name, 0.0, "count", t0, labels={"model_name": "m", "_vllm_version": "0.7.3"}
        ),
        _make_hist_sample("vp_s1", s_name, 1.0, "seconds", t1, labels={"model_name": "m"}),
        _make_hist_sample("vp_c1", c_name, 2.0, "count", t1, labels={"model_name": "m"}),
    ]
    r_vp = compute_histogram_window_mean(ver_partial, base)
    assert r_vp.status == "INSUFFICIENT_EVIDENCE"
    assert r_vp.reason == "vllm_version_discontinuity"
    assert r_vp.detected_vllm_versions == ["0.7.3"]

    # 6. Incomplete preferred source recorded when lower-priority complete source is selected.
    fallback_src = [
        _make_hist_sample("pref_s0", s_name, 1.0, "seconds", t0, source="colab_vllm_telemetry"),
        _make_hist_sample("fb_s0", s_name, 1.0, "seconds", t0, source="vllm_metrics"),
        _make_hist_sample("fb_c0", c_name, 2.0, "count", t0, source="vllm_metrics"),
        _make_hist_sample("fb_s1", s_name, 2.5, "seconds", t1, source="vllm_metrics"),
        _make_hist_sample("fb_c1", c_name, 5.0, "count", t1, source="vllm_metrics"),
    ]
    r_fb = compute_histogram_window_mean(fallback_src, base)
    assert r_fb.status == "VALID"
    assert r_fb.source == "vllm_metrics"
    assert r_fb.ignored_incomplete_sources == ["colab_vllm_telemetry"]
    assert r_fb.to_metadata_dict()["ignored_incomplete_sources"] == ["colab_vllm_telemetry"]
    assert r_fb.mean_seconds == pytest.approx(0.5)


def test_histogram_bucket_coverage_stability_and_rejection_metadata() -> None:
    from app.intelligence.diagnostics import compute_histogram_window_mean

    base = "vllm_request_queue_time_seconds"
    s_name = f"{base}_sum"
    c_name = f"{base}_count"
    b_name = f"{base}_bucket"
    t0 = datetime(2027, 1, 1, 0, 0, 0, tzinfo=UTC)
    t1 = t0 + timedelta(seconds=2)
    t2 = t0 + timedelta(seconds=5)

    # 1. Two valid sum/count series where only one has bucket samples -> incomplete_bucket_coverage.
    partial_cov = [
        _make_hist_sample("e0s0", s_name, 0.0, "seconds", t0, labels={"engine": "0"}),
        _make_hist_sample("e0c0", c_name, 0.0, "count", t0, labels={"engine": "0"}),
        _make_hist_sample("e0s1", s_name, 1.0, "seconds", t1, labels={"engine": "0"}),
        _make_hist_sample("e0c1", c_name, 2.0, "count", t1, labels={"engine": "0"}),
        _make_hist_sample("e1s0", s_name, 0.0, "seconds", t0, labels={"engine": "1"}),
        _make_hist_sample("e1c0", c_name, 0.0, "count", t0, labels={"engine": "1"}),
        _make_hist_sample("e1s1", s_name, 2.0, "seconds", t1, labels={"engine": "1"}),
        _make_hist_sample("e1c1", c_name, 4.0, "count", t1, labels={"engine": "1"}),
        _make_hist_sample("e0b0_1", b_name, 0.0, "count", t0, labels={"engine": "0", "le": "0.5"}),
        _make_hist_sample("e0b0_i", b_name, 0.0, "count", t0, labels={"engine": "0", "le": "+Inf"}),
        _make_hist_sample("e0b1_1", b_name, 1.0, "count", t1, labels={"engine": "0", "le": "0.5"}),
        _make_hist_sample("e0b1_i", b_name, 2.0, "count", t1, labels={"engine": "0", "le": "+Inf"}),
    ]
    r_pc = compute_histogram_window_mean(partial_cov, base)
    assert r_pc.status == "INSUFFICIENT_EVIDENCE"
    assert r_pc.reason == "incomplete_bucket_coverage"
    assert r_pc.bucket_validation_status == "INVALID"
    assert r_pc.bucket_validation_reason == "incomplete_bucket_coverage"
    assert r_pc.source == "vllm_metrics"
    assert r_pc.series_count == 2
    assert r_pc.label_identities == [{"engine": "0"}, {"engine": "1"}]

    # Shared 3-scrape base with consistent _vllm_version and incomplete preferred source.
    lbl = {"model_name": "m", "_vllm_version": "0.7.3"}
    sc_base = [
        _make_hist_sample("pref_s0", s_name, 0.0, "seconds", t0, source="colab_vllm_telemetry"),
        _make_hist_sample("s0", s_name, 0.0, "seconds", t0, labels=lbl),
        _make_hist_sample("c0", c_name, 2.0, "count", t0, labels=lbl),
        _make_hist_sample("s1", s_name, 1.0, "seconds", t1, labels=lbl),
        _make_hist_sample("c1", c_name, 4.0, "count", t1, labels=lbl),
        _make_hist_sample("s2", s_name, 2.0, "seconds", t2, labels=lbl),
        _make_hist_sample("c2", c_name, 6.0, "count", t2, labels=lbl),
    ]

    # 2a. Valid stable boundary set across all 3 scrapes -> VALID.
    stable_bkts = sc_base + [
        _make_hist_sample("b0_05", b_name, 1.0, "count", t0, labels={**lbl, "le": "0.5"}),
        _make_hist_sample("b0_10", b_name, 2.0, "count", t0, labels={**lbl, "le": "1.0"}),
        _make_hist_sample("b0_inf", b_name, 2.0, "count", t0, labels={**lbl, "le": "+Inf"}),
        _make_hist_sample("b1_05", b_name, 2.0, "count", t1, labels={**lbl, "le": "0.5"}),
        _make_hist_sample("b1_10", b_name, 4.0, "count", t1, labels={**lbl, "le": "1.0"}),
        _make_hist_sample("b1_inf", b_name, 4.0, "count", t1, labels={**lbl, "le": "+Inf"}),
        _make_hist_sample("b2_05", b_name, 3.0, "count", t2, labels={**lbl, "le": "0.5"}),
        _make_hist_sample("b2_10", b_name, 6.0, "count", t2, labels={**lbl, "le": "1.0"}),
        _make_hist_sample("b2_inf", b_name, 6.0, "count", t2, labels={**lbl, "le": "+Inf"}),
    ]
    r_stable = compute_histogram_window_mean(stable_bkts, base)
    assert r_stable.status == "VALID"
    assert r_stable.bucket_validation_status == "VALID"
    assert r_stable.source == "vllm_metrics"
    assert r_stable.ignored_incomplete_sources == ["colab_vllm_telemetry"]
    assert r_stable.detected_vllm_versions == ["0.7.3"]
    assert r_stable.series_count == 1
    assert r_stable.scrape_count == 3

    # 2b. Missing finite boundary (le="1.0") at intermediate scrape t1 -> rejected with metadata.
    missing_mid = [s for s in stable_bkts if s.id != "b1_10"]
    r_mm = compute_histogram_window_mean(missing_mid, base)
    assert r_mm.status == "INSUFFICIENT_EVIDENCE"
    assert r_mm.reason == "inconsistent_bucket_boundaries"
    assert r_mm.bucket_validation_status == "INVALID"
    assert r_mm.bucket_validation_reason == "inconsistent_bucket_boundaries"
    assert r_mm.source == "vllm_metrics"
    assert r_mm.ignored_incomplete_sources == ["colab_vllm_telemetry"]
    assert r_mm.detected_vllm_versions == ["0.7.3"]
    assert r_mm.series_count == 1
    assert r_mm.label_identities == [{"_vllm_version": "0.7.3", "model_name": "m"}]

    # 2c. Newly appearing boundary (le="2.0") at t2 -> rejected with full context metadata.
    new_bound = stable_bkts + [
        _make_hist_sample("b2_20", b_name, 6.0, "count", t2, labels={**lbl, "le": "2.0"}),
    ]
    r_nb = compute_histogram_window_mean(new_bound, base)
    assert r_nb.status == "INSUFFICIENT_EVIDENCE"
    assert r_nb.reason == "inconsistent_bucket_boundaries"
    assert r_nb.bucket_validation_status == "INVALID"
    assert r_nb.bucket_validation_reason == "inconsistent_bucket_boundaries"
    assert r_nb.ignored_incomplete_sources == ["colab_vllm_telemetry"]
    assert r_nb.detected_vllm_versions == ["0.7.3"]
    assert r_nb.series_count == 1

    # 3. Inner loop non-bucket rejection (counter reset) retains complete centralized metadata.
    reset_with_ctx = [
        _make_hist_sample("pref_s0", s_name, 0.0, "seconds", t0, source="colab_vllm_telemetry"),
        _make_hist_sample("s0", s_name, 2.0, "seconds", t0, labels=lbl),
        _make_hist_sample("c0", c_name, 4.0, "count", t0, labels=lbl),
        _make_hist_sample("s1", s_name, 1.0, "seconds", t1, labels=lbl),
        _make_hist_sample("c1", c_name, 2.0, "count", t1, labels=lbl),
    ]
    r_rst = compute_histogram_window_mean(reset_with_ctx, base)
    assert r_rst.status == "INSUFFICIENT_EVIDENCE"
    assert r_rst.reason == "counter_reset_detected"
    assert r_rst.source == "vllm_metrics"
    assert r_rst.ignored_incomplete_sources == ["colab_vllm_telemetry"]
    assert r_rst.detected_vllm_versions == ["0.7.3"]
    assert r_rst.series_count == 1
    assert r_rst.label_identities == [{"_vllm_version": "0.7.3", "model_name": "m"}]
    assert r_rst.bucket_validation_status == "NOT_PRESENT"
