"""Deterministic tests for Prompt 04.2 hardened diagnostics suite and API integration.

NOTE: All tests here use deterministic synthetic (``SIMULATED``) fixtures unless explicitly
testing the read-only Colab DB. Synthetic test results are NEVER real hardware validation.
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path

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
) -> None:
    session.add(
        MetricSample(
            benchmark_id=benchmark_id,
            metric_name=name,
            value=value,
            unit=unit,
            timestamp=ts,
            source=source,
            provenance=provenance.value,
            labels_json=labels,
        )
    )


def test_gpu_compute_saturation_requires_corroboration(db_session: Session) -> None:
    t0 = datetime(2026, 12, 29, 0, 0, 0, tzinfo=UTC)

    # SM util alone -> INSUFFICIENT_EVIDENCE (never infer from a single metric!).
    r_solo = _seed_run(db_session, "comp-solo")
    _add(db_session, r_solo.id, "gpu_sm_utilization_pct", 96.0, "%", t0)
    db_session.commit()
    res_solo = evaluate_gpu_compute_saturation(db_session, r_solo.id)
    assert res_solo.finding.status == FindingStatus.INSUFFICIENT_EVIDENCE

    # SM util + active running + power -> DETECTED.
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
    db_session.commit()
    res_pos = evaluate_gpu_compute_saturation(db_session, r_pos.id)
    assert res_pos.finding.status == FindingStatus.DETECTED
    assert res_pos.categorical_confidence == "MEDIUM"

    # Co-saturated high SM + high achieved BW -> both rules disclose ambiguity honestly.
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
    assert res_comp.finding.status == FindingStatus.DETECTED
    assert "co-saturated" in res_comp.finding.explanation
    assert res_comp.categorical_confidence == "LOW"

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
    t0 = datetime(2026, 12, 29, 0, 0, 0, tzinfo=UTC)

    # Server histograms: decode dominated.
    r_dec = _seed_run(db_session, "phase-decode")
    _add(db_session, r_dec.id, "vllm_request_prefill_time_seconds_sum", 1.0, "seconds", t0)
    _add(db_session, r_dec.id, "vllm_request_prefill_time_seconds_count", 10.0, "count", t0)
    _add(db_session, r_dec.id, "vllm_request_decode_time_seconds_sum", 9.0, "seconds", t0)
    _add(db_session, r_dec.id, "vllm_request_decode_time_seconds_count", 10.0, "count", t0)
    db_session.commit()
    res_dec = evaluate_decode_vs_prefill_bottleneck(db_session, r_dec.id)
    assert res_dec.finding.status == FindingStatus.DETECTED
    assert res_dec.observed_values["dominant_phase"] == "DECODE_DOMINATED"

    # Streaming TTFT/TPOT fallback -> ESTIMATED provenance!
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
    assert res_pre.finding.status == FindingStatus.DETECTED
    assert res_pre.observed_values["dominant_phase"] == "PREFILL_DOMINATED"
    assert res_pre.finding.provenance == ProvenanceTag.ESTIMATED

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
