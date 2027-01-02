"""Focused CPU-only tests for Stage 2A hardened NCU DRAM bandwidth importer."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.enums import BenchmarkStatus, FindingStatus, ProvenanceTag
from app.data.models import (
    Base,
    BenchmarkRun,
    HardwareProfile,
    MetricSample,
    ModelSpec,
    Workload,
)
from app.intelligence.rules import evaluate_rule_c_memory_bandwidth_decode
from app.measurement.ncu_importer import (
    CANONICAL_DRAM_BW_METRIC,
    PER_KERNEL_DRAM_BW_METRIC,
    NcuImportError,
    import_ncu_dram_bandwidth_json,
)

_CSV_SHA_A = hashlib.sha256(b"dummy-ncu-csv-a").hexdigest()
_CSV_SHA_B = hashlib.sha256(b"dummy-ncu-csv-b").hexdigest()
_L4_UUID = "GPU-00000000-1111-2222-3333-444444444444"
_OTHER_UUID = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
_HOST_ID = "colab-l4-host"
_T0 = datetime(2026, 12, 31, 10, 0, 0, tzinfo=UTC)
_T1 = _T0 + timedelta(seconds=30)
_NOW = _T0 + timedelta(hours=2)


def _make_temp_session(tmp_path: Path) -> tuple[Any, Session]:
    db_path = tmp_path / "ncu_test.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}", future=True)
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    return engine, session


def _seed_run(
    session: Session,
    run_id: str = "ncu-run-1",
    *,
    gpu_uuid: str | None = _L4_UUID,
    hw_uuid: str | None = _L4_UUID,
    peak_bw: float | None = 300.0,
    started_at: datetime | None = _T0,
    completed_at: datetime | None = _T1,
    collector_host_id: str | None = _HOST_ID,
) -> BenchmarkRun:
    ms = ModelSpec(model_name="Qwen/Qwen2.5-1.5B-Instruct")
    hw = HardwareProfile(
        gpu_model="NVIDIA L4",
        gpu_uuid=hw_uuid,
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
        gpu_uuid=gpu_uuid,
        collector_host_id=collector_host_id,
        repetition_group_id="grp-1",
        repetition_index=0,
        started_at=started_at,
        completed_at=completed_at,
    )
    session.add(run)
    session.add(
        MetricSample(
            benchmark_id=run_id,
            metric_name="gpu_sm_utilization_pct",
            value=42.0,
            unit="%",
            timestamp=_T0,
            source="nvml",
            provenance=ProvenanceTag.MEASURED.value,
        )
    )
    session.commit()
    return run


def _write_json(tmp_path: Path, name: str, payload: Any) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _derived_rec(
    benchmark_id: str,
    inv_id: str,
    kernel_name: str,
    read_bytes: float,
    write_bytes: float,
    duration_s: float,
    *,
    timestamp: str = "2026-12-31T10:05:00+00:00",
    unit: str = "GB/s",
    provenance: str = "MEASURED",
    raw_metric_name: str = "dram__bytes_read.sum+dram__bytes_write.sum/gpu__time_duration.sum",
    method: str | None = "si_bytes_over_duration",
    extra_labels: dict[str, Any] | None = None,
) -> dict[str, Any]:
    val = round((read_bytes + write_bytes) / (duration_s * 1e9), 6)
    labels: dict[str, Any] = {
        "ncu_invocation_id": inv_id,
        "kernel_name": kernel_name,
        "raw_read_bytes": read_bytes,
        "raw_write_bytes": write_bytes,
        "duration_s": duration_s,
    }
    if method is not None:
        labels["method"] = method
    if extra_labels:
        labels.update(extra_labels)
    return {
        "benchmark_id": benchmark_id,
        "metric_name": CANONICAL_DRAM_BW_METRIC,
        "value": val,
        "unit": unit,
        "timestamp": timestamp,
        "source": "nsight_compute",
        "provenance": provenance,
        "raw_metric_name": raw_metric_name,
        "labels_json": labels,
    }


def _direct_rec(
    benchmark_id: str,
    inv_id: str,
    kernel_name: str,
    value_gbps: float,
    *,
    timestamp: str = "2026-12-31T10:05:00+00:00",
    raw_unit: str | None = "Gbyte/second",
) -> dict[str, Any]:
    labels: dict[str, Any] = {
        "ncu_invocation_id": inv_id,
        "kernel_name": kernel_name,
        "method": "direct_ncu_dram_bytes_per_second",
    }
    if raw_unit is not None:
        labels["raw_unit"] = raw_unit
    return {
        "benchmark_id": benchmark_id,
        "metric_name": CANONICAL_DRAM_BW_METRIC,
        "value": value_gbps,
        "unit": "GB/s",
        "timestamp": timestamp,
        "source": "nsight_compute",
        "provenance": "MEASURED",
        "raw_metric_name": "dram__bytes.sum.per_second",
        "labels_json": labels,
    }


def _unavail_rec(
    benchmark_id: str,
    inv_id: str,
    kernel_name: str,
    *,
    timestamp: str = "2026-12-31T10:05:00+00:00",
) -> dict[str, Any]:
    return {
        "benchmark_id": benchmark_id,
        "metric_name": CANONICAL_DRAM_BW_METRIC,
        "value": None,
        "unit": "GB/s",
        "timestamp": timestamp,
        "source": "nsight_compute",
        "provenance": "UNAVAILABLE",
        "raw_metric_name": None,
        "labels_json": {
            "ncu_invocation_id": inv_id,
            "kernel_name": kernel_name,
            "reason": "missing_required_ncu_counters",
        },
    }


def test_valid_single_and_dry_run_behaviour(tmp_path: Path) -> None:
    engine, session = _make_temp_session(tmp_path)
    try:
        run = _seed_run(session)
        p = _write_json(
            tmp_path,
            "single.json",
            [_derived_rec(run.id, "0", "gemv_bf16", 180e6, 60e6, 1e-3)],
        )
        captured_at = _T0 + timedelta(minutes=2)

        # Default dry_run=True writes zero rows and reports inserted counts honestly as 0 / False.
        dry = import_ncu_dram_bandwidth_json(
            session,
            json_path=p,
            target_benchmark_id=run.id,
            gpu_uuid=_L4_UUID,
            collector_host_id=_HOST_ID,
            source_csv_sha256=_CSV_SHA_A,
            captured_at=captured_at,
            now=_NOW,
        )
        assert dry.dry_run is True
        assert dry.per_kernel_inserted == 0
        assert dry.aggregate_emitted is True
        assert dry.aggregate_inserted is False
        assert dry.aggregate_value_gbps == pytest.approx(240.0)
        assert session.query(MetricSample).filter_by(source="nsight_compute").count() == 0

        # Explicit dry_run=False inserts per-kernel AND single-kernel canonical aggregate.
        real = import_ncu_dram_bandwidth_json(
            session,
            json_path=p,
            target_benchmark_id=run.id,
            gpu_uuid=_L4_UUID,
            collector_host_id=_HOST_ID,
            source_csv_sha256=_CSV_SHA_A,
            captured_at=captured_at,
            dry_run=False,
            now=_NOW,
        )
        assert real.per_kernel_inserted == 1
        assert real.aggregate_inserted is True
        rows = session.query(MetricSample).filter_by(source="nsight_compute").all()
        assert len(rows) == 2
        agg_row = next(r for r in rows if r.metric_name == CANONICAL_DRAM_BW_METRIC)
        kern_row = next(r for r in rows if r.metric_name == PER_KERNEL_DRAM_BW_METRIC)
        assert agg_row.value == pytest.approx(240.0)
        assert agg_row.labels_json["record_role"] == "canonical_aggregate"
        assert agg_row.labels_json["isolated_from_benchmark_timings"] is True
        assert agg_row.labels_json["capture_mode"] == "offline_ncu_replay"
        assert agg_row.labels_json["source_csv_sha256"] == _CSV_SHA_A
        assert kern_row.labels_json["record_role"] == "per_kernel"

        res_c = evaluate_rule_c_memory_bandwidth_decode(session, run.id)
        assert res_c.finding.status == FindingStatus.DETECTED
        assert res_c.observed_values["achieved_dram_bandwidth_mean_gbps"] == pytest.approx(240.0)
    finally:
        session.close()
        engine.dispose()


def test_multi_kernel_aggregation_disabled_even_if_caller_claims_sequential(
    tmp_path: Path,
) -> None:
    engine, session = _make_temp_session(tmp_path)
    try:
        run = _seed_run(session, peak_bw=300.0)
        p_multi = _write_json(
            tmp_path,
            "multi.json",
            [
                _derived_rec(run.id, "0", "k_short", 200e6, 50e6, 1e-3),
                _derived_rec(run.id, "1", "k_long", 700e6, 200e6, 9e-3),
            ],
        )
        res = import_ncu_dram_bandwidth_json(
            session,
            json_path=p_multi,
            target_benchmark_id=run.id,
            gpu_uuid=_L4_UUID,
            collector_host_id=_HOST_ID,
            source_csv_sha256=_CSV_SHA_A,
            captured_at=_T0 + timedelta(minutes=5),
            kernel_execution_model="non_overlapping_sequential",
            dry_run=False,
            now=_NOW,
        )
        assert res.per_kernel_inserted == 2
        assert res.aggregate_emitted is False
        assert res.aggregate_inserted is False
        assert (
            res.aggregate_skipped_reason
            == "multi_kernel_aggregation_disabled_missing_execution_evidence"
        )
        assert any("was not trusted" in w for w in res.warnings)
        # Rule C remains INSUFFICIENT_EVIDENCE with only per-kernel records present.
        assert evaluate_rule_c_memory_bandwidth_decode(session, run.id).finding.status == (
            FindingStatus.INSUFFICIENT_EVIDENCE
        )
    finally:
        session.close()
        engine.dispose()


def test_two_csv_hashes_label_drift_and_canonical_conflict(tmp_path: Path) -> None:
    engine, session = _make_temp_session(tmp_path)
    try:
        run = _seed_run(session, peak_bw=300.0)
        cap_at = _T0 + timedelta(minutes=5)
        p_a = _write_json(
            tmp_path, "csv_a.json", [_derived_rec(run.id, "0", "gemv", 240e6, 0.0, 1e-3)]
        )
        first = import_ncu_dram_bandwidth_json(
            session,
            json_path=p_a,
            target_benchmark_id=run.id,
            gpu_uuid=_L4_UUID,
            collector_host_id=_HOST_ID,
            source_csv_sha256=_CSV_SHA_A,
            captured_at=cap_at,
            dry_run=False,
            now=_NOW,
        )
        assert first.per_kernel_inserted == 1
        assert first.aggregate_inserted is True

        # Exact re-import is idempotent.
        idem = import_ncu_dram_bandwidth_json(
            session,
            json_path=p_a,
            target_benchmark_id=run.id,
            gpu_uuid=_L4_UUID,
            collector_host_id=_HOST_ID,
            source_csv_sha256=_CSV_SHA_A,
            captured_at=cap_at,
            dry_run=False,
            now=_NOW,
        )
        assert idem.per_kernel_inserted == 0
        assert idem.aggregate_inserted is False
        assert idem.duplicates_skipped == 2

        # Label drift (changed auxiliary 'note') with same identity/value does NOT duplicate row.
        p_drift = _write_json(
            tmp_path,
            "csv_a_drift.json",
            [
                _derived_rec(
                    run.id, "0", "gemv", 240e6, 0.0, 1e-3, extra_labels={"note": "re-tagged"}
                )
            ],
        )
        drift = import_ncu_dram_bandwidth_json(
            session,
            json_path=p_drift,
            target_benchmark_id=run.id,
            gpu_uuid=_L4_UUID,
            collector_host_id=_HOST_ID,
            source_csv_sha256=_CSV_SHA_A,
            captured_at=cap_at,
            dry_run=False,
            now=_NOW,
        )
        assert drift.per_kernel_inserted == 0
        assert drift.aggregate_inserted is False
        assert drift.duplicates_skipped == 2
        assert session.query(MetricSample).filter_by(source="nsight_compute").count() == 2

        # Different source_csv_sha256 must NOT create a second canonical aggregate.
        p_b = _write_json(
            tmp_path, "csv_b.json", [_derived_rec(run.id, "0", "gemv", 120e6, 0.0, 1e-3)]
        )
        with pytest.raises(NcuImportError, match="already has canonical"):
            import_ncu_dram_bandwidth_json(
                session,
                json_path=p_b,
                target_benchmark_id=run.id,
                gpu_uuid=_L4_UUID,
                collector_host_id=_HOST_ID,
                source_csv_sha256=_CSV_SHA_B,
                captured_at=cap_at,
                dry_run=False,
                now=_NOW,
            )

        # Conflicting value under the same source_csv_sha256 raises NcuImportError.
        p_conf = _write_json(
            tmp_path, "csv_a_conflict.json", [_derived_rec(run.id, "0", "gemv", 150e6, 0.0, 1e-3)]
        )
        with pytest.raises(NcuImportError, match="Conflicting duplicate"):
            import_ncu_dram_bandwidth_json(
                session,
                json_path=p_conf,
                target_benchmark_id=run.id,
                gpu_uuid=_L4_UUID,
                collector_host_id=_HOST_ID,
                source_csv_sha256=_CSV_SHA_A,
                captured_at=cap_at,
                dry_run=False,
                now=_NOW,
            )
    finally:
        session.close()
        engine.dispose()


def test_split_batch_unavailable_blocks_canonical_aggregate(tmp_path: Path) -> None:
    engine, session = _make_temp_session(tmp_path)
    try:
        run = _seed_run(session, "ncu-split")
        cap_at = _T0 + timedelta(minutes=5)

        # Import UNAVAILABLE record first for CSV_SHA_A.
        p_u = _write_json(tmp_path, "u.json", [_unavail_rec(run.id, "1", "k_missing")])
        ru = import_ncu_dram_bandwidth_json(
            session,
            json_path=p_u,
            target_benchmark_id=run.id,
            gpu_uuid=_L4_UUID,
            collector_host_id=_HOST_ID,
            source_csv_sha256=_CSV_SHA_A,
            captured_at=cap_at,
            dry_run=False,
            now=_NOW,
        )
        assert ru.unavailable_recorded == 1
        assert ru.aggregate_emitted is False

        # Subsequent MEASURED record for the SAME CSV_SHA_A must NOT emit canonical aggregate.
        p_m = _write_json(tmp_path, "m.json", [_derived_rec(run.id, "0", "k_ok", 240e6, 0.0, 1e-3)])
        rm = import_ncu_dram_bandwidth_json(
            session,
            json_path=p_m,
            target_benchmark_id=run.id,
            gpu_uuid=_L4_UUID,
            collector_host_id=_HOST_ID,
            source_csv_sha256=_CSV_SHA_A,
            captured_at=cap_at,
            dry_run=False,
            now=_NOW,
        )
        assert rm.per_kernel_inserted == 1
        assert rm.aggregate_emitted is False
        assert rm.aggregate_skipped_reason == "incomplete_capture_contains_unavailable_records"
        assert evaluate_rule_c_memory_bandwidth_decode(session, run.id).finding.status == (
            FindingStatus.INSUFFICIENT_EVIDENCE
        )

        # Reverse order on fresh run: MEASURED canonical first, then UNAVAILABLE -> conflict error.
        run2 = _seed_run(session, "ncu-split-rev")
        p_m2 = _write_json(
            tmp_path, "m2.json", [_derived_rec(run2.id, "0", "k_ok", 240e6, 0.0, 1e-3)]
        )
        import_ncu_dram_bandwidth_json(
            session,
            json_path=p_m2,
            target_benchmark_id=run2.id,
            gpu_uuid=_L4_UUID,
            collector_host_id=_HOST_ID,
            source_csv_sha256=_CSV_SHA_B,
            captured_at=cap_at,
            dry_run=False,
            now=_NOW,
        )
        p_u2 = _write_json(tmp_path, "u2.json", [_unavail_rec(run2.id, "1", "k_missing")])
        with pytest.raises(NcuImportError, match="conflicts with incomplete or multi-kernel"):
            import_ncu_dram_bandwidth_json(
                session,
                json_path=p_u2,
                target_benchmark_id=run2.id,
                gpu_uuid=_L4_UUID,
                collector_host_id=_HOST_ID,
                source_csv_sha256=_CSV_SHA_B,
                captured_at=cap_at,
                dry_run=False,
                now=_NOW,
            )
    finally:
        session.close()
        engine.dispose()


def test_method_allowlist_host_gpu_and_timestamp_validation(tmp_path: Path) -> None:
    engine, session = _make_temp_session(tmp_path)
    try:
        run = _seed_run(session, gpu_uuid=_L4_UUID, hw_uuid=_L4_UUID, collector_host_id=_HOST_ID)
        cap_replay = _T0 + timedelta(minutes=5)
        cap_inline = _T0 + timedelta(seconds=15)

        # Unknown and missing measurement methods rejected.
        for label, bad_method in (("unknown", "manual_estimate"), ("missing", None)):
            p_m = _write_json(
                tmp_path,
                f"method_{label}.json",
                [_derived_rec(run.id, "0", "k", 100e6, 0.0, 1e-3, method=bad_method)],
            )
            with pytest.raises(NcuImportError, match="measurement method"):
                import_ncu_dram_bandwidth_json(
                    session,
                    json_path=p_m,
                    target_benchmark_id=run.id,
                    gpu_uuid=_L4_UUID,
                    collector_host_id=_HOST_ID,
                    source_csv_sha256=_CSV_SHA_A,
                    captured_at=cap_replay,
                    now=_NOW,
                )

        # Direct method valid & missing raw_unit rejected.
        p_dir_ok = _write_json(tmp_path, "dir_ok.json", [_direct_rec(run.id, "0", "k", 210.0)])
        d_ok = import_ncu_dram_bandwidth_json(
            session,
            json_path=p_dir_ok,
            target_benchmark_id=run.id,
            gpu_uuid=_L4_UUID,
            collector_host_id=_HOST_ID,
            source_csv_sha256=_CSV_SHA_A,
            captured_at=cap_replay,
            now=_NOW,
        )
        assert d_ok.aggregate_emitted is True
        assert d_ok.aggregate_value_gbps == pytest.approx(210.0)

        p_dir_bad = _write_json(
            tmp_path, "dir_bad.json", [_direct_rec(run.id, "0", "k", 210.0, raw_unit=None)]
        )
        with pytest.raises(NcuImportError, match="raw_unit"):
            import_ncu_dram_bandwidth_json(
                session,
                json_path=p_dir_bad,
                target_benchmark_id=run.id,
                gpu_uuid=_L4_UUID,
                collector_host_id=_HOST_ID,
                source_csv_sha256=_CSV_SHA_A,
                captured_at=cap_replay,
                now=_NOW,
            )

        # Derived SI recomputation mismatch rejected.
        bad_calc = _derived_rec(run.id, "0", "k", 100e6, 0.0, 1e-3)
        bad_calc["value"] = 250.0
        p_bc = _write_json(tmp_path, "bad_calc.json", [bad_calc])
        with pytest.raises(NcuImportError, match="disagrees with derived SI rate"):
            import_ncu_dram_bandwidth_json(
                session,
                json_path=p_bc,
                target_benchmark_id=run.id,
                gpu_uuid=_L4_UUID,
                collector_host_id=_HOST_ID,
                source_csv_sha256=_CSV_SHA_A,
                captured_at=cap_replay,
                now=_NOW,
            )

        # Missing & mismatched collector_host_id rejected.
        p_ok = _write_json(tmp_path, "ok.json", [_derived_rec(run.id, "0", "k", 100e6, 0.0, 1e-3)])
        with pytest.raises(NcuImportError, match="collector_host_id is required"):
            import_ncu_dram_bandwidth_json(
                session,
                json_path=p_ok,
                target_benchmark_id=run.id,
                gpu_uuid=_L4_UUID,
                collector_host_id=None,
                source_csv_sha256=_CSV_SHA_A,
                captured_at=cap_replay,
                now=_NOW,
            )
        with pytest.raises(NcuImportError, match="collector_host_id mismatch"):
            import_ncu_dram_bandwidth_json(
                session,
                json_path=p_ok,
                target_benchmark_id=run.id,
                gpu_uuid=_L4_UUID,
                collector_host_id="wrong-host",
                source_csv_sha256=_CSV_SHA_A,
                captured_at=cap_replay,
                now=_NOW,
            )

        # HardwareProfile GPU UUID mismatch rejected.
        run_hw_mm = _seed_run(session, "hw-mm", gpu_uuid=_L4_UUID, hw_uuid=_OTHER_UUID)
        p_hw = _write_json(
            tmp_path, "hw.json", [_derived_rec(run_hw_mm.id, "0", "k", 100e6, 0.0, 1e-3)]
        )
        with pytest.raises(NcuImportError, match="HardwareProfile GPU UUID mismatch"):
            import_ncu_dram_bandwidth_json(
                session,
                json_path=p_hw,
                target_benchmark_id=run_hw_mm.id,
                gpu_uuid=_L4_UUID,
                collector_host_id=_HOST_ID,
                source_csv_sha256=_CSV_SHA_A,
                captured_at=cap_replay,
                now=_NOW,
            )

        # Offline replay cannot have captured_at inside [started_at, completed_at].
        with pytest.raises(NcuImportError, match="must follow BenchmarkRun.completed_at"):
            import_ncu_dram_bandwidth_json(
                session,
                json_path=p_ok,
                target_benchmark_id=run.id,
                gpu_uuid=_L4_UUID,
                collector_host_id=_HOST_ID,
                source_csv_sha256=_CSV_SHA_A,
                captured_at=cap_inline,
                capture_mode="offline_ncu_replay",
                now=_NOW,
            )

        # Future captured_at rejected.
        with pytest.raises(NcuImportError, match="future clock skew"):
            import_ncu_dram_bandwidth_json(
                session,
                json_path=p_ok,
                target_benchmark_id=run.id,
                gpu_uuid=_L4_UUID,
                collector_host_id=_HOST_ID,
                source_csv_sha256=_CSV_SHA_A,
                captured_at=_NOW + timedelta(hours=1),
                now=_NOW,
            )

        # Invalid per-record timestamp (naive & outside inline window & future).
        p_naive = _write_json(
            tmp_path,
            "naive_rec.json",
            [_derived_rec(run.id, "0", "k", 100e6, 0.0, 1e-3, timestamp="2026-12-31T10:00:15")],
        )
        with pytest.raises(NcuImportError, match="timezone"):
            import_ncu_dram_bandwidth_json(
                session,
                json_path=p_naive,
                target_benchmark_id=run.id,
                gpu_uuid=_L4_UUID,
                collector_host_id=_HOST_ID,
                source_csv_sha256=_CSV_SHA_A,
                captured_at=cap_replay,
                now=_NOW,
            )

        p_inline_out = _write_json(
            tmp_path,
            "inline_out.json",
            [
                _derived_rec(
                    run.id, "0", "k", 100e6, 0.0, 1e-3, timestamp="2026-12-31T10:10:00+00:00"
                )
            ],
        )
        with pytest.raises(NcuImportError, match="outside BenchmarkRun window"):
            import_ncu_dram_bandwidth_json(
                session,
                json_path=p_inline_out,
                target_benchmark_id=run.id,
                gpu_uuid=_L4_UUID,
                collector_host_id=_HOST_ID,
                source_csv_sha256=_CSV_SHA_A,
                captured_at=cap_inline,
                capture_mode="inline_ncu",
                now=_NOW,
            )

        # Secret hygiene never leaks credential value.
        secret_val = "hf_" + ("Z" * 24)
        p_sec = _write_json(
            tmp_path,
            "secret.json",
            [_derived_rec(run.id, "0", "k", 100e6, 0.0, 1e-3, extra_labels={"note": secret_val})],
        )
        with pytest.raises(NcuImportError, match="credential") as exc_info:
            import_ncu_dram_bandwidth_json(
                session,
                json_path=p_sec,
                target_benchmark_id=run.id,
                gpu_uuid=_L4_UUID,
                collector_host_id=_HOST_ID,
                source_csv_sha256=_CSV_SHA_A,
                captured_at=cap_replay,
                now=_NOW,
            )
        assert secret_val not in str(exc_info.value)
    finally:
        session.close()
        engine.dispose()


def test_rule_c_blocks_raw_per_kernel_and_multiple_ncu_canonicals(tmp_path: Path) -> None:
    engine, session = _make_temp_session(tmp_path)
    try:
        # 1. Wrong unit rejected.
        r_unit = _seed_run(session, "rule-c-bad-unit", peak_bw=300.0)
        session.add(
            MetricSample(
                benchmark_id=r_unit.id,
                metric_name=CANONICAL_DRAM_BW_METRIC,
                value=260.0,
                unit="MB/s",
                timestamp=_T0,
                source="nsight_compute",
                provenance=ProvenanceTag.MEASURED.value,
                labels_json={"record_role": "canonical_aggregate"},
            )
        )
        session.commit()
        assert evaluate_rule_c_memory_bandwidth_decode(session, r_unit.id).finding.status == (
            FindingStatus.INSUFFICIENT_EVIDENCE
        )

        # 2. Raw per-kernel NCU parser row (missing record_role='canonical_aggregate') blocked.
        r_raw = _seed_run(session, "rule-c-raw-ncu", peak_bw=300.0)
        session.add(
            MetricSample(
                benchmark_id=r_raw.id,
                metric_name=CANONICAL_DRAM_BW_METRIC,
                value=260.0,
                unit="GB/s",
                timestamp=_T0,
                source="nsight_compute",
                provenance=ProvenanceTag.MEASURED.value,
                labels_json={"ncu_invocation_id": "0", "kernel_name": "gemv_bf16"},
            )
        )
        session.commit()
        assert evaluate_rule_c_memory_bandwidth_decode(session, r_raw.id).finding.status == (
            FindingStatus.INSUFFICIENT_EVIDENCE
        )

        # 3. Multiple canonical nsight_compute rows on same benchmark rejected (never averaged).
        r_dup_agg = _seed_run(session, "rule-c-multi-canon", peak_bw=300.0)
        for v in (240.0, 260.0):
            session.add(
                MetricSample(
                    benchmark_id=r_dup_agg.id,
                    metric_name=CANONICAL_DRAM_BW_METRIC,
                    value=v,
                    unit="GB/s",
                    timestamp=_T0,
                    source="nsight_compute",
                    provenance=ProvenanceTag.MEASURED.value,
                    labels_json={"record_role": "canonical_aggregate"},
                )
            )
        session.commit()
        assert evaluate_rule_c_memory_bandwidth_decode(session, r_dup_agg.id).finding.status == (
            FindingStatus.INSUFFICIENT_EVIDENCE
        )
    finally:
        session.close()
        engine.dispose()
