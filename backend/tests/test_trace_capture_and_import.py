"""Unit tests for scripts/capture_real_gpu.py validation, evaluators, and SQLite import."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
from sqlalchemy.orm import Session

from app.data.models import BenchmarkRun, MetricSample

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "capture_real_gpu.py"


def _load_capture_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("capture_real_gpu", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["capture_real_gpu"] = mod
    spec.loader.exec_module(mod)
    return mod


def _sample_archive_fixture(
    *, bench_id: str = "real-test-001", launch_cmd: str = "vllm serve m"
) -> dict:
    # Test-only fixture kept strictly in memory/tmp_path, never written to data/traces/.
    return {
        "schema_version": "1.0.0",
        "captured_at": "2026-12-28T00:00:00+00:00",
        "scenario": "run_a_healthy_baseline",
        "runs": [
            {
                "scenario": "run_a_healthy_baseline",
                "benchmark_run": {
                    "id": bench_id,
                    "status": "COMPLETED",
                    "full_vllm_launch_command": launch_cmd,
                    "vllm_version": "0.7.3",
                    "repetition_group_id": "grp-a",
                    "repetition_index": 0,
                    "concurrency": 2,
                    "max_in_flight_requests": 2,
                    "overload_policy": "BLOCK",
                    "warmup_request_count": 1,
                    "measured_request_count": 3,
                },
                "model_spec": {"model_name": "example/model"},
                "hardware_profile": {
                    "gpu_model": "Example GPU",
                    "hardware_spec_provenance": "UNAVAILABLE",
                },
                "workload": {
                    "workload_name": "wl-test",
                    "workload_type": "text_generation",
                    "prompt_length": 64,
                    "output_length": 32,
                    "concurrency": 2,
                    "cache_control": "unique_prefixes",
                },
                "metric_samples": [
                    {
                        "benchmark_id": bench_id,
                        "metric_name": "dram_bandwidth_achieved_gbps",
                        "value": None,
                        "unit": "GB/s",
                        "timestamp": "2026-12-28T00:00:01+00:00",
                        "source": "hardware_profiler",
                        "provenance": "UNAVAILABLE",
                    },
                    {
                        "benchmark_id": bench_id,
                        "metric_name": "output_tokens_per_sec",
                        "value": 100.0,
                        "unit": "tokens/s",
                        "timestamp": "2026-12-28T00:00:02+00:00",
                        "source": "test_fixture",
                        "provenance": "SIMULATED",
                    },
                ],
            }
        ],
    }


def test_run_b_requires_actual_preemption_increase() -> None:
    mod = _load_capture_module()
    no_preempt = mod.evaluate_run_b_preemption_hypothesis(
        preemption_counts=[0.0, 0.0, 0.0],
        kv_cache_ratios=[0.92, 0.96, 0.98],
    )
    assert no_preempt["status"] == "HYPOTHESIS_NOT_TRIGGERED"

    triggered = mod.evaluate_run_b_preemption_hypothesis(
        preemption_counts=[0.0, 1.0, 4.0],
        kv_cache_ratios=[0.95, 0.99, 0.99],
    )
    assert triggered["status"] == "PREEMPTION_VALIDATED"
    assert triggered["preemption_delta"] == pytest.approx(4.0)


def test_run_c_returns_insufficient_evidence_without_achieved_bw() -> None:
    mod = _load_capture_module()
    res = mod.evaluate_run_c_bandwidth_hypothesis(
        achieved_dram_bandwidth_gbps=[],
        nvml_mem_ctrl_util_pct=[90.0, 92.0],
        dcgm_dram_active_ratio=[0.85, 0.88],
        sm_util_pct=[40.0, 42.0],
    )
    assert res["status"] == "INSUFFICIENT_EVIDENCE"
    assert res["achieved_dram_bandwidth_available"] is False


def test_run_d_distinguishes_client_and_server_queueing() -> None:
    mod = _load_capture_module()
    client_only = mod.evaluate_run_d_queueing_hypothesis(
        target_arrival_rate_rps=50.0,
        actual_dispatch_rate_rps=20.0,
        completed_request_rate_rps=20.0,
        dropped_count=5,
        client_queue_delays_ms=[40.0],
        server_waiting_requests=[0.0],
    )
    assert client_only["status"] == "CLIENT_SIDE_OVERLOAD_OBSERVED"
    assert client_only["client_side_queueing"] is True
    assert client_only["server_side_queueing"] is False

    server_q = mod.evaluate_run_d_queueing_hypothesis(
        target_arrival_rate_rps=50.0,
        actual_dispatch_rate_rps=48.0,
        completed_request_rate_rps=30.0,
        dropped_count=0,
        client_queue_delays_ms=[0.2],
        server_waiting_requests=[0.0, 6.0],
    )
    assert server_q["status"] == "SERVER_QUEUEING_OBSERVED"
    assert server_q["server_side_queueing"] is True


def test_archive_validation_catches_duplicates_secrets_and_bad_provenance() -> None:
    mod = _load_capture_module()
    valid = _sample_archive_fixture()
    assert mod.validate_trace_archive(valid) == []

    bad = _sample_archive_fixture(launch_cmd="vllm serve m --api-key secretvalue123")
    bad["runs"].append(bad["runs"][0])  # duplicate benchmark ID & repetition index
    bad["runs"][0]["metric_samples"][0]["value"] = 0.0  # UNAVAILABLE with value
    errs = mod.validate_trace_archive(bad)
    assert any("secret_detected" in e for e in errs)
    assert any("duplicate_benchmark_id" in e for e in errs)
    assert any("duplicate_repetition_index" in e for e in errs)
    assert any("unavailable_has_value" in e for e in errs)


def test_archive_imports_and_reconstructs_in_sqlite(db_session: Session) -> None:
    mod = _load_capture_module()
    archive = _sample_archive_fixture(bench_id="import-roundtrip-001")
    imported = mod.import_trace_archive_to_sqlite(db_session, archive)
    assert imported == ["import-roundtrip-001"]

    row = db_session.get(BenchmarkRun, "import-roundtrip-001")
    assert row is not None
    assert row.vllm_version == "0.7.3"
    samples = db_session.query(MetricSample).filter_by(benchmark_id=row.id).all()
    assert len(samples) == 2
    by_name = {s.metric_name: s for s in samples}
    assert by_name["dram_bandwidth_achieved_gbps"].value is None
    assert by_name["dram_bandwidth_achieved_gbps"].provenance == "UNAVAILABLE"
    assert by_name["output_tokens_per_sec"].value == 100.0
