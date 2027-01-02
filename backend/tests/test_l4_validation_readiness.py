"""Deterministic CPU-only tests for Prompt 07.5 L4 validation readiness fixes.

Covers:
- Process-tree discovery & co-location child-PID resolution in scripts/capture_real_gpu.py
- Advisory listening-socket ownership check
- Strict Nsight Compute (ncu) CSV DRAM bandwidth parser (SI units, UNAVAILABLE fallback,
  rejection of NVML % and DCGM DRAM_ACTIVE)
- Run E negative-control evaluator
- L4 (SM 8.9) + vLLM 0.7.3 compatibility rules in capability_registry
- End-to-end parser -> SQLite -> Rule C evaluation (isolated test DB only)
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from sqlalchemy.orm import Session

from app.core.enums import ProvenanceTag
from app.data.models import BenchmarkRun, HardwareProfile, MetricSample, ModelSpec, Workload
from app.experimentation.capability_registry import (
    is_prefix_caching_default_on,
    validate_vllm_config,
)
from app.intelligence.rules import evaluate_rule_c_memory_bandwidth_decode

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "capture_real_gpu.py"


def _load_capture_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("capture_real_gpu_l4", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["capture_real_gpu_l4"] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeNoSuchProcess(Exception):
    pass


class _FakeAccessDenied(Exception):
    pass


class _FakeProcess:
    def __init__(
        self,
        pid: int,
        *,
        children: list[_FakeProcess] | None = None,
        ports: list[int] | None = None,
        deny_children: bool = False,
        deny_conns: bool = False,
    ) -> None:
        self.pid = pid
        self._children = children or []
        self._ports = ports or []
        self._deny_children = deny_children
        self._deny_conns = deny_conns

    def children(self, recursive: bool = True) -> list[_FakeProcess]:
        del recursive
        if self._deny_children:
            raise _FakeAccessDenied("denied")
        return list(self._children)

    def net_connections(self, kind: str = "tcp") -> list[SimpleNamespace]:
        del kind
        if self._deny_conns:
            raise _FakeAccessDenied("denied")
        return [
            SimpleNamespace(status="LISTEN", laddr=SimpleNamespace(port=p)) for p in self._ports
        ]


def _make_fake_psutil(proc_map: dict[int, _FakeProcess]) -> SimpleNamespace:
    def _get_proc(pid: int) -> _FakeProcess:
        if pid not in proc_map:
            raise _FakeNoSuchProcess(pid)
        return proc_map[pid]

    return SimpleNamespace(
        NoSuchProcess=_FakeNoSuchProcess,
        AccessDenied=_FakeAccessDenied,
        CONN_LISTEN="LISTEN",
        Process=_get_proc,
    )


def test_resolve_colocation_matches_managed_child_gpu_pid() -> None:
    mod = _load_capture_module()
    child = _FakeProcess(2002)
    root = _FakeProcess(1001, children=[child], ports=[8000])
    ps = _make_fake_psutil({1001: root, 2002: child})

    coloc, diag = mod.resolve_colocation_target_pid(
        vllm_pid=1001,
        gpu_process_pids=[2002, 9999],
        endpoint_url="http://127.0.0.1:8000",
        explicit_colocation_confirmed=True,
        gpu_uuid="GPU-L4-TEST-UUID",
        psutil_module=ps,
    )
    assert coloc.attach_gpu_telemetry is True
    assert coloc.association_status == "VERIFIED"
    assert coloc.target_pid == 2002
    assert coloc.is_localhost_url is True
    assert any("loopback" in w.lower() for w in coloc.warnings)
    assert diag["descendant_pids"] == [2002]
    assert diag["matched_gpu_pids"] == [2002]
    assert diag["port_owner_check"]["status"] == "MATCHED"
    assert diag["port_owner_check"]["owner_pids"] == [1001]


def test_resolve_colocation_rejects_unrelated_gpu_pid() -> None:
    mod = _load_capture_module()
    child = _FakeProcess(2002)
    root = _FakeProcess(1001, children=[child], ports=[8000])
    ps = _make_fake_psutil({1001: root, 2002: child})

    coloc, diag = mod.resolve_colocation_target_pid(
        vllm_pid=1001,
        gpu_process_pids=[9999],  # unrelated PID on GPU
        endpoint_url="http://127.0.0.1:8000",
        explicit_colocation_confirmed=True,
        gpu_uuid="GPU-L4-TEST-UUID",
        psutil_module=ps,
    )
    assert coloc.attach_gpu_telemetry is False
    assert coloc.association_status == "UNAVAILABLE"
    assert diag["matched_gpu_pids"] == []


def test_resolve_colocation_requires_explicit_confirmation_even_with_child_match() -> None:
    mod = _load_capture_module()
    child = _FakeProcess(2002)
    root = _FakeProcess(1001, children=[child], ports=[8000])
    ps = _make_fake_psutil({1001: root, 2002: child})

    coloc, _ = mod.resolve_colocation_target_pid(
        vllm_pid=1001,
        gpu_process_pids=[2002],
        endpoint_url="http://127.0.0.1:8000",
        explicit_colocation_confirmed=False,
        gpu_uuid="GPU-L4-TEST-UUID",
        psutil_module=ps,
    )
    assert coloc.attach_gpu_telemetry is False
    assert coloc.association_status == "UNAVAILABLE"


def test_process_tree_and_port_check_handle_access_denied_and_missing_pid() -> None:
    mod = _load_capture_module()
    root = _FakeProcess(1001, deny_children=True, deny_conns=True)
    ps = _make_fake_psutil({1001: root})

    tree = mod.discover_process_tree_pids(1001, psutil_module=ps)
    assert tree["managed_pids"] == [1001]
    assert any("AccessDenied" in w for w in tree["warnings"])

    port_chk = mod.check_listening_port_owner([1001], "http://127.0.0.1:8000", psutil_module=ps)
    assert port_chk["status"] == "UNAVAILABLE"

    missing_tree = mod.discover_process_tree_pids(4040, psutil_module=ps)
    assert missing_tree["managed_pids"] == [4040]
    assert any("not found" in w for w in missing_tree["warnings"])


def test_port_owner_check_reports_not_found_when_wrong_port() -> None:
    mod = _load_capture_module()
    root = _FakeProcess(1001, ports=[9001])
    ps = _make_fake_psutil({1001: root})

    port_chk = mod.check_listening_port_owner([1001], "http://127.0.0.1:8000", psutil_module=ps)
    assert port_chk["status"] == "NOT_FOUND"
    assert port_chk["owner_pids"] == []


def test_ncu_parser_computes_exact_si_dram_bandwidth() -> None:
    mod = _load_capture_module()
    # Read 150 Mbyte + Write 50 Mbyte = 200e6 bytes over 1 ms (1e-3 s) => 200.0 GB/s.
    csv_text = "\n".join(
        [
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
            '"0","gemv_decode","dram__bytes_read.sum","Mbyte","150.0"',
            '"0","gemv_decode","dram__bytes_write.sum","Mbyte","50.0"',
            '"0","gemv_decode","gpu__time_duration.sum","ms","1.0"',
            '"1","attn_decode","dram__bytes.sum.per_second","Gbyte/s","245.5"',
        ]
    )
    samples = mod.parse_ncu_dram_bandwidth_csv(
        csv_text,
        benchmark_id="bench-ncu-001",
        timestamp=datetime(2026, 12, 31, 0, 0, tzinfo=UTC),
    )
    assert len(samples) == 2
    assert samples[0]["metric_name"] == "dram_bandwidth_achieved_gbps"
    assert samples[0]["provenance"] == ProvenanceTag.MEASURED.value
    assert samples[0]["source"] == "nsight_compute"
    assert samples[0]["unit"] == "GB/s"
    assert samples[0]["value"] == pytest.approx(200.0)
    assert samples[1]["value"] == pytest.approx(245.5)
    assert samples[1]["raw_metric_name"] == "dram__bytes.sum.per_second"


def test_ncu_parser_returns_unavailable_on_missing_duration_or_forbidden_signals() -> None:
    mod = _load_capture_module()
    missing_dur = "\n".join(
        [
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
            '"0","gemv_decode","dram__bytes_read.sum","byte","1000"',
            '"0","gemv_decode","dram__bytes_write.sum","byte","500"',
        ]
    )
    res_missing = mod.parse_ncu_dram_bandwidth_csv(missing_dur, benchmark_id="b1")
    assert len(res_missing) == 1
    assert res_missing[0]["provenance"] == ProvenanceTag.UNAVAILABLE.value
    assert res_missing[0]["value"] is None
    assert "gpu__time_duration.sum" in res_missing[0]["labels_json"]["missing_counters"]

    zero_dur = "\n".join(
        [
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
            '"0","gemv_decode","dram__bytes_read.sum","byte","1000"',
            '"0","gemv_decode","dram__bytes_write.sum","byte","500"',
            '"0","gemv_decode","gpu__time_duration.sum","ns","0"',
        ]
    )
    res_zero = mod.parse_ncu_dram_bandwidth_csv(zero_dur, benchmark_id="b2")
    assert res_zero[0]["provenance"] == ProvenanceTag.UNAVAILABLE.value
    assert res_zero[0]["value"] is None

    forbidden_only = "\n".join(
        [
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
            '"0","gemv_decode","gpu_nvml_memory_controller_utilization_pct","%","95"',
            '"0","gemv_decode","dcgm_dram_active","ratio","0.91"',
        ]
    )
    res_forb = mod.parse_ncu_dram_bandwidth_csv(forbidden_only, benchmark_id="b3")
    assert res_forb[0]["provenance"] == ProvenanceTag.UNAVAILABLE.value
    assert res_forb[0]["value"] is None
    assert len(res_forb[0]["labels_json"]["ignored_forbidden_metrics"]) == 2


def test_ncu_parser_feeds_rule_c_in_isolated_sqlite(db_session: Session) -> None:
    mod = _load_capture_module()
    now = datetime(2026, 12, 31, 0, 0, tzinfo=UTC)
    hw = HardwareProfile(
        gpu_model="NVIDIA L4",
        compute_capability="8.9",
        memory_type="GDDR6",
        memory_capacity_gb=24.0,
        peak_memory_bandwidth_gbps=300.0,
        hardware_spec_provenance=ProvenanceTag.THEORETICAL.value,
    )
    ms = ModelSpec(model_name="Qwen/Qwen2.5-1.5B-Instruct", weight_dtype="bfloat16")
    wl = Workload(
        workload_name="run_c_ncu_test",
        workload_type="text_generation",
        prompt_length=128,
        output_length=64,
        concurrency=2,
        cache_control="unique_prefixes",
    )
    db_session.add_all([hw, ms, wl])
    db_session.flush()
    run = BenchmarkRun(
        id="ncu-rule-c-test",
        workload_id=wl.id,
        model_spec_id=ms.id,
        hardware_profile_id=hw.id,
        status="COMPLETED",
        vllm_version="0.7.3",
    )
    db_session.add(run)
    db_session.flush()

    csv_text = "\n".join(
        [
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
            '"0","gemv_decode","dram__bytes_read.sum","Mbyte","240.0"',
            '"0","gemv_decode","dram__bytes_write.sum","Mbyte","0.0"',
            '"0","gemv_decode","gpu__time_duration.sum","ms","1.0"',
        ]
    )
    parsed = mod.parse_ncu_dram_bandwidth_csv(csv_text, benchmark_id=run.id, timestamp=now)
    # Raw per-kernel NCU parser output (missing record_role='canonical_aggregate') MUST NOT
    # satisfy Rule C even if inserted via an alternate path.
    raw_fixture = MetricSample(
        benchmark_id=run.id,
        metric_name=parsed[0]["metric_name"],
        value=parsed[0]["value"],
        unit=parsed[0]["unit"],
        timestamp=now,
        source="unit_test_ncu_fixture",
        provenance=ProvenanceTag.SIMULATED.value,
        raw_metric_name=parsed[0]["raw_metric_name"],
        labels_json=parsed[0]["labels_json"],
    )
    db_session.add(raw_fixture)
    db_session.add(
        MetricSample(
            benchmark_id=run.id,
            metric_name="gpu_sm_utilization_pct",
            value=45.0,
            unit="%",
            timestamp=now,
            source="unit_test_fixture",
            provenance=ProvenanceTag.SIMULATED.value,
        )
    )
    db_session.commit()

    blocked = evaluate_rule_c_memory_bandwidth_decode(db_session, run.id)
    assert blocked.finding.status.value == "INSUFFICIENT_EVIDENCE"

    # Once explicitly marked as a validated canonical_aggregate, Rule C consumes it cleanly.
    raw_fixture.labels_json = {**parsed[0]["labels_json"], "record_role": "canonical_aggregate"}
    db_session.commit()

    assessment = evaluate_rule_c_memory_bandwidth_decode(db_session, run.id)
    assert assessment.finding.status.value == "DETECTED"
    assert assessment.observed_values["bandwidth_utilization_ratio"] == pytest.approx(0.8)


def test_run_e_negative_control_evaluator() -> None:
    mod = _load_capture_module()

    # All supported healthy statuses -> NEGATIVE_CONTROL_PASSED.
    passed = mod.evaluate_run_e_negative_control(
        {
            "RULE_A": "NO_SIGNIFICANT_BOTTLENECK_DETECTED",
            "RULE_B": "NO_SIGNIFICANT_BOTTLENECK_DETECTED",
        }
    )
    assert passed["status"] == "NEGATIVE_CONTROL_PASSED"
    assert passed["evaluable_count"] == 2
    assert passed["healthy_count"] == 2
    assert passed["insufficient_count"] == 0
    assert passed["invalid_count"] == 0

    # Mixed healthy + insufficient -> NEGATIVE_CONTROL_PARTIAL_EVIDENCE (not PASSED).
    partial = mod.evaluate_run_e_negative_control(
        {
            "RULE_A": "NO_SIGNIFICANT_BOTTLENECK_DETECTED",
            "RULE_B": "NO_SIGNIFICANT_BOTTLENECK_DETECTED",
            "RULE_C": "INSUFFICIENT_EVIDENCE",
        }
    )
    assert partial["status"] == "NEGATIVE_CONTROL_PARTIAL_EVIDENCE"
    assert partial["evaluable_count"] == 2
    assert partial["insufficient_count"] == 1
    assert partial["total_rules"] == 3

    # Empty diagnostic result -> INSUFFICIENT_EVIDENCE.
    empty = mod.evaluate_run_e_negative_control({})
    assert empty["status"] == "INSUFFICIENT_EVIDENCE"
    assert empty["total_rules"] == 0

    # All insufficient -> INSUFFICIENT_EVIDENCE.
    insuff = mod.evaluate_run_e_negative_control(
        {"RULE_A": "INSUFFICIENT_EVIDENCE", "RULE_C": "INSUFFICIENT_EVIDENCE"}
    )
    assert insuff["status"] == "INSUFFICIENT_EVIDENCE"
    assert insuff["evaluable_count"] == 0
    assert insuff["insufficient_count"] == 2

    # Unknown status alone -> INVALID_DIAGNOSTIC_RESULTS (never PASSED).
    unknown = mod.evaluate_run_e_negative_control({"RULE_A": "PASSED"})
    assert unknown["status"] == "INVALID_DIAGNOSTIC_RESULTS"
    assert unknown["invalid_rules"] == {"RULE_A": "PASSED"}
    assert unknown["invalid_count"] == 1

    # Missing / None / empty status -> INVALID_DIAGNOSTIC_RESULTS (never PASSED).
    missing = mod.evaluate_run_e_negative_control({"RULE_A": None, "RULE_B": ""})
    assert missing["status"] == "INVALID_DIAGNOSTIC_RESULTS"
    assert missing["invalid_count"] == 2

    # Mixed valid healthy + unknown -> INVALID_DIAGNOSTIC_RESULTS (never PASSED).
    mixed_invalid = mod.evaluate_run_e_negative_control(
        {
            "RULE_A": "NO_SIGNIFICANT_BOTTLENECK_DETECTED",
            "RULE_B": "UNRECOGNIZED",
        }
    )
    assert mixed_invalid["status"] == "INVALID_DIAGNOSTIC_RESULTS"
    assert mixed_invalid["healthy_count"] == 1
    assert mixed_invalid["invalid_count"] == 1

    # Detected bottleneck -> FALSE_POSITIVE_DETECTED.
    fp = mod.evaluate_run_e_negative_control(
        {
            "RULE_A": "DETECTED",
            "RULE_B": "NO_SIGNIFICANT_BOTTLENECK_DETECTED",
            "RULE_C": "BOGUS",
        }
    )
    assert fp["status"] == "FALSE_POSITIVE_DETECTED"
    assert fp["detected_rules"] == ["RULE_A"]
    assert fp["invalid_count"] == 1


def test_missing_psutil_with_gpu_child_process_remains_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_capture_module()
    monkeypatch.setattr(mod, "_try_import_psutil", lambda: None)

    coloc, diag = mod.resolve_colocation_target_pid(
        vllm_pid=1001,
        gpu_process_pids=[2002],  # child PID owns CUDA context
        endpoint_url="http://127.0.0.1:8000",
        explicit_colocation_confirmed=True,
        gpu_uuid="GPU-L4-TEST-UUID",
    )
    assert diag["psutil_available"] is False
    assert diag["matched_gpu_pids"] == []
    assert coloc.attach_gpu_telemetry is False
    assert coloc.association_status == "UNAVAILABLE"
    assert any("psutil" in w.lower() for w in diag["warnings"])


def test_ncu_parser_rejects_unsupported_direct_units_and_bad_csv_schema() -> None:
    mod = _load_capture_module()

    # Unsupported direct bandwidth unit must NOT silently fall through to missing counters.
    bad_unit = "\n".join(
        [
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
            '"0","gemv_decode","dram__bytes.sum.per_second","sectors/s","5000"',
        ]
    )
    res_unit = mod.parse_ncu_dram_bandwidth_csv(bad_unit, benchmark_id="b-unit")
    assert res_unit[0]["provenance"] == ProvenanceTag.UNAVAILABLE.value
    assert res_unit[0]["value"] is None
    assert res_unit[0]["labels_json"]["reason"] == "invalid_ncu_direct_bandwidth_unit_or_value"

    # Missing required CSV identity columns.
    missing_cols = "\n".join(
        [
            '"Metric Name","Metric Unit","Metric Value"',
            '"dram__bytes.sum.per_second","Gbyte/s","210.0"',
        ]
    )
    res_cols = mod.parse_ncu_dram_bandwidth_csv(missing_cols, benchmark_id="b-cols")
    assert res_cols[0]["provenance"] == ProvenanceTag.UNAVAILABLE.value
    assert res_cols[0]["labels_json"]["reason"] == "missing_required_ncu_csv_columns"
    assert set(res_cols[0]["labels_json"]["missing_columns"]) == {"ID", "Kernel Name"}

    # Blank Kernel Name on metric row -> malformed_ncu_identity_column.
    blank_id = "\n".join(
        [
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
            '"0","","dram__bytes.sum.per_second","Gbyte/s","210.0"',
        ]
    )
    res_blank = mod.parse_ncu_dram_bandwidth_csv(blank_id, benchmark_id="b-blank")
    assert res_blank[0]["provenance"] == ProvenanceTag.UNAVAILABLE.value
    assert res_blank[0]["labels_json"]["reason"] == "malformed_ncu_identity_column"

    # Invalid/non-finite/negative duration & bandwidth values, plus duplicate row ambiguity.
    bad_vals = "\n".join(
        [
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
            '"0","neg_direct","dram__bytes.sum.per_second","Gbyte/s","-12.0"',
            '"1","neg_dur","dram__bytes_read.sum","byte","1000"',
            '"1","neg_dur","dram__bytes_write.sum","byte","500"',
            '"1","neg_dur","gpu__time_duration.sum","ms","-1.0"',
            '"2","nan_val","dram__bytes.sum.per_second","Gbyte/s","NaN"',
            '"3","overflow","dram__bytes_read.sum","Tbyte","1e308"',
            '"3","overflow","dram__bytes_write.sum","byte","0"',
            '"3","overflow","gpu__time_duration.sum","ns","1"',
            '"4","dup_row","dram__bytes.sum.per_second","Gbyte/s","200.0"',
            '"4","dup_row","dram__bytes.sum.per_second","Gbyte/s","220.0"',
        ]
    )
    res_bad = mod.parse_ncu_dram_bandwidth_csv(bad_vals, benchmark_id="b-bad")
    by_kernel = {s["labels_json"]["kernel_name"]: s for s in res_bad}
    assert by_kernel["neg_direct"]["value"] is None
    assert by_kernel["neg_direct"]["provenance"] == ProvenanceTag.UNAVAILABLE.value
    assert by_kernel["neg_dur"]["value"] is None
    assert by_kernel["nan_val"]["labels_json"]["reason"] == "invalid_ncu_metric_value"
    assert by_kernel["overflow"]["labels_json"]["reason"] == "non_finite_ncu_bandwidth"
    assert by_kernel["dup_row"]["labels_json"]["reason"] == "duplicate_ncu_metric_row"


def test_capture_refuses_reachable_endpoint_when_colocation_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_capture_module()

    class _FakeAdapter:
        def __init__(self, base_url: str) -> None:
            self.base_url = base_url

        def readiness_check(self) -> bool:
            return True

        def fetch_version(self) -> SimpleNamespace:
            return SimpleNamespace(version="0.7.3")

        def close(self) -> None:
            return None

    class _FakeHWCollector:
        def discover(self, **_: object) -> SimpleNamespace:
            return SimpleNamespace(
                profile=SimpleNamespace(gpu_uuid="GPU-L4-TEST-UUID"),
                gpu_process_pids=[9999],  # unrelated PID on GPU
            )

    runner_called = {"flag": False}

    class _TrapRunner:
        def __init__(self, *args: object, **kwargs: object) -> None:
            runner_called["flag"] = True

    monkeypatch.setattr(mod, "VLLMAdapter", _FakeAdapter)
    monkeypatch.setattr(mod, "HardwareDiscoveryCollector", _FakeHWCollector)
    monkeypatch.setattr(mod, "BenchmarkRunner", _TrapRunner)
    monkeypatch.setattr(mod, "_try_import_psutil", lambda: None)

    args = SimpleNamespace(
        scenario="run_e_negative_control",
        base_url="http://127.0.0.1:8000",
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        launch_command="vllm serve Qwen/Qwen2.5-1.5B-Instruct",
        vllm_pid=1001,
        confirm_colocation=True,
        allow_cpu_smoke=False,
        theoretical_hw_json=None,
        hw_spec_source="",
        model_config_json=None,
        tokenizer_config_json=None,
    )
    with pytest.raises(RuntimeError, match="GPU co-location could not be verified"):
        mod._capture_live_scenario(args)
    assert runner_called["flag"] is False


def test_l4_vllm_073_capability_registry_rules() -> None:
    assert is_prefix_caching_default_on("0.7.3") is False
    assert is_prefix_caching_default_on("0.8.0") is True

    hw_l4 = HardwareProfile(gpu_model="NVIDIA L4", compute_capability="8.9")
    res = validate_vllm_config(
        {"dtype": "bfloat16", "enable-prefix-caching": True, "max-num-seqs": 64},
        hardware=hw_l4,
        vllm_version="0.7.3",
    )
    assert res.compatibility_status == "COMPATIBLE"
    assert res.blocking_reasons == []


def test_run_e_archive_evaluation_integration(db_session: Session) -> None:
    mod = _load_capture_module()
    assert len(mod.EXPECTED_DIAGNOSTIC_RULE_IDS) == 9

    def _make_archive(
        bench_id: str,
        *,
        ttft_ms: float = 630.0,
        tpot_ms: float = 10.0,
    ) -> dict:
        ts = "2026-12-31T00:00:00+00:00"
        return {
            "schema_version": "1.0.0",
            "captured_at": ts,
            "scenario": "run_e_negative_control",
            "runs": [
                {
                    "scenario": "run_e_negative_control",
                    "benchmark_run": {
                        "id": bench_id,
                        "status": "COMPLETED",
                        "vllm_version": "0.7.3",
                        "concurrency": 2,
                        "max_in_flight_requests": 2,
                        "overload_policy": "BLOCK",
                        "warmup_request_count": 3,
                        "measured_request_count": 20,
                    },
                    "model_spec": {"model_name": "Qwen/Qwen2.5-1.5B-Instruct"},
                    "hardware_profile": {
                        "gpu_model": "NVIDIA L4",
                        "compute_capability": "8.9",
                        "hardware_spec_provenance": "THEORETICAL",
                    },
                    "workload": {
                        "workload_name": "run_e_control",
                        "workload_type": "text_generation",
                        "prompt_length": 128,
                        "output_length": 64,
                        "concurrency": 2,
                        "cache_control": "unique_prefixes",
                    },
                    "metric_samples": [
                        {
                            "benchmark_id": bench_id,
                            "metric_name": "ttft_ms.mean",
                            "value": ttft_ms,
                            "unit": "ms",
                            "timestamp": ts,
                            "source": "benchmark_runner",
                            "provenance": "SIMULATED",
                        },
                        {
                            "benchmark_id": bench_id,
                            "metric_name": "tpot_ms.mean",
                            "value": tpot_ms,
                            "unit": "ms",
                            "timestamp": ts,
                            "source": "benchmark_runner",
                            "provenance": "SIMULATED",
                        },
                        {
                            "benchmark_id": bench_id,
                            "metric_name": "e2e_latency_ms.mean",
                            "value": 950.0,
                            "unit": "ms",
                            "timestamp": ts,
                            "source": "benchmark_runner",
                            "provenance": "SIMULATED",
                        },
                        {
                            "benchmark_id": bench_id,
                            "metric_name": "gpu_vram_used_bytes",
                            "value": 6_000_000_000.0,
                            "unit": "bytes",
                            "timestamp": ts,
                            "source": "nvml",
                            "provenance": "SIMULATED",
                        },
                        {
                            "benchmark_id": bench_id,
                            "metric_name": "gpu_sm_utilization_pct",
                            "value": 35.0,
                            "unit": "%",
                            "timestamp": ts,
                            "source": "nvml",
                            "provenance": "SIMULATED",
                        },
                        {
                            "benchmark_id": bench_id,
                            "metric_name": "gpu_power_watts",
                            "value": 45.0,
                            "unit": "W",
                            "timestamp": ts,
                            "source": "nvml",
                            "provenance": "SIMULATED",
                        },
                        {
                            "benchmark_id": bench_id,
                            "metric_name": "vllm_kv_cache_usage_ratio",
                            "value": 0.12,
                            "unit": "ratio",
                            "timestamp": ts,
                            "source": "vllm_metrics",
                            "provenance": "SIMULATED",
                        },
                        {
                            "benchmark_id": bench_id,
                            "metric_name": "vllm_preemptions_total",
                            "value": 0.0,
                            "unit": "count",
                            "timestamp": ts,
                            "source": "vllm_metrics",
                            "provenance": "SIMULATED",
                        },
                        {
                            "benchmark_id": bench_id,
                            "metric_name": "vllm_requests_running",
                            "value": 2.0,
                            "unit": "requests",
                            "timestamp": ts,
                            "source": "vllm_metrics",
                            "provenance": "SIMULATED",
                        },
                        {
                            "benchmark_id": bench_id,
                            "metric_name": "vllm_requests_waiting",
                            "value": 0.0,
                            "unit": "requests",
                            "timestamp": ts,
                            "source": "vllm_metrics",
                            "provenance": "SIMULATED",
                        },
                    ],
                }
            ],
        }

    # 1a. Balanced phase timings -> all 9 rules run; missing NCU/CPU -> PARTIAL (not PASSED).
    real_res = mod.run_run_e_archive_evaluation(db_session, _make_archive("run-e-real-suite"))
    assert len(real_res["runs"][0]["diagnostic_statuses"]) == 9
    assert set(real_res["runs"][0]["diagnostic_statuses"].keys()) == set(
        mod.EXPECTED_DIAGNOSTIC_RULE_IDS
    )
    assert real_res["overall_status"] == "NEGATIVE_CONTROL_PARTIAL_EVIDENCE"
    assert real_res["runs"][0]["evaluation"]["status"] == "NEGATIVE_CONTROL_PARTIAL_EVIDENCE"
    assert (
        real_res["runs"][0]["diagnostic_statuses"]["RULE_DECODE_VS_PREFILL"]
        == "NO_SIGNIFICANT_BOTTLENECK_DETECTED"
    )

    # 1b. Decode-dominated real BenchmarkRunner metrics characterize phase without DETECTED.
    dec_res = mod.run_run_e_archive_evaluation(
        db_session, _make_archive("run-e-real-decode", ttft_ms=38.0, tpot_ms=14.5)
    )
    assert dec_res["overall_status"] == "NEGATIVE_CONTROL_PARTIAL_EVIDENCE"
    assert (
        dec_res["runs"][0]["diagnostic_statuses"]["RULE_DECODE_VS_PREFILL"]
        == "NO_SIGNIFICANT_BOTTLENECK_DETECTED"
    )
    assert (
        dec_res["runs"][0]["diagnostic_statuses"]["RULE_GPU_COMPUTE_SATURATION"]
        == "INSUFFICIENT_EVIDENCE"
    )

    def _stub_report(status_map: dict[str, str]) -> SimpleNamespace:
        assessments = [
            SimpleNamespace(
                rule_id=rid,
                finding=SimpleNamespace(status=SimpleNamespace(value=val)),
            )
            for rid, val in status_map.items()
        ]
        return SimpleNamespace(
            overall_provenance=ProvenanceTag.SIMULATED,
            assessments=assessments,
        )

    # 2. All 9 rules healthy -> NEGATIVE_CONTROL_PASSED.
    all_healthy = dict.fromkeys(
        mod.EXPECTED_DIAGNOSTIC_RULE_IDS, "NO_SIGNIFICANT_BOTTLENECK_DETECTED"
    )
    res_pass = mod.run_run_e_archive_evaluation(
        db_session,
        _make_archive("run-e-pass"),
        diagnostic_runner=lambda _s, _b: _stub_report(all_healthy),
    )
    assert res_pass["overall_status"] == "NEGATIVE_CONTROL_PASSED"

    # 3. One detected rule -> FALSE_POSITIVE_DETECTED.
    one_det = dict(all_healthy)
    one_det["RULE_A_KV_CACHE_PRESSURE_AND_PREEMPTION"] = "DETECTED"
    res_det = mod.run_run_e_archive_evaluation(
        db_session,
        _make_archive("run-e-det"),
        diagnostic_runner=lambda _s, _b: _stub_report(one_det),
    )
    assert res_det["overall_status"] == "FALSE_POSITIVE_DETECTED"

    # 4. Missing expected rule -> INVALID_DIAGNOSTIC_RESULTS (never passes).
    missing_one = dict(all_healthy)
    del missing_one["RULE_CPU_HOST_BOTTLENECK"]
    res_miss = mod.run_run_e_archive_evaluation(
        db_session,
        _make_archive("run-e-miss"),
        diagnostic_runner=lambda _s, _b: _stub_report(missing_one),
    )
    assert res_miss["overall_status"] == "INVALID_DIAGNOSTIC_RESULTS"
    assert res_miss["runs"][0]["evaluation"]["missing_rules"] == ["RULE_CPU_HOST_BOTTLENECK"]

    # 5. Unknown status -> INVALID_DIAGNOSTIC_RESULTS (never passes).
    bad_status = dict(all_healthy)
    bad_status["RULE_CPU_HOST_BOTTLENECK"] = "MAYBE_OK"
    res_bad = mod.run_run_e_archive_evaluation(
        db_session,
        _make_archive("run-e-bad"),
        diagnostic_runner=lambda _s, _b: _stub_report(bad_status),
    )
    assert res_bad["overall_status"] == "INVALID_DIAGNOSTIC_RESULTS"

    # 6. CLI eval-run-e refuses default database and equivalent SQLite URL representations.
    from app.core.config import DEFAULT_DATABASE_URL, DEFAULT_SQLITE_DB_PATH

    abs_str = DEFAULT_SQLITE_DB_PATH.as_posix()
    backslash_str = str(DEFAULT_SQLITE_DB_PATH)
    parent_dot_str = str(DEFAULT_SQLITE_DB_PATH.parent / "." / DEFAULT_SQLITE_DB_PATH.name)
    dotdot_str = str(DEFAULT_SQLITE_DB_PATH.parent / ".." / "backend" / DEFAULT_SQLITE_DB_PATH.name)
    bypass_urls = [
        DEFAULT_DATABASE_URL,
        f"sqlite:///{backslash_str}",
        f"sqlite:///{abs_str.lower()}",
        f"sqlite:///{parent_dot_str}",
        f"sqlite:///{dotdot_str}",
        f"sqlite:///file:{abs_str}?mode=rw",
        f"sqlite:///{abs_str}?cache=shared",
        f"sqlite:///{abs_str}#frag",
        "sqlite:///ai_perf_intel.db",
        "sqlite:///./ai_perf_intel.db",
        f"sqlite+pysqlite:///{abs_str}",
        f"sqlite+pysqlite:////{abs_str.lstrip('/')}",
        f"sqlite+pysqlite:///{backslash_str}",
        f"sqlite+pysqlite:///{abs_str.lower()}",
        f"sqlite+pysqlite:///{dotdot_str}",
        f"sqlite+pysqlite:///file:{abs_str}?mode=rw&uri=true",
        f"sqlite+pysqlite:///file:///{abs_str}?cache=shared&uri=true",
        f"sqlite+pysqlite:///file:{abs_str.replace('_', '%5F')}?uri=true",
        f"sqlite+pysqlite:///{abs_str}?cache=shared#section",
        "sqlite+pysqlite:///ai_perf_intel.db",
        "sqlite+pysqlite:///backend/ai_perf_intel.db",
    ]
    for bad_url in bypass_urls:
        assert mod._is_default_database_url(bad_url) is True, f"Failed to block: {bad_url}"
        with pytest.raises(ValueError, match="default database"):
            mod.main(["eval-run-e", str(SCRIPT_PATH), "--database-url", bad_url])

    assert mod._is_default_database_url("sqlite:///:memory:") is False
    assert mod._is_default_database_url("sqlite+pysqlite:///:memory:") is False
    assert mod._is_default_database_url("sqlite:///file::memory:?cache=shared&uri=true") is False
    assert mod._is_default_database_url("sqlite:////tmp/aipi_l4_fresh_eval.db") is False
    assert mod._is_default_database_url("sqlite+pysqlite:////tmp/aipi_l4_fresh_eval.db") is False
    assert mod._is_default_database_url("postgresql://user:pass@localhost/other_db") is False
