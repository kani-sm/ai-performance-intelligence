"""Mocked CPU-only tests for Prompt 05.2 sequential real-GPU experiment execution.

Covers every required lifecycle, failure, ordering, config-mismatch, redaction, and
concurrent-regression scenario without requiring a physical GPU or live vLLM server.
"""

from __future__ import annotations

import importlib.util
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import ALEMBIC_DIR, ALEMBIC_INI_PATH
from app.core.enums import (
    BenchmarkStatus,
    OptimizationDecision,
    OptimizationExperimentStatus,
    ProvenanceTag,
)
from app.data.models import (
    BenchmarkRun,
    MetricSample,
    OptimizationExperiment,
    OptimizationOutcome,
    QualityEvaluation,
)
from app.data.schemas import HardwareProfileCreate, MetricSampleCreate
from app.measurement.contracts import HardwareDiscoveryResult, ServerVersionInfo

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_real_gpu_optimization_experiment.py"

BASE_CMD = "vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype float16 --max-num-seqs 128"
CAND_CMD = "vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype float16 --max-num-seqs 64"


def _load_mod():
    spec = importlib.util.spec_from_file_location("run_real_gpu_opt_seq", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_real_gpu_opt_seq"] = module
    spec.loader.exec_module(module)
    return module


def _migrate_tmp_db(tmp_path: Path, name: str = "seq.db") -> str:
    db_file = tmp_path / name
    db_url = f"sqlite:///{db_file.as_posix()}"
    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("script_location", str(ALEMBIC_DIR))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")
    return db_url


def _perfect_outputs() -> dict[str, str]:
    return {
        "qa_01": "HTTPS",
        "qa_02": "[[1,0],[0,1]]",
        "qa_03": "404",
        "em_01": "102",
        "em_02": "rosnet",
        "em_03": "32",
        "json_01": '{"service": "vllm", "port": 8000}',
        "json_02": '{"status": "ok", "retries": 3}',
        "json_03": '{"enabled": true, "items": ["a", "b"]}',
        "cls_01": "POSITIVE",
        "cls_02": "NEGATIVE",
        "cls_03": "NEUTRAL",
        "fact_01": "Si",
        "fact_02": "watt",
        "fact_03": "NVIDIA",
    }


class _FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def monotonic(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += dt


class _FakePopen:
    def __init__(
        self,
        pid: int = 4242,
        *,
        exit_during_start: int | None = None,
        refuse_terminate: bool = False,
        refuse_kill: bool = False,
    ) -> None:
        self.pid = pid
        self._exit_during_start = exit_during_start
        self._refuse_terminate = refuse_terminate
        self._refuse_kill = refuse_kill
        self._returncode: int | None = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        if self._exit_during_start is not None:
            self._returncode = self._exit_during_start
        return self._returncode

    def terminate(self) -> None:
        self.terminated = True
        if not self._refuse_terminate:
            self._returncode = -15

    def kill(self) -> None:
        self.killed = True
        if not self._refuse_kill:
            self._returncode = -9


class _FakeCollector:
    def __init__(self, *, gpu_pids: list[int] | None = None) -> None:
        self.gpu_pids = [1001, 1002] if gpu_pids is None else gpu_pids

    def discover(self, *, attach_gpu_telemetry: bool = True) -> HardwareDiscoveryResult:
        now = datetime.now(UTC)
        return HardwareDiscoveryResult(
            profile=HardwareProfileCreate(
                gpu_model="Tesla T4",
                gpu_uuid="GPU-MOCK-UUID-1234",
                compute_capability="7.5",
                memory_capacity_gb=16.0,
                hardware_spec_provenance=ProvenanceTag.THEORETICAL,
            ),
            collector_host_id="mock-host:abc",
            gpu_available=True,
            nvml_available=True,
            gpu_process_pids=list(self.gpu_pids),
            samples=[
                MetricSampleCreate(
                    benchmark_id="env",
                    metric_name="gpu_temperature_c",
                    value=62.0,
                    unit="C",
                    timestamp=now,
                    source="mock_nvml",
                    provenance=ProvenanceTag.SIMULATED,
                ),
                MetricSampleCreate(
                    benchmark_id="env",
                    metric_name="gpu_power_watts",
                    value=55.0,
                    unit="W",
                    timestamp=now,
                    source="mock_nvml",
                    provenance=ProvenanceTag.SIMULATED,
                ),
            ],
        )


class _FakeAdapter:
    def __init__(self, _url: str) -> None:
        self.closed = False

    def fetch_version(self) -> ServerVersionInfo:
        return ServerVersionInfo(version="0.34.0", provenance=ProvenanceTag.SIMULATED)

    def close(self) -> None:
        self.closed = True


class _FakeProc:
    def __init__(
        self,
        role: str,
        command: str,
        pid: int,
        tracker: dict[str, Any],
        *,
        fail_start: bool = False,
        fail_stop: bool = False,
    ) -> None:
        self.role = role
        self.command = command
        self.pid = pid
        self._tracker = tracker
        self._fail_start = fail_start
        self._fail_stop = fail_stop
        self.alive = False

    def start_and_wait_healthy(self) -> dict[str, Any]:
        if self._fail_start:
            raise self._tracker["error_cls"](f"startup failed for {self.role}")
        assert self._tracker["active"] == 0, "Two servers must NEVER run simultaneously!"
        self.alive = True
        self._tracker["active"] += 1
        self._tracker["max_active"] = max(self._tracker["max_active"], self._tracker["active"])
        self._tracker["events"].append(("start", self.role, self.pid))
        return {"role": self.role, "pid": self.pid, "status": "HEALTHY"}

    def stop(self) -> dict[str, Any]:
        if self.alive:
            self._tracker["events"].append(("stop", self.role, self.pid))
            if self._fail_stop:
                return {
                    "role": self.role,
                    "pid": self.pid,
                    "status": "SHUTDOWN_FAILED",
                    "shutdown_verified": False,
                }
            self.alive = False
            self._tracker["active"] -= 1
            return {
                "role": self.role,
                "pid": self.pid,
                "status": "STOPPED",
                "shutdown_verified": True,
            }
        return {"role": self.role, "pid": self.pid, "status": "NOT_STARTED"}


class _FakeRunner:
    def __init__(
        self,
        session: Session,
        *,
        tps: float,
        fail_on_run_id_contains: str | None = None,
        fail_on_repetition_index: int | None = None,
    ) -> None:
        self._session = session
        self._tps = tps
        self._fail_match = fail_on_run_id_contains
        self._fail_repetition_index = fail_on_repetition_index

    def run(self, cfg: Any, *, benchmark_id: str) -> Any:
        if self._fail_match and self._fail_match in benchmark_id:
            raise RuntimeError("simulated benchmark failure")
        if (
            self._fail_repetition_index is not None
            and cfg.repetition_index == self._fail_repetition_index
        ):
            raise RuntimeError("simulated benchmark failure")

        now = datetime.now(UTC)
        row = BenchmarkRun(
            id=benchmark_id,
            workload_id=cfg.workload_id,
            model_spec_id=cfg.model_spec_id,
            hardware_profile_id=cfg.hardware_profile_id,
            status=BenchmarkStatus.COMPLETED.value,
            full_vllm_launch_command=cfg.full_vllm_launch_command,
            vllm_version=cfg.vllm_version,
            model_revision=cfg.model_revision,
            tokenizer_revision=cfg.tokenizer_revision,
            repetition_group_id=cfg.repetition_group_id,
            repetition_index=cfg.repetition_index,
            collector_host_id=cfg.collector_host_id,
            gpu_uuid=cfg.gpu_uuid,
            environment_snapshot_json=cfg.environment_snapshot_json,
            started_at=now,
            completed_at=now,
        )
        self._session.add(row)
        self._session.flush()
        self._session.add_all(
            [
                MetricSample(
                    benchmark_id=benchmark_id,
                    metric_name="output_tokens_per_sec",
                    value=self._tps,
                    unit="tokens/s",
                    timestamp=now,
                    source="mock_runner",
                    provenance=ProvenanceTag.SIMULATED.value,
                ),
                MetricSample(
                    benchmark_id=benchmark_id,
                    metric_name="client_ttft_mean_ms",
                    value=45.0,
                    unit="ms",
                    timestamp=now,
                    source="mock_runner",
                    provenance=ProvenanceTag.SIMULATED.value,
                ),
            ]
        )
        self._session.commit()

        class _Res:
            status = BenchmarkStatus.COMPLETED

            def model_dump(self, mode: str = "json") -> dict[str, Any]:
                return {"benchmark_id": benchmark_id, "output_tokens_per_sec": self._tps_val}

        res = _Res()
        res._tps_val = self._tps
        return res


def test_successful_sequential_lifecycle_never_runs_both_servers(tmp_path: Path) -> None:
    mod = _load_mod()
    db_url = _migrate_tmp_db(tmp_path)
    tracker: dict[str, Any] = {
        "active": 0,
        "max_active": 0,
        "events": [],
        "error_cls": mod.ServerLifecycleError,
    }
    pid_seq = iter([1001, 1002, 1001, 1002, 1001, 1002])

    summary = mod.execute_sequential_experiment(
        baseline_launch_command=BASE_CMD,
        candidate_launch_command=CAND_CMD,
        baseline_url="http://127.0.0.1:8000",
        candidate_url="http://127.0.0.1:8001",
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        model_revision="rev-base",
        tokenizer_revision="tok-base",
        repetitions=3,
        seed=42,
        output_dir=tmp_path / "out",
        database_url=db_url,
        process_factory=lambda role, cmd: _FakeProc(role, cmd, next(pid_seq), tracker),
        collector_factory=lambda: _FakeCollector(gpu_pids=[1001, 1002]),
        adapter_factory=lambda url: _FakeAdapter(url),
        runner_factory=lambda _a, sess, _s, rid: _FakeRunner(
            sess, tps=100.0 if "BASELINE" in rid else 115.0
        ),
        quality_probe_fn=lambda **_kw: (_perfect_outputs(), {}),
    )
    assert summary["status"] == "COMPLETED"
    assert summary["execution_mode"] == "sequential"
    assert summary["simultaneous_paired_trials"] is False
    assert summary["max_simultaneous_servers"] == 1
    assert tracker["max_active"] == 1
    assert tracker["active"] == 0
    assert len(summary["trials"]) == 6
    assert summary["diff_and_hashes"]["single_dimension_change"] is True
    assert summary["diff_and_hashes"]["changed_keys"] == ["max-num-seqs"]
    assert summary["quality_status"] == "VERIFIED"

    engine = create_engine(db_url)
    try:
        with Session(engine) as sess:
            assert sess.query(OptimizationExperiment).count() == 1
            assert sess.query(OptimizationOutcome).count() == 1
            assert sess.query(QualityEvaluation).count() == 2
            exp = sess.query(OptimizationExperiment).one()
            assert exp.status == OptimizationExperimentStatus.COMPLETED.value
    finally:
        engine.dispose()


def test_managed_process_startup_exit_health_timeout_port_reuse_and_termination_failure() -> None:
    mod = _load_mod()
    clock = _FakeClock()

    # Refuses to silently reuse an already-running server.
    p_reuse = mod.ManagedVLLMProcess(
        role="baseline",
        command=BASE_CMD,
        endpoint_url="http://127.0.0.1:8000",
        health_check_fn=lambda _u: True,
        popen_fn=lambda *a, **kw: _FakePopen(999),
    )
    with pytest.raises(mod.ServerLifecycleError, match="already responding"):
        p_reuse.start_and_wait_healthy()

    # Unexpected exit during startup.
    p_exit = mod.ManagedVLLMProcess(
        role="baseline",
        command=BASE_CMD,
        endpoint_url="http://127.0.0.1:8000",
        health_check_fn=lambda _u: False,
        popen_fn=lambda *a, **kw: _FakePopen(111, exit_during_start=1),
        monotonic_fn=clock.monotonic,
        sleep_fn=clock.sleep,
    )
    with pytest.raises(mod.ServerLifecycleError, match="exited unexpectedly"):
        p_exit.start_and_wait_healthy()

    # Health-check timeout.
    clock2 = _FakeClock()
    fake_timeout_proc = _FakePopen(222)
    p_timeout = mod.ManagedVLLMProcess(
        role="candidate",
        command=CAND_CMD,
        endpoint_url="http://127.0.0.1:8000",
        startup_timeout_s=4.0,
        poll_interval_s=2.0,
        health_check_fn=lambda _u: False,
        popen_fn=lambda *a, **kw: fake_timeout_proc,
        monotonic_fn=clock2.monotonic,
        sleep_fn=clock2.sleep,
    )
    with pytest.raises(mod.ServerLifecycleError, match="did not become healthy"):
        p_timeout.start_and_wait_healthy()
    stop_rec = p_timeout.stop()
    assert stop_rec["shutdown_verified"] is True
    assert fake_timeout_proc.terminated is True

    # Termination failure (refuses both SIGTERM and SIGKILL).
    clock3 = _FakeClock()
    stubborn = _FakePopen(333, refuse_terminate=True, refuse_kill=True)
    p_stubborn = mod.ManagedVLLMProcess(
        role="baseline",
        command=BASE_CMD,
        endpoint_url="http://127.0.0.1:8000",
        shutdown_timeout_s=2.0,
        health_check_fn=lambda _u: False,
        popen_fn=lambda *a, **kw: stubborn,
        monotonic_fn=clock3.monotonic,
        sleep_fn=clock3.sleep,
    )
    p_stubborn._proc = stubborn
    with pytest.raises(
        mod.ServerLifecycleError, match="Failed to confirm full process-tree termination"
    ):
        p_stubborn.stop()
    assert stubborn.terminated is True
    assert stubborn.killed is True


def test_sequential_colocation_failure_persists_failed_outcome(tmp_path: Path) -> None:
    mod = _load_mod()
    db_url = _migrate_tmp_db(tmp_path, "coloc_fail.db")
    tracker: dict[str, Any] = {
        "active": 0,
        "max_active": 0,
        "events": [],
        "error_cls": mod.ServerLifecycleError,
    }
    summary = mod.execute_sequential_experiment(
        baseline_launch_command=BASE_CMD,
        candidate_launch_command=CAND_CMD,
        baseline_url="http://127.0.0.1:8000",
        candidate_url="http://127.0.0.1:8001",
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        repetitions=3,
        seed=42,
        output_dir=tmp_path / "out",
        database_url=db_url,
        process_factory=lambda role, cmd: _FakeProc(role, cmd, 9999, tracker),
        collector_factory=lambda: _FakeCollector(gpu_pids=[1001]),  # PID 9999 missing!
        adapter_factory=lambda url: _FakeAdapter(url),
    )
    assert summary["status"] == "FAILED"
    assert summary["final_decision"] == OptimizationDecision.EXPERIMENT_FAILED.value
    assert tracker["active"] == 0  # Process cleaned up!
    assert "co-location" in (summary["failure_reason"] or "")


def test_sequential_benchmark_and_quality_failure_and_partial_persistence(tmp_path: Path) -> None:
    mod = _load_mod()

    # 1. Benchmark failure mid-run persists partial trials and shuts down active server.
    db_url = _migrate_tmp_db(tmp_path, "bench_fail.db")
    tracker: dict[str, Any] = {
        "active": 0,
        "max_active": 0,
        "events": [],
        "error_cls": mod.ServerLifecycleError,
    }
    summary = mod.execute_sequential_experiment(
        baseline_launch_command=BASE_CMD,
        candidate_launch_command=CAND_CMD,
        baseline_url="http://127.0.0.1:8000",
        candidate_url="http://127.0.0.1:8001",
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        repetitions=3,
        seed=42,
        output_dir=tmp_path / "out_b",
        database_url=db_url,
        process_factory=lambda role, cmd: _FakeProc(role, cmd, 1001, tracker),
        collector_factory=lambda: _FakeCollector(gpu_pids=[1001]),
        adapter_factory=lambda url: _FakeAdapter(url),
        runner_factory=lambda _a, sess, _s, rid: _FakeRunner(
            sess, tps=100.0, fail_on_repetition_index=2
        ),
        quality_probe_fn=lambda **_kw: (_perfect_outputs(), {}),
    )
    assert summary["status"] == "FAILED"
    assert summary["final_decision"] == OptimizationDecision.EXPERIMENT_FAILED.value
    assert tracker["active"] == 0
    assert len(summary["trials"]) >= 1

    # 2. Quality evaluation failure never accepts the optimization.
    db_url2 = _migrate_tmp_db(tmp_path, "qual_fail.db")
    tracker2: dict[str, Any] = {
        "active": 0,
        "max_active": 0,
        "events": [],
        "error_cls": mod.ServerLifecycleError,
    }

    def _boom_quality(**_kw: Any) -> tuple[dict[str, str | None], dict[str, str]]:
        raise RuntimeError("quality endpoint crashed")

    summary2 = mod.execute_sequential_experiment(
        baseline_launch_command=BASE_CMD,
        candidate_launch_command=CAND_CMD,
        baseline_url="http://127.0.0.1:8000",
        candidate_url="http://127.0.0.1:8001",
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        repetitions=3,
        seed=42,
        output_dir=tmp_path / "out_q",
        database_url=db_url2,
        process_factory=lambda role, cmd: _FakeProc(role, cmd, 1001, tracker2),
        collector_factory=lambda: _FakeCollector(gpu_pids=[1001]),
        adapter_factory=lambda url: _FakeAdapter(url),
        runner_factory=lambda _a, sess, _s, rid: _FakeRunner(sess, tps=120.0),
        quality_probe_fn=_boom_quality,
    )
    assert summary2["status"] == "FAILED"
    assert summary2["final_decision"] == OptimizationDecision.EXPERIMENT_FAILED.value
    assert summary2["quality_failed"]


def test_sequential_counterbalanced_ordering_config_mismatch_and_secret_redaction() -> None:
    mod = _load_mod()
    blocks = mod.build_sequential_block_schedule(3, seed=42, strategy="counterbalanced")
    assert len(blocks) == 4
    assert blocks[0]["role"] == blocks[3]["role"]
    assert blocks[1]["role"] == blocks[2]["role"]
    assert blocks[0]["role"] != blocks[1]["role"]

    # Rejects config mismatch (multi-dim or wrong flag).
    with pytest.raises(ValueError, match="exactly one changed dimension"):
        mod.execute_sequential_experiment(
            baseline_launch_command=BASE_CMD,
            candidate_launch_command=(
                "vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype float16 --max-model-len 2048"
            ),
            baseline_url="http://127.0.0.1:8000",
            candidate_url="http://127.0.0.1:8001",
            model_name="Qwen/Qwen2.5-1.5B-Instruct",
            expected_diff_flag="max-num-seqs",
        )

    # Secret redaction helper scrubs keys and tokens.
    dirty = "vllm serve m --api-key sk-secret1234567890 HF_TOKEN=hf_abcdef1234567890"
    clean = mod.redact_secrets(dirty)
    assert "sk-secret1234567890" not in clean
    assert "hf_abcdef1234567890" not in clean
    assert "[REDACTED]" in clean

    # Concurrent mode retains its original safety checks.
    conc_args = mod.parse_args(
        [
            "run",
            "--execution-mode",
            "concurrent",
            "--baseline-url",
            "http://127.0.0.1:8000",
            "--candidate-url",
            "http://127.0.0.1:8001",
            "--baseline-launch-command",
            BASE_CMD,
            "--candidate-launch-command",
            CAND_CMD,
            "--model-name",
            "Qwen/Qwen2.5-1.5B-Instruct",
            "--confirm-colocation",
        ]
    )
    with pytest.raises(ValueError, match="separate-servers"):
        mod.validate_run_mode_safety(conc_args)

    # Sequential mode requires --i-confirm-managed-lifecycle.
    seq_args = mod.parse_args(
        [
            "run",
            "--execution-mode",
            "sequential",
            "--baseline-url",
            "http://127.0.0.1:8000",
            "--baseline-launch-command",
            BASE_CMD,
            "--candidate-launch-command",
            CAND_CMD,
            "--model-name",
            "Qwen/Qwen2.5-1.5B-Instruct",
            "--confirm-colocation",
        ]
    )
    with pytest.raises(ValueError, match="managed-lifecycle"):
        mod.validate_run_mode_safety(seq_args)

    # Managed lifecycle authorization does not permit the application DB fallback.
    seq_args.i_confirm_managed_lifecycle = True
    with pytest.raises(ValueError, match="explicit --database-url"):
        mod.validate_run_mode_safety(seq_args)


# ---------------------------------------------------------------------------
# Process-tree lifecycle & GPU co-location hardening tests
# ---------------------------------------------------------------------------


class _FakeNoSuchProcess(Exception):
    pass


class _FakeAccessDenied(Exception):
    pass


class _FakePsProcess:
    """Deterministic fake psutil.Process supporting tree, create_time, and races."""

    def __init__(
        self,
        pid: int,
        create_time: float = 100.0,
        *,
        running: bool = True,
        children: list[_FakePsProcess] | None = None,
        ignore_terminate: bool = False,
        ignore_kill: bool = False,
        deny_access: bool = False,
        vanished: bool = False,
        children_error: Exception | None = None,
    ) -> None:
        self.pid = pid
        self._create_time = create_time
        self._running = running
        self._children = list(children or [])
        self.ignore_terminate = ignore_terminate
        self.ignore_kill = ignore_kill
        self.deny_access = deny_access
        self.vanished = vanished
        self.children_error = children_error
        self.terminated = False
        self.killed = False

    def is_running(self) -> bool:
        if self.vanished:
            raise _FakeNoSuchProcess(self.pid)
        if self.deny_access:
            raise _FakeAccessDenied(self.pid)
        return self._running

    def create_time(self) -> float:
        if self.vanished:
            raise _FakeNoSuchProcess(self.pid)
        if self.deny_access:
            raise _FakeAccessDenied(self.pid)
        return self._create_time

    def children(self, recursive: bool = True) -> list[_FakePsProcess]:
        if self.children_error is not None:
            raise self.children_error
        if not recursive:
            return list(self._children)
        out: list[_FakePsProcess] = []
        for child in self._children:
            out.append(child)
            out.extend(child.children(recursive=True))
        return out

    def terminate(self) -> None:
        if self.vanished:
            raise _FakeNoSuchProcess(self.pid)
        if self.deny_access:
            raise _FakeAccessDenied(self.pid)
        self.terminated = True
        if not self.ignore_terminate:
            self._running = False

    def kill(self) -> None:
        if self.vanished:
            raise _FakeNoSuchProcess(self.pid)
        if self.deny_access:
            raise _FakeAccessDenied(self.pid)
        self.killed = True
        if not self.ignore_kill:
            self._running = False


class _FakePsutil:
    NoSuchProcess = _FakeNoSuchProcess
    AccessDenied = _FakeAccessDenied

    def __init__(self, procs: dict[int, _FakePsProcess]) -> None:
        self._procs = procs

    def Process(self, pid: int) -> _FakePsProcess:
        if pid not in self._procs:
            raise _FakeNoSuchProcess(pid)
        return self._procs[pid]


class _FakeTreeProc:
    """Fake managed process exposing a specific root+child managed PID set."""

    def __init__(
        self,
        role: str,
        command: str,
        root_pid: int,
        managed_pids: set[int],
        tracker: dict[str, Any],
    ) -> None:
        self.role = role
        self.command = command
        self.pid = root_pid
        self._managed_pids = set(managed_pids)
        self._tracker = tracker
        self.alive = False

    def start_and_wait_healthy(self) -> dict[str, Any]:
        assert self._tracker["active"] == 0
        self.alive = True
        self._tracker["active"] += 1
        return {"role": self.role, "pid": self.pid, "status": "HEALTHY"}

    def get_managed_pids(self) -> set[int]:
        return set(self._managed_pids) if self.alive else set()

    def stop(self) -> dict[str, Any]:
        if self.alive:
            self.alive = False
            self._tracker["active"] -= 1
            return {
                "role": self.role,
                "pid": self.pid,
                "status": "STOPPED",
                "shutdown_verified": True,
            }
        return {"role": self.role, "pid": self.pid, "status": "NOT_STARTED"}


def test_posix_launch_sets_start_new_session_and_shell_false() -> None:
    mod = _load_mod()
    captured_kwargs: dict[str, Any] = {}
    root = _FakePsProcess(500, create_time=10.0)
    fake_ps = _FakePsutil({500: root})

    def _popen(_argv: list[str], **kwargs: Any) -> _FakePopen:
        captured_kwargs.update(kwargs)
        return _FakePopen(500)

    proc = mod.ManagedVLLMProcess(
        role="baseline",
        command=BASE_CMD,
        endpoint_url="http://127.0.0.1:8000",
        popen_fn=_popen,
        health_check_fn=lambda _u: _u == "ok",
        monotonic_fn=_FakeClock().monotonic,
        sleep_fn=_FakeClock().sleep,
        psutil_module=fake_ps,
        is_posix=True,
        getpgid_fn=lambda pid: pid,
    )
    # Flip health check to False (port clean) then True (healthy after launch).
    checks = iter([False, True])
    proc._health_check_fn = lambda _u: next(checks)
    rec = proc.start_and_wait_healthy()
    assert captured_kwargs["shell"] is False
    assert captured_kwargs["start_new_session"] is True
    assert rec["session_pgid"] == 500


def test_managed_root_with_gpu_child_and_unrelated_pid_colocation(tmp_path: Path) -> None:
    mod = _load_mod()

    # 1. NVML reports child PID (2002), NOT root PID (2001): succeeds when child is managed.
    db_ok = _migrate_tmp_db(tmp_path, "child_ok.db")
    tracker_ok: dict[str, Any] = {"active": 0}
    summary_ok = mod.execute_sequential_experiment(
        baseline_launch_command=BASE_CMD,
        candidate_launch_command=CAND_CMD,
        baseline_url="http://127.0.0.1:8000",
        candidate_url="http://127.0.0.1:8001",
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        repetitions=3,
        seed=42,
        output_dir=tmp_path / "out_child_ok",
        database_url=db_ok,
        process_factory=lambda role, cmd: _FakeTreeProc(role, cmd, 2001, {2001, 2002}, tracker_ok),
        collector_factory=lambda: _FakeCollector(gpu_pids=[2002]),
        adapter_factory=lambda url: _FakeAdapter(url),
        runner_factory=lambda _a, sess, _s, rid: _FakeRunner(
            sess, tps=100.0 if "BASELINE" in rid else 110.0
        ),
        quality_probe_fn=lambda **_kw: (_perfect_outputs(), {}),
    )
    assert summary_ok["status"] == "COMPLETED"
    assert tracker_ok["active"] == 0

    # Verify verified_gpu_pid recorded on persisted BenchmarkRun snapshot is child PID 2002.
    engine = create_engine(db_ok)
    try:
        with Session(engine) as sess:
            runs = sess.query(BenchmarkRun).all()
            assert runs
            for r in runs:
                env = r.environment_snapshot_json or {}
                assert env["verified_gpu_pid"] == 2002
                assert env["managed_pids"] == [2001, 2002]
                assert env["colocation_status"] == "VERIFIED"
    finally:
        engine.dispose()

    # 2. NVML reports unrelated GPU PID (8888): co-location fails safely & cleans up.
    db_bad = _migrate_tmp_db(tmp_path, "unrelated_pid.db")
    tracker_bad: dict[str, Any] = {"active": 0}
    summary_bad = mod.execute_sequential_experiment(
        baseline_launch_command=BASE_CMD,
        candidate_launch_command=CAND_CMD,
        baseline_url="http://127.0.0.1:8000",
        candidate_url="http://127.0.0.1:8001",
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        repetitions=3,
        seed=42,
        output_dir=tmp_path / "out_unrelated",
        database_url=db_bad,
        process_factory=lambda role, cmd: _FakeTreeProc(role, cmd, 2001, {2001, 2002}, tracker_bad),
        collector_factory=lambda: _FakeCollector(gpu_pids=[8888]),
        adapter_factory=lambda url: _FakeAdapter(url),
    )
    assert summary_bad["status"] == "FAILED"
    assert summary_bad["final_decision"] == OptimizationDecision.EXPERIMENT_FAILED.value
    assert tracker_bad["active"] == 0
    assert "no managed PID" in (summary_bad["failure_reason"] or "")


def test_graceful_and_forced_descendant_shutdown_and_root_exited_first() -> None:
    mod = _load_mod()

    # Case A: Graceful shutdown of root + child + grandchild.
    grandchild = _FakePsProcess(703, create_time=12.0)
    child = _FakePsProcess(702, create_time=11.0, children=[grandchild])
    root = _FakePsProcess(701, create_time=10.0, children=[child])
    unrelated = _FakePsProcess(999, create_time=5.0)
    ps = _FakePsutil({701: root, 702: child, 703: grandchild, 999: unrelated})
    popen_proc = _FakePopen(701)

    clock = _FakeClock()
    mgr = mod.ManagedVLLMProcess(
        role="baseline",
        command=BASE_CMD,
        endpoint_url="http://127.0.0.1:8000",
        shutdown_timeout_s=2.0,
        monotonic_fn=clock.monotonic,
        sleep_fn=clock.sleep,
        psutil_module=ps,
        is_posix=False,
    )
    mgr._proc = popen_proc
    assert mgr.get_managed_pids() == {701, 702, 703}
    rec = mgr.stop()
    assert rec["shutdown_verified"] is True
    assert rec["descendant_pids"] == [702, 703]
    assert rec["termination_method"] == "tree_terminate"
    assert child.terminated and grandchild.terminated and popen_proc.terminated
    assert not unrelated.terminated and not unrelated.killed and unrelated.is_running()

    # Case B: Descendant ignores terminate and requires forced kill.
    stubborn_child = _FakePsProcess(802, create_time=21.0, ignore_terminate=True)
    root_b = _FakePsProcess(801, create_time=20.0, children=[stubborn_child])
    ps_b = _FakePsutil({801: root_b, 802: stubborn_child})
    popen_b = _FakePopen(801)
    clock_b = _FakeClock()
    mgr_b = mod.ManagedVLLMProcess(
        role="candidate",
        command=CAND_CMD,
        endpoint_url="http://127.0.0.1:8000",
        shutdown_timeout_s=1.0,
        monotonic_fn=clock_b.monotonic,
        sleep_fn=clock_b.sleep,
        psutil_module=ps_b,
        is_posix=False,
    )
    mgr_b._proc = popen_b
    mgr_b.capture_process_tree()
    rec_b = mgr_b.stop()
    assert rec_b["shutdown_verified"] is True
    assert rec_b["force_killed_pids"] == [802]
    assert stubborn_child.terminated and stubborn_child.killed
    assert not stubborn_child.is_running()

    # Case C: Root exits early while managed descendant remains alive.
    orphan_child = _FakePsProcess(902, create_time=31.0)
    root_c = _FakePsProcess(901, create_time=30.0, children=[orphan_child])
    ps_c = _FakePsutil({901: root_c, 902: orphan_child})
    popen_c = _FakePopen(901)
    clock_c = _FakeClock()
    mgr_c = mod.ManagedVLLMProcess(
        role="baseline",
        command=BASE_CMD,
        endpoint_url="http://127.0.0.1:8000",
        shutdown_timeout_s=1.0,
        monotonic_fn=clock_c.monotonic,
        sleep_fn=clock_c.sleep,
        psutil_module=ps_c,
        is_posix=False,
    )
    mgr_c._proc = popen_c
    # Capture tree while root is alive, then simulate root dying while child lives.
    mgr_c.capture_process_tree()
    popen_c._returncode = 0
    root_c._running = False
    rec_c = mgr_c.stop()
    assert rec_c["shutdown_verified"] is True
    assert orphan_child.terminated and not orphan_child.is_running()


def test_surviving_descendant_fails_verification_and_races_handled_safely() -> None:
    mod = _load_mod()

    # Case A: Descendant survives both terminate and kill -> shutdown_verified=False + raises.
    immortal = _FakePsProcess(602, create_time=41.0, ignore_terminate=True, ignore_kill=True)
    root = _FakePsProcess(601, create_time=40.0, children=[immortal])
    ps = _FakePsutil({601: root, 602: immortal})
    clock = _FakeClock()
    mgr = mod.ManagedVLLMProcess(
        role="candidate",
        command=CAND_CMD,
        endpoint_url="http://127.0.0.1:8000",
        shutdown_timeout_s=1.0,
        monotonic_fn=clock.monotonic,
        sleep_fn=clock.sleep,
        psutil_module=ps,
        is_posix=False,
    )
    mgr._proc = _FakePopen(601)
    mgr.capture_process_tree()
    with pytest.raises(mod.ServerLifecycleError, match="surviving PIDs"):
        mgr.stop()
    assert mgr.record["shutdown_verified"] is False
    assert mgr.record["surviving_pids"] == [602]

    # Case B: PID reuse (create_time mismatch) must NOT signal the unrelated new process.
    reused_unrelated = _FakePsProcess(555, create_time=9999.0)
    root_reuse = _FakePsProcess(554, create_time=10.0)
    ps_reuse = _FakePsutil({554: root_reuse, 555: reused_unrelated})
    clock_r = _FakeClock()
    mgr_r = mod.ManagedVLLMProcess(
        role="baseline",
        command=BASE_CMD,
        endpoint_url="http://127.0.0.1:8000",
        shutdown_timeout_s=1.0,
        monotonic_fn=clock_r.monotonic,
        sleep_fn=clock_r.sleep,
        psutil_module=ps_reuse,
        is_posix=False,
    )
    mgr_r._proc = _FakePopen(554)
    mgr_r._tracked_identities = {554: 10.0, 555: 11.0}  # 555 originally had ct=11.0!
    rec_r = mgr_r.stop()
    assert rec_r["shutdown_verified"] is True
    assert not reused_unrelated.terminated and not reused_unrelated.killed

    # Case C: NoSuchProcess race succeeds cleanly; AccessDenied fails verification honestly.
    vanished = _FakePsProcess(444, create_time=15.0, vanished=True)
    root_v = _FakePsProcess(443, create_time=14.0, children=[vanished])
    ps_v = _FakePsutil({443: root_v, 444: vanished})
    clock_v = _FakeClock()
    mgr_v = mod.ManagedVLLMProcess(
        role="baseline",
        command=BASE_CMD,
        endpoint_url="http://127.0.0.1:8000",
        shutdown_timeout_s=1.0,
        monotonic_fn=clock_v.monotonic,
        sleep_fn=clock_v.sleep,
        psutil_module=ps_v,
        is_posix=False,
    )
    mgr_v._proc = _FakePopen(443)
    rec_v = mgr_v.stop()
    assert rec_v["shutdown_verified"] is True

    denied = _FakePsProcess(334, create_time=15.0, deny_access=True)
    root_d = _FakePsProcess(333, create_time=14.0, children=[denied])
    ps_d = _FakePsutil({333: root_d, 334: denied})
    clock_d = _FakeClock()
    mgr_d = mod.ManagedVLLMProcess(
        role="baseline",
        command=BASE_CMD,
        endpoint_url="http://127.0.0.1:8000",
        shutdown_timeout_s=1.0,
        monotonic_fn=clock_d.monotonic,
        sleep_fn=clock_d.sleep,
        psutil_module=ps_d,
        is_posix=False,
    )
    mgr_d._proc = _FakePopen(333)
    with pytest.raises(mod.ServerLifecycleError, match="access-denied"):
        mgr_d.stop()
    assert mgr_d.record["shutdown_verified"] is False
    assert 334 in mgr_d.record["access_denied_pids"]


def test_managed_process_captures_and_redacts_startup_log_tail(
    tmp_path: Path,
) -> None:
    mod = _load_mod()
    log_path = tmp_path / "candidate_vllm.log"

    command = (
        f'{shlex.quote(Path(sys.executable).as_posix())} -c "'
        "import sys; "
        "print('vLLM startup diagnostic on stdout'); "
        "print('API_' + 'KEY=' + 'sk-' + 'abcdefghijklmnopqrstuvwxyz123456', file=sys.stderr); "
        "print('startup failed', file=sys.stderr); "
        "sys.exit(1)"
        '"'
    )

    proc = mod.ManagedVLLMProcess(
        role="candidate",
        command=command,
        endpoint_url="http://127.0.0.1:8001",
        startup_timeout_s=10.0,
        poll_interval_s=0.02,
        log_path=log_path,
        health_check_fn=lambda _url: False,
    )

    with pytest.raises(mod.ServerLifecycleError, match="exited unexpectedly"):
        proc.start_and_wait_healthy()

    assert log_path.is_file()
    raw_log = log_path.read_text(encoding="utf-8")
    assert "vLLM startup diagnostic on stdout" in raw_log
    assert "startup failed" in raw_log

    tail = proc.record["startup_log_tail"]
    assert tail is not None
    assert "vLLM startup diagnostic on stdout" in tail
    assert "startup failed" in tail
    assert "API_KEY=[REDACTED]" in tail
    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in tail
    assert proc.record["log_path"] == str(log_path)

    proc.stop()
