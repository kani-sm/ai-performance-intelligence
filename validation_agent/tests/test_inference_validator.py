"""Isolated unit tests for Stage 4 InferenceValidator (no live server or network required)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from validation_agent.config.schema import (
    AgentDistributionMode,
    AgentSourceDistribution,
    EnvironmentType,
    ValidationProfileConfig,
)
from validation_agent.evidence.collector import EvidenceCollector, verify_manifest
from validation_agent.evidence.integrity import (
    capture_directory_snapshot,
    compare_directory_snapshots,
)
from validation_agent.orchestrator.contracts import (
    ExecutionMode,
    HardwareValidationVerdict,
    ProvenanceTag,
    ValidationReport,
    ValidationStatus,
)
from validation_agent.orchestrator.safety import SafeSubprocessRunner, WriteFence
from validation_agent.reporting import write_validation_reports
from validation_agent.validators.base import ValidatorContext
from validation_agent.validators.inference import (
    InferenceValidator,
    evaluate_colocation_status,
    validate_and_sanitize_endpoint_url,
)


class _ForbiddenSubprocessRunner(SafeSubprocessRunner):
    """Fails immediately if InferenceValidator attempts to launch any subprocess/server."""

    def run(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "InferenceValidator must not launch or execute subprocesses."
        )


def _make_inference_context(
    tmp_path: Path,
    *,
    require_gpu: bool = True,
    seed_gpu_env: bool = False,
) -> tuple[ValidatorContext, Path, Path]:
    target_root = tmp_path / "working_project"
    target_root.mkdir(parents=True, exist_ok=True)
    if seed_gpu_env:
        gpu_dir = target_root / "deployment" / "gpu"
        (gpu_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        (gpu_dir / ".env.gpu").write_text(
            'VLLM_HOST="127.0.0.1"\n'
            'VLLM_PORT="8000"\n'
            'MODEL_NAME="Qwen/Qwen2.5-1.5B-Instruct"\n'
            'WEIGHT_DTYPE="bfloat16"\n'
            'GPU_MEMORY_UTILIZATION="0.85"\n'
            'HF_TOKEN="hf_SHOULD_NEVER_BE_READ_123456"\n',
            encoding="utf-8",
        )
        (gpu_dir / "artifacts" / "last_vllm_launch_command.txt").write_text(
            "vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype bfloat16 --tensor-parallel-size 1\n",
            encoding="utf-8",
        )
        (gpu_dir / ".vllm.pid").write_text("4242\n", encoding="utf-8")

    staging_root = tmp_path / "staging"
    evidence_root = tmp_path / "evidence"
    agent_root = tmp_path / "agent_src"
    agent_root.mkdir(parents=True, exist_ok=True)
    staging_run = staging_root / "run_inf_1"
    staging_run.mkdir(parents=True, exist_ok=True)

    profile = ValidationProfileConfig(
        profile_name="inf_test",
        environment_type=EnvironmentType.COLAB_GPU_PY312
        if require_gpu
        else EnvironmentType.COLAB_CPU_PY312,
        require_gpu=require_gpu,
        require_drive_mount=False,
        agent_source=AgentSourceDistribution(
            mode=AgentDistributionMode.LOCAL_PATH,
            agent_root=agent_root.resolve().as_posix(),
        ),
        target_project_root=target_root.resolve().as_posix(),
        evidence_root=evidence_root.resolve().as_posix(),
        local_staging_root=staging_root.resolve().as_posix(),
    )
    fence = WriteFence(
        allowed_write_roots=[staging_root, evidence_root],
        forbidden_roots=[target_root, agent_root],
    )
    collector = EvidenceCollector(
        run_id="run_inf_1", run_dir=staging_run, write_fence=fence
    )
    ctx = ValidatorContext(
        profile=profile,
        target_project_root=target_root,
        staging_run_dir=staging_run,
        evidence_collector=collector,
        write_fence=fence,
        runner=_ForbiddenSubprocessRunner(),
    )
    return ctx, target_root, staging_run


def _healthy_probe(
    *,
    version: str = "0.7.3",
    model_ids: list[str] | None = None,
    max_model_len: int | None = 2048,
) -> dict[str, Any]:
    return {
        "reachable": True,
        "timed_out": False,
        "health": {"ok": True, "http_status": 200},
        "version": {"ok": True, "version": version, "provenance": "MEASURED"},
        "models": {
            "ok": bool(model_ids),
            "model_ids": model_ids
            if model_ids is not None
            else ["Qwen/Qwen2.5-1.5B-Instruct"],
            "max_model_len": max_model_len,
        },
        "metrics": {"ok": True, "http_status": 200, "sample_line_count": 95},
        "errors": [],
    }


def test_healthy_service_with_discovered_config_colocation_and_report_integration(
    tmp_path: Path,
) -> None:
    ctx, target_root, staging_run = _make_inference_context(
        tmp_path, require_gpu=True, seed_gpu_env=True
    )
    before = capture_directory_snapshot(target_root)

    res = InferenceValidator(
        confirm_colocation=True,
        gpu_uuid="GPU-l4-1111",
        gpu_process_pids=[4242],
        endpoint_probe=lambda _url, _to: _healthy_probe(),
    ).run(ctx)

    after = capture_directory_snapshot(target_root)
    assert compare_directory_snapshots(before, after).unchanged is True
    assert res.status == ValidationStatus.PASSED
    assert res.provenance == ProvenanceTag.MEASURED
    assert res.details["vllm_version"] == "0.7.3"
    assert res.details["exposed_models"] == ["Qwen/Qwen2.5-1.5B-Instruct"]
    assert res.details["runtime_config"]["dtype"] == "bfloat16"
    assert res.details["runtime_config"]["max_model_len"] == 2048
    assert res.details["runtime_config"]["tensor_parallel_size"] == 1
    assert res.details["runtime_config"]["kv_cache_dtype"] is None
    assert res.details["colocation"]["association_status"] == "VERIFIED"
    assert any("loopback" in w.lower() for w in res.warnings)

    # Confirm secret in .env.gpu was never read or leaked into evidence or reports.
    manifest_path, _ = ctx.evidence_collector.finalize_manifest()
    verify_manifest(manifest_path, staging_run)
    report = ValidationReport(
        run_id="run_inf_1",
        profile_name="inf_test",
        execution_mode=ExecutionMode.READ_ONLY,
        agent_source_root=ctx.profile.agent_source.agent_root,
        target_project_root=ctx.profile.target_project_root,
        evidence_output_dir=staging_run.as_posix(),
        python_version="3.12.3",
        hardware_verdict=HardwareValidationVerdict.GPU_PRESENT_READ_ONLY,
        overall_status=ValidationStatus.PASSED,
        started_at=res.started_at,
        completed_at=datetime.now(UTC),
        stages=[res],
        evidence=ctx.evidence_collector.records,
        honesty_statement="Read-only inference probe completed; no server launched.",
    )
    generated = write_validation_reports(
        report, output_dir=staging_run, write_fence=ctx.write_fence
    )
    assert "hf_SHOULD_NEVER_BE_READ_123456" not in Path(generated.json_path).read_text(
        encoding="utf-8"
    )


def test_unhealthy_service_and_service_unavailable_never_launch_server(
    tmp_path: Path,
) -> None:
    # 1. Service unreachable -> UNAVAILABLE (no server started).
    ctx_down, _, _ = _make_inference_context(tmp_path / "down", require_gpu=True)
    res_down = InferenceValidator(
        endpoint_url="http://127.0.0.1:8000",
        endpoint_probe=lambda _u, _t: {
            "reachable": False,
            "timed_out": False,
            "errors": ["service_unreachable"],
        },
    ).run(ctx_down)
    assert res_down.status == ValidationStatus.UNAVAILABLE
    assert res_down.provenance == ProvenanceTag.UNAVAILABLE
    assert res_down.details["service_running"] is False

    # 2. Unhealthy /health 503 -> FAILED.
    ctx_unhealthy, _, _ = _make_inference_context(
        tmp_path / "unhealthy", require_gpu=True
    )
    res_unhealthy = InferenceValidator(
        endpoint_url="http://127.0.0.1:8000",
        endpoint_probe=lambda _u, _t: {
            "reachable": True,
            "timed_out": False,
            "health": {"ok": False, "http_status": 503},
            "version": {"ok": False, "version": None},
            "models": {"ok": False, "model_ids": []},
            "metrics": {"ok": False, "sample_line_count": 0},
            "errors": ["health_http_503"],
        },
    ).run(ctx_unhealthy)
    assert res_unhealthy.status == ValidationStatus.FAILED
    assert any("/health check failed" in e for e in res_unhealthy.errors)


def test_http_timeout_malformed_response_and_model_identity_unavailable(
    tmp_path: Path,
) -> None:
    # 1. HTTP timeout -> FAILED.
    ctx_to, _, _ = _make_inference_context(tmp_path / "timeout", require_gpu=True)
    res_to = InferenceValidator(
        endpoint_url="http://127.0.0.1:8000",
        http_timeout_s=2.0,
        endpoint_probe=lambda _u, _t: {
            "reachable": False,
            "timed_out": True,
            "errors": ["health_timeout"],
        },
    ).run(ctx_to)
    assert res_to.status == ValidationStatus.FAILED
    assert any("timed out" in e for e in res_to.errors)

    # 2. Malformed /v1/models response -> FAILED.
    ctx_mal, _, _ = _make_inference_context(tmp_path / "malformed", require_gpu=True)
    res_mal = InferenceValidator(
        endpoint_url="http://127.0.0.1:8000",
        endpoint_probe=lambda _u, _t: {
            "reachable": True,
            "timed_out": False,
            "health": {"ok": True, "http_status": 200},
            "version": {"ok": True, "version": "0.7.3"},
            "models": {"ok": False, "model_ids": []},
            "metrics": {"ok": True, "sample_line_count": 10},
            "errors": ["models_malformed_response"],
        },
    ).run(ctx_mal)
    assert res_mal.status == ValidationStatus.FAILED
    assert any("Malformed /v1/models" in e for e in res_mal.errors)

    # 3. Model identity unavailable (empty models list) -> warning + UNAVAILABLE check.
    ctx_nomodel, _, _ = _make_inference_context(tmp_path / "nomodel", require_gpu=True)
    res_nomodel = InferenceValidator(
        endpoint_url="http://127.0.0.1:8000",
        endpoint_probe=lambda _u, _t: _healthy_probe(model_ids=[], max_model_len=None),
    ).run(ctx_nomodel)
    checks = {c["check_id"]: c for c in res_nomodel.details["checks"]}
    assert checks["inference.model_identity"]["status"] == "UNAVAILABLE"
    assert checks["inference.runtime_config"]["status"] == "UNAVAILABLE"


def test_endpoint_validation_credential_redaction_and_colocation_rules(
    tmp_path: Path,
) -> None:
    # 1. Invalid scheme blocked.
    bad_url, err, _ = validate_and_sanitize_endpoint_url("ftp://127.0.0.1:8000")
    assert bad_url is None and err is not None

    ctx_bad, _, _ = _make_inference_context(tmp_path / "bad_scheme", require_gpu=True)
    res_bad = InferenceValidator(endpoint_url="ftp://127.0.0.1:8000").run(ctx_bad)
    assert res_bad.status == ValidationStatus.BLOCKED

    # 2. Embedded credentials stripped before logging/probing.
    ctx_cred, _, staging_run = _make_inference_context(
        tmp_path / "creds", require_gpu=True
    )
    seen_urls: list[str] = []

    def _capture_url(url: str, _timeout: float) -> dict[str, Any]:
        seen_urls.append(url)
        return _healthy_probe()

    res_cred = InferenceValidator(
        endpoint_url="http://alice:supersecretpass@127.0.0.1:8000",
        endpoint_probe=_capture_url,
    ).run(ctx_cred)
    assert seen_urls == ["http://127.0.0.1:8000"]
    assert res_cred.status == ValidationStatus.PASSED
    assert any("Embedded credentials" in w for w in res_cred.warnings)
    persisted = (staging_run / "inference" / "inference_validation.json").read_text(
        encoding="utf-8"
    )
    assert "supersecretpass" not in persisted

    # 3. Loopback without confirmation and PID mismatch both fail closed to UNAVAILABLE.
    unconfirmed = evaluate_colocation_status(
        endpoint_url="http://localhost:8000",
        confirm_colocation=False,
        gpu_uuid="GPU-l4-1111",
        managed_vllm_pids=[4242],
        gpu_process_pids=[4242],
    )
    assert unconfirmed["association_status"] == "UNAVAILABLE"
    assert unconfirmed["attach_gpu_telemetry"] is False

    pid_mismatch = evaluate_colocation_status(
        endpoint_url="http://127.0.0.1:8000",
        confirm_colocation=True,
        gpu_uuid="GPU-l4-1111",
        managed_vllm_pids=[1001],
        gpu_process_pids=[9999],
    )
    assert pid_mismatch["association_status"] == "UNAVAILABLE"
    assert pid_mismatch["attach_gpu_telemetry"] is False


def test_no_endpoint_configured_skips_cleanly_without_launching_server(
    tmp_path: Path,
) -> None:
    cpu_ctx, _, _ = _make_inference_context(tmp_path / "cpu", require_gpu=False)
    cpu_res = InferenceValidator().run(cpu_ctx)
    assert cpu_res.status == ValidationStatus.SKIPPED_NO_GPU
    assert cpu_res.provenance == ProvenanceTag.UNAVAILABLE

    gpu_ctx, _, _ = _make_inference_context(tmp_path / "gpu", require_gpu=True)
    gpu_res = InferenceValidator().run(gpu_ctx)
    assert gpu_res.status == ValidationStatus.SKIPPED
    assert gpu_res.provenance == ProvenanceTag.UNAVAILABLE
