"""Isolated unit tests for Stage 4 GPUValidator (no live GPU required)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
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
from validation_agent.orchestrator.safety import (
    CommandExecutionResult,
    SafeSubprocessRunner,
    WriteFence,
    redact_secrets,
)
from validation_agent.reporting import write_validation_reports
from validation_agent.validators.base import ValidatorContext
from validation_agent.validators.gpu import (
    GPUValidator,
    ModelFitRequest,
    evaluate_precision_compatibility,
)


class _MockGPURunner(SafeSubprocessRunner):
    """Simulates nvidia-smi, capture_env_snapshot.py, profilers, and check_model_fit.py."""

    def __init__(
        self,
        *,
        nvidia_smi_missing: bool = False,
        nvidia_smi_timed_out: bool = False,
        nvidia_smi_rc: int = 0,
        gpu_csv: str = "0, NVIDIA L4, GPU-l4-1111, 550.54.14, 23034, 4096, 35, 18, 8.9\n",
        apps_csv: str = "4242, GPU-l4-1111, 4096\n",
        smi_stderr: str = "",
        env_snapshot_payload: dict[str, Any] | str | None = None,
        env_snapshot_timed_out: bool = False,
        ncu_perm_blocked: bool = False,
        model_fit_payload: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.nvidia_smi_missing = nvidia_smi_missing
        self.nvidia_smi_timed_out = nvidia_smi_timed_out
        self.nvidia_smi_rc = nvidia_smi_rc
        self.gpu_csv = gpu_csv
        self.apps_csv = apps_csv
        self.smi_stderr = smi_stderr
        self.env_snapshot_payload = env_snapshot_payload
        self.env_snapshot_timed_out = env_snapshot_timed_out
        self.ncu_perm_blocked = ncu_perm_blocked
        self.model_fit_payload = model_fit_payload
        self.calls: list[list[str]] = []

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None = None,
        timeout_s: float | None = None,
        extra_env: Mapping[str, str] | None = None,
    ) -> CommandExecutionResult:
        validated = self.allowlist.validate(argv)
        self.calls.append(validated)
        exe = Path(validated[0]).name.lower()

        if exe == "nvidia-smi":
            if self.nvidia_smi_missing:
                raise FileNotFoundError("nvidia-smi not found")
            if self.nvidia_smi_timed_out:
                return CommandExecutionResult(
                    argv_redacted=validated,
                    returncode=None,
                    timed_out=True,
                    duration_s=15.0,
                    stdout_redacted="",
                    stderr_redacted="",
                )
            stderr_clean, rules = redact_secrets(self.smi_stderr)
            if any("--query-compute-apps" in a for a in validated):
                return CommandExecutionResult(
                    argv_redacted=validated,
                    returncode=self.nvidia_smi_rc,
                    duration_s=0.01,
                    stdout_redacted=self.apps_csv,
                    stderr_redacted=stderr_clean,
                    secrets_redacted=rules,
                )
            return CommandExecutionResult(
                argv_redacted=validated,
                returncode=self.nvidia_smi_rc,
                duration_s=0.01,
                stdout_redacted=self.gpu_csv,
                stderr_redacted=stderr_clean,
                secrets_redacted=rules,
            )

        if any("capture_env_snapshot.py" in a for a in validated):
            if self.env_snapshot_timed_out:
                return CommandExecutionResult(
                    argv_redacted=validated,
                    returncode=None,
                    timed_out=True,
                    duration_s=30.0,
                )
            if self.env_snapshot_payload is not None and "--output" in validated:
                out_path = Path(validated[validated.index("--output") + 1])
                out_path.parent.mkdir(parents=True, exist_ok=True)
                raw_text = (
                    self.env_snapshot_payload
                    if isinstance(self.env_snapshot_payload, str)
                    else json.dumps(self.env_snapshot_payload)
                )
                out_path.write_text(raw_text, encoding="utf-8")
            return CommandExecutionResult(
                argv_redacted=validated,
                returncode=0,
                duration_s=0.02,
                stdout_redacted="ok\n",
            )

        if exe == "ncu" and "--query-metrics" in validated:
            if self.ncu_perm_blocked:
                return CommandExecutionResult(
                    argv_redacted=validated,
                    returncode=1,
                    duration_s=0.02,
                    stderr_redacted="==ERROR== ERR_NVGPUCTRPERM - permission denied\n",
                )
            return CommandExecutionResult(
                argv_redacted=validated,
                returncode=0,
                duration_s=0.02,
                stdout_redacted="dram__bytes_read.sum\ndram__bytes_write.sum\n",
            )

        if exe in {"dcgmi", "nsys", "ncu"}:
            return CommandExecutionResult(
                argv_redacted=validated,
                returncode=0,
                duration_s=0.01,
                stdout_redacted=f"{exe} 2024.3\n",
            )

        if self.model_fit_payload is not None and "--output" in validated:
            out_path = Path(validated[validated.index("--output") + 1])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(self.model_fit_payload), encoding="utf-8")
            rc = 0 if self.model_fit_payload.get("fits", False) else 2
            return CommandExecutionResult(
                argv_redacted=validated,
                returncode=rc,
                duration_s=0.02,
                stdout_redacted=json.dumps(self.model_fit_payload),
            )

        return CommandExecutionResult(
            argv_redacted=validated, returncode=0, duration_s=0.01
        )


def _make_gpu_context(
    tmp_path: Path,
    *,
    require_gpu: bool,
    runner: SafeSubprocessRunner,
) -> tuple[ValidatorContext, Path, Path]:
    target_root = tmp_path / "working_project"
    (target_root / "deployment" / "gpu").mkdir(parents=True, exist_ok=True)
    (target_root / "deployment" / "gpu" / "capture_env_snapshot.py").write_text(
        "# stub\n", encoding="utf-8"
    )
    (target_root / "deployment" / "gpu" / "check_model_fit.py").write_text(
        "# stub\n", encoding="utf-8"
    )
    staging_root = tmp_path / "staging"
    evidence_root = tmp_path / "evidence"
    agent_root = tmp_path / "agent_src"
    agent_root.mkdir(parents=True, exist_ok=True)
    staging_run = staging_root / "run_gpu_1"
    staging_run.mkdir(parents=True, exist_ok=True)

    profile = ValidationProfileConfig(
        profile_name="gpu_test_profile",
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
        run_id="run_gpu_1", run_dir=staging_run, write_fence=fence
    )
    ctx = ValidatorContext(
        profile=profile,
        target_project_root=target_root,
        staging_run_dir=staging_run,
        evidence_collector=collector,
        write_fence=fence,
        runner=runner,
        python_executable="python3.12",
    )
    return ctx, target_root, staging_run


def _nvml_available_snapshot() -> dict[str, Any]:
    return {
        "gpu_nvml": {
            "available": True,
            "provenance": "MEASURED",
            "driver_version": "550.54.14",
            "device_count": 1,
            "devices": [
                {
                    "index": 0,
                    "gpu_model": "NVIDIA L4",
                    "gpu_uuid": "GPU-l4-1111",
                    "compute_capability": "8.9",
                    "vram_total_gb": 22.494,
                    "vram_used_bytes": 4294967296,
                }
            ],
        },
        "cuda": {"torch_cuda_version": "12.4", "nvcc_available": True},
    }


def _torch_cuda_ok() -> dict[str, Any]:
    return {
        "pytorch_installed": True,
        "pytorch_version": "2.5.1+cu124",
        "torch_cuda_version": "12.4",
        "cuda_available": True,
        "device_count": 1,
        "devices": [{"index": 0, "name": "NVIDIA L4", "compute_capability": "8.9"}],
        "status": "AVAILABLE",
        "provenance": ProvenanceTag.MEASURED.value,
    }


def test_gpu_and_nvml_available_with_pytorch_cuda_and_colocation(
    tmp_path: Path,
) -> None:
    runner = _MockGPURunner(
        env_snapshot_payload=_nvml_available_snapshot(),
        ncu_perm_blocked=True,
        smi_stderr="warning: HF_TOKEN=hf_SECRETVALUE123456789 ignored",
    )
    ctx, target_root, staging_run = _make_gpu_context(
        tmp_path, require_gpu=True, runner=runner
    )
    before = capture_directory_snapshot(target_root)

    res = GPUValidator(inference_pids=[4242], torch_probe=_torch_cuda_ok).run(ctx)

    after = capture_directory_snapshot(target_root)
    assert compare_directory_snapshots(before, after).unchanged is True
    assert res.status == ValidationStatus.PASSED
    assert res.provenance == ProvenanceTag.MEASURED
    assert res.details["gpu_available"] is True
    assert res.details["nvml_available"] is True
    assert res.details["telemetry_status"] == "AVAILABLE"
    assert res.details["gpu_architecture"] == "Ada Lovelace"
    assert res.details["gpu_sm_utilization_pct"] == 35.0
    assert res.details["nvml_memory_controller_utilization_pct"] == 18.0
    assert res.details["dram_bandwidth_achieved_gbps"] is None
    assert (
        res.details["dram_bandwidth_achieved_provenance"]
        == ProvenanceTag.UNAVAILABLE.value
    )
    assert any("ERR_NVGPUCTRPERM" in w for w in res.warnings)

    check_ids = {c["check_id"]: c for c in res.details["checks"]}
    assert check_ids["gpu.hardware_detection"]["status"] == "PASSED"
    assert check_ids["gpu.nvml_telemetry"]["status"] == "PASSED"
    assert check_ids["gpu.pytorch_cuda"]["status"] == "PASSED"
    assert check_ids["gpu.colocation_association"]["status"] == "PASSED"

    # Manifest & report integration check (including zero secret leaks).
    manifest_path, _ = ctx.evidence_collector.finalize_manifest()
    verify_manifest(manifest_path, staging_run)
    report = ValidationReport(
        run_id="run_gpu_1",
        profile_name="gpu_test_profile",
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
        honesty_statement="GPU detected in read-only probe; no benchmarks executed.",
    )
    generated = write_validation_reports(
        report, output_dir=staging_run, write_fence=ctx.write_fence
    )
    assert Path(generated.json_path).is_file()
    assert Path(generated.markdown_path).is_file()


def test_gpu_available_but_nvml_unavailable_distinguished_cleanly(
    tmp_path: Path,
) -> None:
    runner = _MockGPURunner(
        env_snapshot_payload={
            "gpu_nvml": {
                "available": False,
                "provenance": "UNAVAILABLE",
                "reason": "pynvml_not_installed",
            }
        }
    )
    ctx, _, _ = _make_gpu_context(tmp_path, require_gpu=True, runner=runner)
    res = GPUValidator(torch_probe=_torch_cuda_ok).run(ctx)

    assert res.status == ValidationStatus.PASSED
    assert res.details["gpu_available"] is True
    assert res.details["nvml_available"] is False
    assert res.details["telemetry_status"] == "UNAVAILABLE"
    assert any("NVML telemetry is unavailable" in w for w in res.warnings)


def test_gpu_absent_and_missing_nvidia_smi_cpu_vs_gpu_profiles(tmp_path: Path) -> None:
    def _torch_absent() -> dict[str, Any]:
        return {
            "pytorch_installed": False,
            "cuda_available": False,
            "status": "PYTORCH_NOT_INSTALLED",
            "provenance": ProvenanceTag.UNAVAILABLE.value,
        }

    cpu_ctx, _, _ = _make_gpu_context(
        tmp_path / "cpu",
        require_gpu=False,
        runner=_MockGPURunner(nvidia_smi_missing=True),
    )
    cpu_res = GPUValidator(torch_probe=_torch_absent).run(cpu_ctx)
    assert cpu_res.status == ValidationStatus.SKIPPED_NO_GPU
    assert cpu_res.provenance == ProvenanceTag.UNAVAILABLE
    assert cpu_res.details["gpu_available"] is False
    assert cpu_res.details["pytorch_cuda"]["status"] == "PYTORCH_NOT_INSTALLED"

    gpu_ctx, _, _ = _make_gpu_context(
        tmp_path / "gpu",
        require_gpu=True,
        runner=_MockGPURunner(nvidia_smi_missing=True),
    )
    gpu_res = GPUValidator(torch_probe=_torch_absent).run(gpu_ctx)
    assert gpu_res.status == ValidationStatus.BLOCKED
    assert gpu_res.provenance == ProvenanceTag.UNAVAILABLE


def test_pytorch_installed_but_cuda_unavailable_flagged(tmp_path: Path) -> None:
    def _torch_no_cuda() -> dict[str, Any]:
        return {
            "pytorch_installed": True,
            "pytorch_version": "2.5.1+cpu",
            "torch_cuda_version": None,
            "cuda_available": False,
            "device_count": 0,
            "devices": [],
            "status": "CUDA_UNAVAILABLE",
            "provenance": ProvenanceTag.MEASURED.value,
        }

    ctx, _, _ = _make_gpu_context(
        tmp_path,
        require_gpu=True,
        runner=_MockGPURunner(env_snapshot_payload=_nvml_available_snapshot()),
    )
    res = GPUValidator(torch_probe=_torch_no_cuda).run(ctx)
    checks = {c["check_id"]: c for c in res.details["checks"]}
    assert checks["gpu.pytorch_cuda"]["status"] == "FAILED"
    assert any("torch.cuda.is_available() is False" in w for w in res.warnings)


def test_incomplete_properties_malformed_output_and_timeouts_do_not_fabricate(
    tmp_path: Path,
) -> None:
    # 1. Incomplete properties ([N/A]) + malformed line + malformed snapshot JSON.
    runner_bad = _MockGPURunner(
        gpu_csv="bad,line\n0, NVIDIA L4, GPU-l4-1111, [N/A], [N/A], [N/A], [N/A], [N/A], [N/A]\n",
        env_snapshot_payload="{not valid json",
    )
    ctx_bad, _, _ = _make_gpu_context(
        tmp_path / "bad", require_gpu=True, runner=runner_bad
    )
    res_bad = GPUValidator(torch_probe=_torch_cuda_ok).run(ctx_bad)
    assert res_bad.details["gpu_available"] is True
    assert res_bad.details["vram_total_gb"] is None
    assert res_bad.details["compute_capability"] is None
    assert res_bad.details["gpu_sm_utilization_pct"] is None
    assert any("Malformed nvidia-smi" in w for w in res_bad.warnings)
    assert any("Incomplete GPU device properties" in w for w in res_bad.warnings)
    assert any("malformed_json" in w for w in res_bad.warnings)

    # 2. Telemetry command timeouts handled cleanly.
    runner_to = _MockGPURunner(nvidia_smi_timed_out=True, env_snapshot_timed_out=True)
    ctx_to, _, _ = _make_gpu_context(
        tmp_path / "timeout", require_gpu=False, runner=runner_to
    )
    res_to = GPUValidator(torch_probe=_torch_cuda_ok).run(ctx_to)
    assert res_to.status == ValidationStatus.SKIPPED_NO_GPU
    assert any("nvidia-smi GPU query timed out" in w for w in res_to.warnings)
    assert any("capture_env_snapshot.py timed out" in w for w in res_to.warnings)


def test_precision_compatibility_and_model_fit_preflight(tmp_path: Path) -> None:
    t4 = evaluate_precision_compatibility("7.5")
    assert t4["gpu_architecture"] == "Turing"
    assert t4["bf16_supported"] is False
    assert t4["native_fp8_supported"] is False

    l4 = evaluate_precision_compatibility("8.9")
    assert l4["gpu_architecture"] == "Ada Lovelace"
    assert l4["bf16_supported"] is True
    assert l4["native_fp8_supported"] is True

    ctx, _, _ = _make_gpu_context(
        tmp_path,
        require_gpu=True,
        runner=_MockGPURunner(
            env_snapshot_payload=_nvml_available_snapshot(),
            model_fit_payload={
                "model_name": "HugeModel-70B",
                "provenance": "ESTIMATED",
                "fits": False,
                "blocking_reasons": ["weights_exceed_usable_vram"],
            },
        ),
    )
    res = GPUValidator(
        model_fit_request=ModelFitRequest(model_name="HugeModel-70B", params_b=70.0),
        torch_probe=_torch_cuda_ok,
    ).run(ctx)
    assert res.status == ValidationStatus.FAILED
    assert "gpu-model-fit-preflight" in res.evidence_ids
