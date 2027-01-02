"""Isolated unit tests for Stage 5 PerformanceValidator (read-only, no benchmarks launched)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from validation_agent.config.schema import (
    AgentDistributionMode,
    AgentSourceDistribution,
    EnvironmentType,
    ValidationProfileConfig,
)
from validation_agent.evidence.collector import EvidenceCollector, compute_sha256_file
from validation_agent.evidence.integrity import (
    capture_directory_snapshot,
    compare_directory_snapshots,
)
from validation_agent.orchestrator.contracts import ProvenanceTag, ValidationStatus
from validation_agent.orchestrator.safety import SafeSubprocessRunner, WriteFence
from validation_agent.validators.base import ValidatorContext
from validation_agent.validators.performance import PerformanceValidator


class _NoExecRunner(SafeSubprocessRunner):
    """Guarantees PerformanceValidator launches zero benchmarks or subprocesses."""

    def run(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "PerformanceValidator must not launch benchmarks or subprocesses."
        )


def _make_perf_context(tmp_path: Path) -> tuple[ValidatorContext, Path]:
    target_root = tmp_path / "working_project"
    (target_root / "artifacts" / "colab_experiments").mkdir(parents=True, exist_ok=True)
    (target_root / "data" / "traces").mkdir(parents=True, exist_ok=True)
    staging_root = tmp_path / "staging"
    evidence_root = tmp_path / "evidence"
    agent_root = tmp_path / "agent_src"
    agent_root.mkdir(parents=True, exist_ok=True)
    staging_run = staging_root / "run_perf_1"
    staging_run.mkdir(parents=True, exist_ok=True)

    profile = ValidationProfileConfig(
        profile_name="perf_test",
        environment_type=EnvironmentType.LOCAL_TEST,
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
        run_id="run_perf_1", run_dir=staging_run, write_fence=fence
    )
    ctx = ValidatorContext(
        profile=profile,
        target_project_root=target_root,
        staging_run_dir=staging_run,
        evidence_collector=collector,
        write_fence=fence,
        runner=_NoExecRunner(),
    )
    return ctx, target_root


def _valid_trace_archive(
    *,
    repetitions: int = 3,
    provenance: str = "MEASURED",
    include_model: bool = True,
) -> dict[str, Any]:
    runs = []
    for idx in range(repetitions):
        runs.append(
            {
                "benchmark_run": {
                    "id": f"bench-{idx}",
                    "repetition_group_id": "grp-1",
                    "repetition_index": idx,
                },
                "model_spec": {"model_name": "Qwen/Qwen2.5-1.5B-Instruct"}
                if include_model
                else {},
                "hardware_profile": {"gpu_model": "NVIDIA L4"},
                "metric_samples": [
                    {
                        "metric_name": "output_tokens_per_sec",
                        "value": 520.0 + idx if provenance != "UNAVAILABLE" else None,
                        "unit": "tokens/s",
                        "provenance": provenance,
                    },
                    {
                        "metric_name": "ttft_ms.mean",
                        "value": 38.0 if provenance != "UNAVAILABLE" else None,
                        "unit": "ms",
                        "provenance": provenance,
                    },
                ],
            }
        )
    return {"schema_version": "1.0.0", "runs": runs}


def _experiment_bundle(*, comparable: bool) -> dict[str, Any]:
    runs = []
    for idx in range(3):
        runs.append(
            {
                "run_id": f"BASE_{idx}",
                "configuration": "BASELINE",
                "prompt_tokens_target": 1024,
                "max_tokens": 512,
                "concurrency": 32,
                "gpu_uuid": "GPU-l4-1111",
                "completed": 40,
                "failed": 0,
                "aggregate_throughput_tokens_per_second": 200.0 + idx,
            }
        )
    for idx in range(3):
        runs.append(
            {
                "run_id": f"CAND_{idx}",
                "configuration": "CANDIDATE",
                "prompt_tokens_target": 1024 if comparable else 3055,
                "max_tokens": 512,
                "concurrency": 32,
                "gpu_uuid": "GPU-l4-1111",
                "completed": 40,
                "failed": 0,
                "aggregate_throughput_tokens_per_second": 260.0 + idx,
            }
        )
    return {
        "experiment": "EXP_TEST",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "concurrency": 32,
        "max_tokens": 512,
        "runs": runs,
    }


def test_valid_performance_evidence_manifest_traces_and_comparable_comparison(
    tmp_path: Path,
) -> None:
    ctx, target = _make_perf_context(tmp_path)
    colab_dir = target / "artifacts" / "colab_experiments"
    traces_dir = target / "data" / "traces"

    exp_file = colab_dir / "experiment_results.json"
    exp_file.write_text(
        json.dumps(_experiment_bundle(comparable=True)), encoding="utf-8"
    )
    exp_sha, exp_size = compute_sha256_file(exp_file)
    (colab_dir / "manifest.json").write_text(
        json.dumps(
            {
                "provenance": "MEASURED",
                "files": [
                    {
                        "filename": "experiment_results.json",
                        "size_bytes": exp_size,
                        "sha256": exp_sha,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    (traces_dir / "run_e.json").write_text(
        json.dumps(_valid_trace_archive()), encoding="utf-8"
    )
    (traces_dir / "run_c_ncu.csv").write_text(
        '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
        '"0","decode_kernel","dram__bytes.sum.per_second","Gbyte/s","245.5"\n',
        encoding="utf-8",
    )
    (traces_dir / "run_a.nsys-rep").write_bytes(b"NSYS_HEADER_BYTES")

    before = capture_directory_snapshot(target)
    res = PerformanceValidator().run(ctx)
    after = capture_directory_snapshot(target)

    assert compare_directory_snapshots(before, after).unchanged is True
    assert res.status == ValidationStatus.PASSED
    assert res.provenance == ProvenanceTag.MEASURED
    assert res.details["live_benchmark_executed"] is False
    assert res.details["profiler_evidence"]["kernel_level_evidence_available"] is True
    assert (
        res.details["profiler_evidence"]["cuda_api_overhead_evidence_available"] is True
    )
    bundle = res.details["experiment_bundles"][
        "artifacts/colab_experiments/experiment_results.json"
    ]
    assert bundle["comparison"]["comparable"] is True
    assert bundle["comparison"]["throughput_delta_pct"] == 29.85


def test_missing_evidence_reports_unavailable_without_fabricating(
    tmp_path: Path,
) -> None:
    ctx, _ = _make_perf_context(tmp_path)
    res = PerformanceValidator().run(ctx)

    assert res.status == ValidationStatus.UNAVAILABLE
    assert res.provenance == ProvenanceTag.UNAVAILABLE
    assert res.details["evidence_found"] is False
    assert res.details["live_experiment_requires_explicit_approval"] is True


def test_non_comparable_baseline_candidate_refuses_improvement_claim(
    tmp_path: Path,
) -> None:
    ctx, target = _make_perf_context(tmp_path)
    exp_file = target / "artifacts" / "colab_experiments" / "experiment_results.json"
    exp_file.write_text(
        json.dumps(_experiment_bundle(comparable=False)), encoding="utf-8"
    )

    res = PerformanceValidator().run(ctx)
    assert res.status == ValidationStatus.PASSED
    bundle = res.details["experiment_bundles"][
        "artifacts/colab_experiments/experiment_results.json"
    ]
    assert bundle["comparison"]["comparable"] is False
    assert bundle["comparison"]["throughput_delta_pct"] is None
    assert any("not directly comparable" in w for w in res.warnings)


def test_malformed_json_bad_provenance_insufficient_reps_and_checksum_mismatch(
    tmp_path: Path,
) -> None:
    ctx, target = _make_perf_context(tmp_path)
    colab_dir = target / "artifacts" / "colab_experiments"
    traces_dir = target / "data" / "traces"

    # 1. Manifest checksum mismatch.
    f1 = colab_dir / "data.json"
    f1.write_text('{"ok": true}\n', encoding="utf-8")
    (colab_dir / "manifest.json").write_text(
        json.dumps(
            {
                "provenance": "MEASURED",
                "files": [
                    {
                        "filename": "data.json",
                        "size_bytes": f1.stat().st_size,
                        "sha256": "0" * 64,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # 2. Malformed JSON.
    (traces_dir / "broken.json").write_text("{not json", encoding="utf-8")

    # 3. Insufficient repetitions + missing model metadata + invalid provenance.
    bad_trace = _valid_trace_archive(
        repetitions=2, provenance="INVALID_TAG", include_model=False
    )
    (traces_dir / "bad_trace.json").write_text(json.dumps(bad_trace), encoding="utf-8")

    # 4. Invalid NCU CSV (missing headers + forbidden nvml metric) & empty nsys trace.
    (traces_dir / "bad_ncu.csv").write_text("nvml_memory_util,95\n", encoding="utf-8")
    (traces_dir / "empty.nsys-rep").write_bytes(b"")

    res = PerformanceValidator().run(ctx)

    assert res.status == ValidationStatus.FAILED
    assert any("manifest_sha256_mismatch" in e for e in res.errors)
    assert any("malformed_benchmark_json" in e for e in res.errors)
    assert any("missing_model_name" in e for e in res.errors)
    assert any("invalid_provenance:INVALID_TAG" in e for e in res.errors)
    assert any("insufficient_repetitions" in e for e in res.errors)
    assert any("invalid_ncu_csv_headers" in e for e in res.errors)
    assert any("empty_nsys_trace" in e for e in res.errors)
