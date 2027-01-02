"""Unit tests for scripts/run_real_gpu_optimization_experiment.py safety & control helpers.

NOTE: These are CPU-only unit tests verifying script guardrails and planning logic.
They do NOT constitute real NVIDIA GPU validation.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_real_gpu_optimization_experiment.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("run_real_gpu_opt", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_real_gpu_opt"] = module
    spec.loader.exec_module(module)
    return module


def test_config_hash_is_deterministic_and_order_independent() -> None:
    mod = _load_script_module()
    h1 = mod.canonical_config_hash({"dtype": "float16", "max-num-seqs": 64})
    h2 = mod.canonical_config_hash({"max-num-seqs": 64, "dtype": "float16"})
    h3 = mod.canonical_config_hash({"dtype": "float16", "max-num-seqs": 128})
    assert h1 == h2
    assert h1 != h3


def test_randomized_trial_schedule_enforces_min_reps_and_balance() -> None:
    mod = _load_script_module()
    with pytest.raises(ValueError, match=">= 3"):
        mod.build_randomized_trial_schedule(2, seed=42)

    s1 = mod.build_randomized_trial_schedule(3, seed=42)
    s2 = mod.build_randomized_trial_schedule(3, seed=42)
    assert s1 == s2
    assert len(s1) == 6
    assert sum(1 for item in s1 if item["role"] == "baseline") == 3
    assert sum(1 for item in s1 if item["role"] == "candidate") == 3
    assert [item["trial_order"] for item in s1] == list(range(6))


def test_run_mode_safety_guards_reject_unsafe_invocations() -> None:
    mod = _load_script_module()
    base_args = [
        "run",
        "--baseline-url",
        "http://127.0.0.1:8000",
        "--candidate-url",
        "http://127.0.0.1:8001",
        "--baseline-launch-command",
        "vllm serve m --max-num-seqs 128",
        "--candidate-launch-command",
        "vllm serve m --max-num-seqs 64",
        "--baseline-pid",
        "100",
        "--candidate-pid",
        "200",
        "--model-name",
        "m",
    ]
    with pytest.raises(ValueError, match="separate-servers"):
        mod.validate_run_mode_safety(mod.parse_args(base_args))

    with pytest.raises(ValueError, match="separate server endpoints"):
        mod.validate_run_mode_safety(
            mod.parse_args(
                [
                    *base_args,
                    "--i-confirm-separate-servers",
                    "--confirm-colocation",
                    "--candidate-url",
                    "http://127.0.0.1:8000",
                ]
            )
        )

    with pytest.raises(ValueError, match="confirm-colocation"):
        mod.validate_run_mode_safety(mod.parse_args([*base_args, "--i-confirm-separate-servers"]))

    with pytest.raises(ValueError, match="credentials"):
        mod.validate_run_mode_safety(
            mod.parse_args(
                [
                    *base_args,
                    "--i-confirm-separate-servers",
                    "--confirm-colocation",
                    "--candidate-launch-command",
                    "vllm serve m --api-key sk-secret1234567890",
                ]
            )
        )


def test_plan_mode_against_real_colab_db_is_read_only() -> None:
    db_path = Path(__file__).resolve().parents[1] / "ai_perf_intel.db"
    if not db_path.exists():
        pytest.skip("Runtime Colab DB not present.")
    mod = _load_script_module()
    plan = mod.build_experiment_plan(
        finding_id="83684785-a0dc-40b1-9333-72d280d809e4",
        baseline_config={"dtype": "float16", "max-num-seqs": 128},
        candidate_config_delta={"max-num-seqs": 64},
        repetitions_per_config=3,
        seed=42,
        database_url=f"sqlite:///file:{db_path.as_posix()}?mode=ro&uri=true",
    )
    assert plan["mode"] == "PLAN_ONLY_NO_GPU_EXECUTED"
    assert plan["diff_and_hashes"]["single_dimension_change"] is True
    assert plan["export_artifact"]["applied_status"] == "NOT_APPLIED_EXPORT_ONLY"
    assert plan["export_artifact"]["external_server_restarted"] is False
    assert len(plan["randomized_trial_schedule"]) == 6


def test_plan_mode_runtime_context_separates_historical_from_runtime() -> None:
    db_path = Path(__file__).resolve().parents[1] / "ai_perf_intel.db"
    if not db_path.exists():
        pytest.skip("Runtime Colab DB not present.")
    mod = _load_script_module()
    runtime_ctx = {
        "vllm_version": "0.10.2",
        "gpu_model": "NVIDIA Tesla T4",
        "compute_capability": "7.5",
        "memory_capacity_gb": 14.56,
        "gpu_count": 1,
        "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
        "num_layers": 28,
        "hidden_size": 1536,
        "num_attention_heads": 12,
        "num_kv_heads": 2,
        "intermediate_size": 8960,
        "vocab_size": 151936,
        "tensor_parallel_size": 1,
        "weight_dtype": "float16",
    }

    plan = mod.build_experiment_plan(
        finding_id="83684785-a0dc-40b1-9333-72d280d809e4",
        baseline_config={"dtype": "float16", "max-num-seqs": 128},
        candidate_config_delta={"max-num-seqs": 64},
        repetitions_per_config=3,
        seed=42,
        execution_mode="sequential",
        runtime_context=runtime_ctx,
        database_url=f"sqlite:///file:{db_path.as_posix()}?mode=ro&uri=true",
    )
    assert plan["mode"] == "PLAN_ONLY_NO_GPU_EXECUTED"
    assert plan["historical_benchmark_context"]["vllm_version"] == "0.34.0"
    assert plan["historical_benchmark_context"]["launch_command_available"] is False
    assert plan["runtime_context"]["vllm_version"] == "0.10.2"
    assert plan["baseline_compatibility"]["vllm_version_checked"] == "0.10.2"
    assert plan["candidate_compatibility"]["vllm_version_checked"] == "0.10.2"
    assert plan["runtime_validation_status"] == "COMPATIBLE"
    assert plan["baseline_definition_status"] == "NEWLY_DEFINED_EXPERIMENTAL_BASELINE"
    assert plan["export_artifact"]["rollback_command"] is None
    assert plan["export_artifact"]["external_server_restarted"] is False
    assert plan["export_artifact"]["candidate_launch_command"] is not None
    assert "--max-num-seqs 64" in plan["export_artifact"]["candidate_launch_command"]

    # Blocking BF16 on T4 withholds candidate launch command.
    plan_bf16 = mod.build_experiment_plan(
        finding_id="83684785-a0dc-40b1-9333-72d280d809e4",
        baseline_config={"dtype": "bfloat16", "max-num-seqs": 128},
        candidate_config_delta={"max-num-seqs": 64},
        runtime_context=runtime_ctx,
        database_url=f"sqlite:///file:{db_path.as_posix()}?mode=ro&uri=true",
    )
    assert plan_bf16["runtime_validation_status"] == "BLOCKED"
    assert plan_bf16["export_artifact"]["candidate_launch_command"] is None

    # Incomplete runtime context stays UNVERIFIED and withholds launch command.
    plan_unver = mod.build_experiment_plan(
        finding_id="83684785-a0dc-40b1-9333-72d280d809e4",
        baseline_config={"dtype": "float16", "max-num-seqs": 128},
        candidate_config_delta={"max-num-seqs": 64},
        runtime_context={"vllm_version": "0.10.2"},
        database_url=f"sqlite:///file:{db_path.as_posix()}?mode=ro&uri=true",
    )
    assert plan_unver["runtime_validation_status"] == "UNVERIFIED"
    assert plan_unver["export_artifact"]["candidate_launch_command"] is None


def test_cli_run_f_argument_and_inline_json_validation(tmp_path: Path) -> None:
    import json

    mod = _load_script_module()
    # --runtime-context-json expects inline JSON, NOT a file path.
    parsed_plan = mod.parse_args(
        [
            "plan",
            "--finding-id",
            "f-123",
            "--candidate-delta-json",
            '{"max-num-seqs":64}',
            "--runtime-context-json",
            '{"vllm_version":"0.7.3","gpu_model":"NVIDIA L4"}',
        ]
    )
    ctx = json.loads(parsed_plan.runtime_context_json)
    assert ctx["vllm_version"] == "0.7.3"
    with pytest.raises(json.JSONDecodeError):
        json.loads("/tmp/aipi_l4_meta/runtime_context.json")

    # Sequential mode requires isolated --database-url and distinct --candidate-url.
    seq_args = mod.parse_args(
        [
            "run",
            "--execution-mode",
            "sequential",
            "--baseline-url",
            "http://127.0.0.1:8000",
            "--candidate-url",
            "http://127.0.0.1:8001",
            "--baseline-launch-command",
            "vllm serve m --max-num-seqs 128",
            "--candidate-launch-command",
            "vllm serve m --max-num-seqs 64",
            "--model-name",
            "m",
            "--confirm-colocation",
            "--i-confirm-managed-lifecycle",
        ]
    )
    with pytest.raises(ValueError, match="database-url"):
        mod.validate_run_mode_safety(seq_args)

    with pytest.raises(ValueError, match="distinct"):
        mod.execute_sequential_experiment(
            baseline_launch_command="vllm serve m --max-num-seqs 128",
            candidate_launch_command="vllm serve m --max-num-seqs 64",
            baseline_url="http://127.0.0.1:8000",
            candidate_url="http://127.0.0.1:8000",
            model_name="m",
            database_url=f"sqlite:///{(tmp_path / 'iso.db').as_posix()}",
        )


def test_benchmark_run_id_is_deterministic_unique_and_within_limit() -> None:
    mod = _load_script_module()

    experiment_id = "REAL_GPU_SEQ_20261230T053458Z_631757"

    baseline_r1 = mod.make_benchmark_run_id(experiment_id, "baseline", 1)
    baseline_r1_repeat = mod.make_benchmark_run_id(experiment_id, "baseline", 1)
    baseline_r2 = mod.make_benchmark_run_id(experiment_id, "baseline", 2)
    candidate_r1 = mod.make_benchmark_run_id(experiment_id, "candidate", 1)

    assert baseline_r1 == baseline_r1_repeat
    assert baseline_r1 != baseline_r2
    assert baseline_r1 != candidate_r1

    ids = [baseline_r1, baseline_r2, candidate_r1]
    assert all(len(run_id) == 36 for run_id in ids)
    assert len(set(ids)) == len(ids)
