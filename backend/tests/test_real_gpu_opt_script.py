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


def test_vllm_executor_streams_latency_metrics_into_comparison(tmp_path: Path) -> None:
    """Prove _make_vllm_executor -> BenchmarkRunner -> compare_benchmark_runs keeps latencies.

    Regression guard for the 2027-01-02 L4 Run F finding: streaming TTFT/TPOT/E2E were
    already captured by VLLMAdapter._execute_single_request(), and only disappeared when
    an older pre-Prompt-07.9 comparison.py ran on the Google Drive backup.
    """
    import json
    from collections.abc import Iterator

    import httpx
    from sqlalchemy.orm import Session

    from app.core.enums import CacheControlPolicy, ExecutionMode, ProvenanceTag
    from app.data.database import create_db_engine
    from app.data.models import Base, HardwareProfile, ModelSpec, Workload
    from app.experimentation.comparison import compare_benchmark_runs
    from app.measurement import BenchmarkRunConfig, BenchmarkRunner, VLLMAdapter

    class _SSEStream(httpx.SyncByteStream):
        def __init__(self, lines: list[str]) -> None:
            self._lines = lines

        def __iter__(self) -> Iterator[bytes]:
            for ln in self._lines:
                yield ln.encode("utf-8")

    observed_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            observed_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                stream=_SSEStream(
                    [
                        'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n',
                        'data: {"choices":[{"delta":{"content":"world"}}]}\n\n',
                        (
                            'data: {"choices":[],"usage":{"prompt_tokens":16,'
                            '"completion_tokens":4}}\n\n'
                        ),
                        "data: [DONE]\n\n",
                    ]
                ),
            )
        return httpx.Response(404)

    mod = _load_script_module()
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'stream_cmp.db').as_posix()}")
    Base.metadata.create_all(engine)

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        Session(engine) as session,
    ):
        adapter = VLLMAdapter("http://127.0.0.1:8000", client=client)
        ms = ModelSpec(id="ms-1", model_name="m-stream")
        hw = HardwareProfile(id="hw-1", gpu_model="MockGPU", gpu_uuid="GPU-MOCK-1")
        wl = Workload(
            id="wl-1",
            workload_name="stream-wl",
            workload_type="closed_loop",
            prompt_length=16,
            output_length=4,
            concurrency=1,
        )
        session.add_all([ms, hw, wl])
        session.commit()

        base_ids: list[str] = []
        cand_ids: list[str] = []
        for role, bucket in (("baseline", base_ids), ("candidate", cand_ids)):
            for rep_idx in range(3):
                run_id = mod.make_benchmark_run_id("EXP_STREAM_TEST", role, rep_idx)
                runner = BenchmarkRunner(
                    mod._make_vllm_executor(
                        adapter,
                        benchmark_id=run_id,
                        model_name="m-stream",
                        measured_requests=2,
                        warmup_requests=0,
                        concurrency=1,
                        seed=42,
                    ),
                    db_session=session,
                    source_name="test_stream_runner",
                )
                cfg = BenchmarkRunConfig(
                    workload_id=wl.id,
                    model_spec_id=ms.id,
                    hardware_profile_id=hw.id,
                    execution_mode=ExecutionMode.CLOSED_LOOP,
                    prompt_length=16,
                    output_length=4,
                    concurrency=1,
                    request_count=2,
                    warmup_request_count=0,
                    seed=42 + rep_idx,
                    cache_control=CacheControlPolicy.UNIQUE_PREFIXES,
                    repetition_group_id=f"EXP_STREAM_TEST_{role.upper()}",
                    repetition_index=rep_idx,
                    provenance=ProvenanceTag.MEASURED,
                )
                runner.run(cfg, benchmark_id=run_id)
                bucket.append(run_id)

        cmp_res = compare_benchmark_runs(
            session,
            baseline_run_ids=base_ids,
            candidate_run_ids=cand_ids,
        )

    assert observed_payloads
    assert all(p.get("stream") is True for p in observed_payloads)
    assert all(p.get("stream_options") == {"include_usage": True} for p in observed_payloads)

    for key in (
        "ttft_ms",
        "tpot_ms",
        "e2e_latency_mean_s",
        "e2e_latency_p50_s",
        "e2e_latency_p95_s",
        "e2e_latency_p99_s",
        "requests_per_sec",
        "output_tokens_per_sec",
        "error_rate",
    ):
        metric = cmp_res["metrics"][key]
        assert metric["provenance"] == "MEASURED", key
        assert metric["baseline_mean"] is not None, key
        assert metric["candidate_mean"] is not None, key
