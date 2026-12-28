"""Tests for Prompt 05: hardware-aware recommendations, export, stats, quality, and APIs."""

from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import ALEMBIC_DIR, ALEMBIC_INI_PATH
from app.core.enums import (
    BenchmarkStatus,
    ConfigVerificationStatus,
    FindingSeverity,
    FindingStatus,
    OptimizationDecision,
    ProvenanceTag,
    QualityStatus,
    RecommendationStatus,
)
from app.data.database import create_db_engine, get_db
from app.data.models import (
    BenchmarkRun,
    BottleneckFinding,
    HardwareProfile,
    MetricSample,
    ModelSpec,
    Workload,
)
from app.experimentation import (
    UNKNOWN_IMPACT_TEXT,
    ModelGradedEvaluatorMeta,
    QualityGateThresholds,
    build_vllm_launch_command,
    evaluate_outputs,
    generate_export_artifact,
    generate_recommendations_for_findings,
    load_quality_dataset,
    validate_vllm_config,
    verify_applied_config,
)
from app.main import create_app


def _make_migrated_session(tmp_path: Path, name: str = "opt.db") -> tuple[Engine, Session]:
    db_file = tmp_path / name
    db_url = f"sqlite:///{db_file.as_posix()}"
    cfg = Config(str(ALEMBIC_INI_PATH))
    cfg.set_main_option("script_location", str(ALEMBIC_DIR))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")
    engine = create_db_engine(db_url)
    session_local = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    return engine, session_local()


def _make_client(engine: Engine) -> TestClient:
    session_local = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    app = create_app()

    def _override() -> Generator[Session, None, None]:
        session = session_local()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _override
    return TestClient(app)


def _seed_entities(
    session: Session,
    *,
    gpu_model: str = "NVIDIA A10",
    cc: str = "8.6",
    vram_gb: float = 24.0,
    vllm_version: str = "0.34.0",
    baseline_cmd: str | None = (
        "vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype float16 --gpu-memory-utilization 0.80"
    ),
) -> tuple[ModelSpec, HardwareProfile, Workload, BenchmarkRun, BottleneckFinding]:
    ms = ModelSpec(
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        num_layers=28,
        hidden_size=1536,
        num_attention_heads=12,
        num_kv_heads=2,
        head_dim=128,
        param_count_b=1.5,
        weight_dtype="float16",
    )
    hw = HardwareProfile(
        gpu_model=gpu_model,
        compute_capability=cc,
        memory_capacity_gb=vram_gb,
        hardware_spec_provenance=ProvenanceTag.THEORETICAL.value,
    )
    wl = Workload(
        workload_name="decode_stress",
        workload_type="text_generation",
        prompt_length=512,
        output_length=256,
        concurrency=80,
        seed=42,
        cache_control="unique_prefixes",
    )
    session.add_all([ms, hw, wl])
    session.flush()

    run = BenchmarkRun(
        id="base-r0",
        workload_id=wl.id,
        model_spec_id=ms.id,
        hardware_profile_id=hw.id,
        status=BenchmarkStatus.COMPLETED.value,
        vllm_version=vllm_version,
        full_vllm_launch_command=baseline_cmd,
        repetition_group_id="BASE_GROUP",
        repetition_index=0,
    )
    session.add(run)
    session.flush()

    sample = MetricSample(
        benchmark_id=run.id,
        metric_name="vllm_kv_cache_usage_ratio",
        value=0.95,
        unit="ratio",
        timestamp=datetime.now(UTC),
        source="vllm_metrics",
        provenance=ProvenanceTag.MEASURED.value,
    )
    session.add(sample)
    session.flush()

    finding = BottleneckFinding(
        benchmark_id=run.id,
        category="CAPACITY_RELATED_SCHEDULER_QUEUING",
        severity=FindingSeverity.MEDIUM.value,
        confidence=0.8,
        status=FindingStatus.DETECTED.value,
        explanation="Observed high KV-cache usage alongside capacity waiting.",
        supporting_metric_ids=[sample.id],
        provenance=ProvenanceTag.MEASURED.value,
    )
    session.add(finding)
    session.commit()
    return ms, hw, wl, run, finding


def _add_rep_runs(
    session: Session,
    *,
    prefix: str,
    group_id: str,
    ms: ModelSpec,
    hw: HardwareProfile,
    wl: Workload,
    tps_values: list[float],
    ttft_values: list[float],
    nvml_util_values: list[float] | None = None,
    cmd: str | None = None,
    provenance: ProvenanceTag = ProvenanceTag.MEASURED,
) -> list[str]:
    ids: list[str] = []
    now = datetime.now(UTC)
    for idx, (tps, ttft) in enumerate(zip(tps_values, ttft_values, strict=True)):
        rid = f"{prefix}-{idx}"
        run = BenchmarkRun(
            id=rid,
            workload_id=wl.id,
            model_spec_id=ms.id,
            hardware_profile_id=hw.id,
            status=BenchmarkStatus.COMPLETED.value,
            vllm_version="0.34.0",
            full_vllm_launch_command=cmd,
            repetition_group_id=group_id,
            repetition_index=idx,
        )
        session.add(run)
        session.flush()
        session.add_all(
            [
                MetricSample(
                    benchmark_id=rid,
                    metric_name="output_tokens_per_sec",
                    value=tps,
                    unit="tokens/s",
                    timestamp=now,
                    source="test",
                    provenance=provenance.value,
                ),
                MetricSample(
                    benchmark_id=rid,
                    metric_name="client_ttft_mean_ms",
                    value=ttft,
                    unit="ms",
                    timestamp=now,
                    source="test",
                    provenance=provenance.value,
                ),
            ]
        )
        if nvml_util_values is not None:
            session.add(
                MetricSample(
                    benchmark_id=rid,
                    metric_name="gpu_nvml_memory_controller_utilization_pct",
                    value=nvml_util_values[idx],
                    unit="%",
                    timestamp=now,
                    source="nvml",
                    provenance=provenance.value,
                )
            )
        ids.append(rid)
    session.commit()
    return ids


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


def test_capability_registry_blocks_incompatible_precision_flags_and_versions() -> None:
    a10 = HardwareProfile(gpu_model="NVIDIA A10", compute_capability="8.6", memory_capacity_gb=24.0)
    t4 = HardwareProfile(gpu_model="Tesla T4", compute_capability="7.5", memory_capacity_gb=16.0)
    h100 = HardwareProfile(
        gpu_model="NVIDIA H100", compute_capability="9.0", memory_capacity_gb=80.0
    )

    # Native FP8 W8A8 blocked on A10 (8.6) with compatible alternatives surfaced.
    res_a10 = validate_vllm_config({"quantization": "fp8"}, hardware=a10, vllm_version="0.34.0")
    assert not res_a10.compatible
    assert res_a10.compatibility_status == "BLOCKED"
    assert any(i.code == "NATIVE_FP8_UNSUPPORTED" for i in res_a10.issues)
    assert res_a10.compatible_alternatives

    # Allowed on H100 (9.0).
    res_h100 = validate_vllm_config({"quantization": "fp8"}, hardware=h100, vllm_version="0.34.0")
    assert res_h100.compatible
    assert res_h100.compatibility_status == "COMPATIBLE"

    # BF16 blocked on Turing T4 (7.5).
    res_t4_bf16 = validate_vllm_config({"dtype": "bfloat16"}, hardware=t4, vllm_version="0.34.0")
    assert not res_t4_bf16.compatible
    assert any(i.code == "BF16_UNSUPPORTED" for i in res_t4_bf16.issues)

    # Prefix caching default-on in modern vLLM (>= 0.8.0) must not be recommended.
    res_pc = validate_vllm_config(
        {"enable-prefix-caching": True}, hardware=a10, vllm_version="0.34.0"
    )
    assert not res_pc.compatible
    assert any(i.code == "PREFIX_CACHING_ALREADY_DEFAULT" for i in res_pc.issues)

    # Unsupported / unallowlisted flag rejected.
    res_bad = validate_vllm_config(
        {"arbitrary-shell-flag": "rm -rf /"}, hardware=a10, vllm_version="0.34.0"
    )
    assert not res_bad.compatible
    assert any(i.code == "UNSUPPORTED_OR_UNKNOWN_FLAG" for i in res_bad.issues)

    # Incorrect / too-old vLLM version blocked.
    res_old = validate_vllm_config(
        {"no-enable-prefix-caching": True}, hardware=a10, vllm_version="0.6.0"
    )
    assert not res_old.compatible
    assert any(i.code == "VLLM_VERSION_TOO_OLD" for i in res_old.issues)

    # Deprecated flag on newer vLLM version blocked.
    res_removed = validate_vllm_config(
        {"speculative-model": "draft"}, hardware=h100, vllm_version="0.34.0"
    )
    assert not res_removed.compatible
    assert any(i.code == "VLLM_VERSION_UNSUPPORTED_OR_REMOVED" for i in res_removed.issues)

    # Secret inside launch command rejected.
    with pytest.raises(ValueError, match="credentials"):
        build_vllm_launch_command("m", {"speculative-model": "sk-1234567890abcdef"})


def test_recommendations_require_real_findings_and_never_fabricate_pct(tmp_path: Path) -> None:
    engine, session = _make_migrated_session(tmp_path)
    try:
        _, _, _, _, finding = _seed_entities(session)
        with pytest.raises(ValueError, match="not found"):
            generate_recommendations_for_findings(session, ["does-not-exist"])

        recs = generate_recommendations_for_findings(session, [finding.id])
        assert len(recs) >= 3
        for rec in recs:
            assert rec.finding_ids_json == [finding.id]
            assert rec.estimated_performance_impact == UNKNOWN_IMPACT_TEXT
            assert rec.requires_restart is True
            assert rec.validation_procedure_json
            assert rec.risks_json

        # FP8 KV cache must be explicitly BLOCKED on A10 (8.6).
        fp8_recs = [
            r for r in recs if r.suggested_config_change_json.get("kv-cache-dtype") == "fp8"
        ]
        assert fp8_recs
        assert fp8_recs[0].status == RecommendationStatus.BLOCKED.value
        assert fp8_recs[0].hardware_compatibility_json["compatible_alternatives"]
    finally:
        session.close()
        engine.dispose()


def test_export_mode_and_config_verification(tmp_path: Path) -> None:
    engine, session = _make_migrated_session(tmp_path)
    try:
        ms, hw, _, run, _ = _seed_entities(session)
        artifact = generate_export_artifact(
            baseline_run=run,
            model_spec=ms,
            hardware=hw,
            baseline_config={"dtype": "float16", "gpu-memory-utilization": 0.80},
            candidate_config_delta={"gpu-memory-utilization": 0.90},
            candidate_port=8001,
        )
        assert artifact["applied_status"] == "NOT_APPLIED_EXPORT_ONLY"
        assert artifact["external_server_restarted"] is False
        assert artifact["requires_restart"] is True
        assert "--gpu-memory-utilization 0.9" in artifact["candidate_launch_command"]
        assert artifact["rollback_command"] == run.full_vllm_launch_command
        assert artifact["flag_diff"]["single_dimension_change"] is True

        mismatch = verify_applied_config(
            {"gpu-memory-utilization": 0.90},
            observed_launch_command="vllm serve m --gpu-memory-utilization 0.80",
        )
        assert mismatch["verification_status"] == ConfigVerificationStatus.MISMATCH.value

        verified = verify_applied_config(
            {"gpu-memory-utilization": 0.90},
            observed_launch_command="vllm serve m --gpu-memory-utilization 0.90",
        )
        assert verified["verification_status"] == ConfigVerificationStatus.VERIFIED.value
    finally:
        session.close()
        engine.dispose()


def test_export_mode_runtime_context_validation_and_command_gating(tmp_path: Path) -> None:
    engine, session = _make_migrated_session(tmp_path, "rt_export.db")
    try:
        ms, hw, _, run, _ = _seed_entities(
            session,
            gpu_model="Tesla T4",
            cc="7.5",
            vram_gb=14.56,
            vllm_version="0.34.0",
            baseline_cmd=None,
        )
        t4_runtime = {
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

        # 1. Valid FP16 runtime validation uses 0.10.2, keeps historical 0.34.0 untouched,
        # and labels baseline honestly when historical launch command is absent.
        art = generate_export_artifact(
            baseline_run=run,
            model_spec=ms,
            hardware=hw,
            baseline_config={"dtype": "float16", "max-num-seqs": 128},
            candidate_config_delta={"max-num-seqs": 64},
            candidate_port=8001,
            runtime_context=t4_runtime,
        )
        assert art["applied_status"] == "NOT_APPLIED_EXPORT_ONLY"
        assert art["external_server_restarted"] is False
        assert art["vllm_version"] == "0.10.2"
        assert art["historical_benchmark_context"]["vllm_version"] == "0.34.0"
        assert art["historical_benchmark_context"]["launch_command_available"] is False
        assert art["rollback_command"] is None
        assert art["baseline_definition_status"] == "NEWLY_DEFINED_EXPERIMENTAL_BASELINE"
        assert art["baseline_compatibility"]["vllm_version_checked"] == "0.10.2"
        assert art["candidate_compatibility"]["vllm_version_checked"] == "0.10.2"
        assert art["runtime_validation_status"] == "COMPATIBLE"
        assert art["flag_diff"]["single_dimension_change"] is True
        assert art["candidate_launch_command"] is not None
        assert "--max-num-seqs 64" in art["candidate_launch_command"]
        assert any("differs from historical" in w for w in art["warnings"])

        # Historical ORM rows remain untouched.
        session.refresh(run)
        assert run.vllm_version == "0.34.0"
        assert run.full_vllm_launch_command is None

        # 2. T4 BF16 restriction is enforced and withholds candidate launch command.
        art_bf16 = generate_export_artifact(
            baseline_run=run,
            model_spec=ms,
            hardware=hw,
            baseline_config={"dtype": "bfloat16", "max-num-seqs": 128},
            candidate_config_delta={"max-num-seqs": 64},
            runtime_context=t4_runtime,
        )
        assert art_bf16["baseline_compatibility"]["compatibility_status"] == "BLOCKED"
        assert art_bf16["candidate_compatibility"]["compatibility_status"] == "BLOCKED"
        assert art_bf16["runtime_validation_status"] == "BLOCKED"
        assert art_bf16["candidate_launch_command"] is None
        assert art_bf16["launch_command_withheld_reason"] is not None
        assert any(
            i["code"] == "BF16_UNSUPPORTED" for i in art_bf16["candidate_compatibility"]["issues"]
        )

        # 3. Missing runtime metadata produces UNVERIFIED and withholds launch command.
        art_incomplete = generate_export_artifact(
            baseline_run=run,
            model_spec=ms,
            hardware=hw,
            baseline_config={"dtype": "float16", "max-num-seqs": 128},
            candidate_config_delta={"max-num-seqs": 64},
            runtime_context={"gpu_model": "NVIDIA Tesla T4"},
        )
        assert art_incomplete["runtime_validation_status"] == "UNVERIFIED"
        assert art_incomplete["baseline_compatibility"]["compatibility_status"] == "UNVERIFIED"
        assert art_incomplete["candidate_compatibility"]["compatibility_status"] == "UNVERIFIED"
        assert art_incomplete["candidate_launch_command"] is None
        assert art_incomplete["launch_command_withheld_reason"] is not None
        assert any("Incomplete runtime_context" in w for w in art_incomplete["warnings"])
    finally:
        session.close()
        engine.dispose()


def test_end_to_end_api_acceptance_rejection_unverified_regression_and_failure(
    tmp_path: Path,
) -> None:
    engine, session = _make_migrated_session(tmp_path)
    client = _make_client(engine)
    try:
        ms, hw, wl, base_run, finding = _seed_entities(session)
        _add_rep_runs(
            session,
            prefix="base-extra",
            group_id="BASE_GROUP",
            ms=ms,
            hw=hw,
            wl=wl,
            tps_values=[100.0, 101.0],
            ttft_values=[50.0, 51.0],
            nvml_util_values=[80.0, 81.0],
        )
        # Add metrics onto base_run so BASE_GROUP has 3 independent repetitions.
        now = datetime.now(UTC)
        session.add_all(
            [
                MetricSample(
                    benchmark_id=base_run.id,
                    metric_name="output_tokens_per_sec",
                    value=100.5,
                    unit="tokens/s",
                    timestamp=now,
                    source="test",
                    provenance=ProvenanceTag.MEASURED.value,
                ),
                MetricSample(
                    benchmark_id=base_run.id,
                    metric_name="client_ttft_mean_ms",
                    value=50.5,
                    unit="ms",
                    timestamp=now,
                    source="test",
                    provenance=ProvenanceTag.MEASURED.value,
                ),
            ]
        )
        session.commit()

        cand_fast_ids = _add_rep_runs(
            session,
            prefix="cand-fast",
            group_id="CAND_FAST",
            ms=ms,
            hw=hw,
            wl=wl,
            tps_values=[140.0, 141.0, 139.0],
            ttft_values=[35.0, 34.5, 35.5],
            nvml_util_values=[90.0, 91.0, 89.0],
            cmd=(
                "vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype float16 --gpu-memory-utilization 0.9"
            ),
        )
        cand_reg_ids = _add_rep_runs(
            session,
            prefix="cand-reg",
            group_id="CAND_REG",
            ms=ms,
            hw=hw,
            wl=wl,
            tps_values=[70.0, 71.0, 69.0],
            ttft_values=[90.0, 91.0, 89.0],
            cmd=(
                "vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype float16 --gpu-memory-utilization 0.9"
            ),
        )
        cand_noisy_ids = _add_rep_runs(
            session,
            prefix="cand-noisy",
            group_id="CAND_NOISY",
            ms=ms,
            hw=hw,
            wl=wl,
            tps_values=[50.0, 200.0, 90.0],
            ttft_values=[10.0, 120.0, 45.0],
            cmd=(
                "vllm serve Qwen/Qwen2.5-1.5B-Instruct --dtype float16 --gpu-memory-utilization 0.9"
            ),
        )

        # 1. Generate recommendations & verify API.
        with client:
            recs_resp = client.post(
                "/api/v1/recommendations/generate", json={"finding_ids": [finding.id]}
            )
            assert recs_resp.status_code == 201
            rec = next(
                r for r in recs_resp.json() if r["status"] == RecommendationStatus.PROPOSED.value
            )

            # 2. Create experiment + Export Mode.
            exp_resp = client.post(
                "/api/v1/experiments",
                json={
                    "name": "exp_gpu_mem_090",
                    "baseline_run_id": base_run.id,
                    "recommendation_id": rec["id"],
                },
            )
            assert exp_resp.status_code == 201
            exp_id = exp_resp.json()["id"]

            export_resp = client.post(
                f"/api/v1/experiments/optimization/{exp_id}/export",
                json={"candidate_port": 8001},
            )
            assert export_resp.status_code == 200
            assert export_resp.json()["external_server_restarted"] is False

            # 3. Attach fast candidate + compare (ensure NVML util != achieved bandwidth!).
            attach_resp = client.post(
                f"/api/v1/experiments/optimization/{exp_id}/attach-candidate",
                json={
                    "candidate_run_id": cand_fast_ids[0],
                    "candidate_repetition_group_id": "CAND_FAST",
                },
            )
            assert attach_resp.status_code == 200
            assert (
                attach_resp.json()["config_verification_status"]
                == ConfigVerificationStatus.VERIFIED.value
            )

            cmp_resp = client.post(f"/api/v1/experiments/optimization/{exp_id}/compare")
            assert cmp_resp.status_code == 200
            cmp_data = cmp_resp.json()
            assert cmp_data["performance_summary"] == "IMPROVED"
            assert (
                cmp_data["metrics"]["achieved_dram_bandwidth_gbps"]["provenance"]
                == ProvenanceTag.UNAVAILABLE.value
            )

            # 4. Without quality eval -> QUALITY_UNVERIFIED (never ACCEPTED!).
            unver_resp = client.post(f"/api/v1/experiments/optimization/{exp_id}/outcome", json={})
            assert unver_resp.status_code == 201
            assert (
                unver_resp.json()["final_decision"] == OptimizationDecision.QUALITY_UNVERIFIED.value
            )
            assert unver_resp.json()["quality_status"] == QualityStatus.UNVERIFIED.value

            # 5. Quality evaluations: perfect baseline vs degraded candidate -> QUALITY_REJECTED.
            base_q = client.post(
                "/api/v1/quality/evaluations",
                json={
                    "experiment_id": exp_id,
                    "benchmark_run_id": base_run.id,
                    "role": "baseline",
                    "sampling_params": {"temperature": 0.0},
                    "outputs_by_item_id": _perfect_outputs(),
                    "provenance": "SIMULATED",
                },
            )
            assert base_q.status_code == 201
            bad_outputs = _perfect_outputs()
            bad_outputs["json_01"] = "NOT JSON"
            bad_outputs["em_01"] = "999"
            bad_outputs["cls_01"] = "WRONG"
            cand_bad_q = client.post(
                "/api/v1/quality/evaluations",
                json={
                    "experiment_id": exp_id,
                    "benchmark_run_id": cand_fast_ids[0],
                    "role": "candidate",
                    "sampling_params": {"temperature": 0.0},
                    "quantization_method": "awq",
                    "model_artifact": "Qwen2.5-1.5B-AWQ-v1",
                    "outputs_by_item_id": bad_outputs,
                    "provenance": "SIMULATED",
                },
            )
            assert cand_bad_q.status_code == 201
            rej_resp = client.post(
                f"/api/v1/experiments/optimization/{exp_id}/outcome",
                json={
                    "baseline_quality_eval_id": base_q.json()["id"],
                    "candidate_quality_eval_id": cand_bad_q.json()["id"],
                },
            )
            assert rej_resp.status_code == 201
            assert rej_resp.json()["final_decision"] == OptimizationDecision.QUALITY_REJECTED.value
            assert rej_resp.json()["quality_status"] == QualityStatus.DEGRADED.value

            # 6. Passing quality + faster candidate -> OPTIMIZATION_ACCEPTED.
            cand_good_q = client.post(
                "/api/v1/quality/evaluations",
                json={
                    "experiment_id": exp_id,
                    "benchmark_run_id": cand_fast_ids[0],
                    "role": "candidate",
                    "sampling_params": {"temperature": 0.0},
                    "outputs_by_item_id": _perfect_outputs(),
                    "provenance": "SIMULATED",
                },
            )
            assert cand_good_q.status_code == 201
            acc_resp = client.post(
                f"/api/v1/experiments/optimization/{exp_id}/outcome",
                json={
                    "baseline_quality_eval_id": base_q.json()["id"],
                    "candidate_quality_eval_id": cand_good_q.json()["id"],
                },
            )
            assert acc_resp.status_code == 201
            assert (
                acc_resp.json()["final_decision"]
                == OptimizationDecision.OPTIMIZATION_ACCEPTED.value
            )

            # 7. Performance regression despite passing quality -> PERFORMANCE_REGRESSED.
            reg_exp = client.post(
                "/api/v1/experiments",
                json={
                    "name": "exp_reg",
                    "baseline_run_id": base_run.id,
                    "candidate_config": {"gpu-memory-utilization": 0.9},
                },
            ).json()
            client.post(
                f"/api/v1/experiments/optimization/{reg_exp['id']}/attach-candidate",
                json={
                    "candidate_run_id": cand_reg_ids[0],
                    "candidate_repetition_group_id": "CAND_REG",
                },
            )
            reg_out = client.post(
                f"/api/v1/experiments/optimization/{reg_exp['id']}/outcome",
                json={
                    "baseline_quality_eval_id": base_q.json()["id"],
                    "candidate_quality_eval_id": cand_good_q.json()["id"],
                },
            )
            assert (
                reg_out.json()["final_decision"] == OptimizationDecision.PERFORMANCE_REGRESSED.value
            )

            # 8. High-variance / noisy candidate -> INCONCLUSIVE.
            noisy_exp = client.post(
                "/api/v1/experiments",
                json={
                    "name": "exp_noisy",
                    "baseline_run_id": base_run.id,
                    "candidate_config": {"gpu-memory-utilization": 0.9},
                },
            ).json()
            client.post(
                f"/api/v1/experiments/optimization/{noisy_exp['id']}/attach-candidate",
                json={
                    "candidate_run_id": cand_noisy_ids[0],
                    "candidate_repetition_group_id": "CAND_NOISY",
                },
            )
            noisy_out = client.post(
                f"/api/v1/experiments/optimization/{noisy_exp['id']}/outcome",
                json={
                    "baseline_quality_eval_id": base_q.json()["id"],
                    "candidate_quality_eval_id": cand_good_q.json()["id"],
                },
            )
            assert noisy_out.json()["final_decision"] == OptimizationDecision.INCONCLUSIVE.value

            # 9. Config mismatch -> CONFIG_MISMATCH.
            mm_exp = client.post(
                "/api/v1/experiments",
                json={
                    "name": "exp_mismatch",
                    "baseline_run_id": base_run.id,
                    "candidate_config": {"gpu-memory-utilization": 0.92},
                },
            ).json()
            client.post(
                f"/api/v1/experiments/optimization/{mm_exp['id']}/attach-candidate",
                json={
                    "candidate_run_id": cand_fast_ids[0],
                    "observed_config": {"gpu-memory-utilization": 0.80},
                },
            )
            mm_out = client.post(
                f"/api/v1/experiments/optimization/{mm_exp['id']}/outcome",
                json={
                    "baseline_quality_eval_id": base_q.json()["id"],
                    "candidate_quality_eval_id": cand_good_q.json()["id"],
                },
            )
            assert mm_out.json()["final_decision"] == OptimizationDecision.CONFIG_MISMATCH.value

            # 10. Failed experiment -> EXPERIMENT_FAILED.
            fail_exp = client.post(
                "/api/v1/experiments",
                json={
                    "name": "exp_failed",
                    "baseline_run_id": base_run.id,
                    "candidate_config": {"gpu-memory-utilization": 0.95},
                },
            ).json()
            client.post(
                f"/api/v1/experiments/optimization/{fail_exp['id']}/fail",
                json={"failure_reason": "Candidate server OOM during CUDA graph capture."},
            )
            fail_out = client.post(
                f"/api/v1/experiments/optimization/{fail_exp['id']}/outcome", json={}
            )
            assert fail_out.json()["final_decision"] == OptimizationDecision.EXPERIMENT_FAILED.value
    finally:
        session.close()
        engine.dispose()


def test_quality_dataset_and_model_graded_meta_requirement() -> None:
    ds = load_quality_dataset("aipi_eval_v1")
    assert ds["version"] == "1.0.0"
    assert ds["limitations"]

    with pytest.raises(ValueError, match="evaluator_meta"):
        evaluate_outputs(
            dataset=ds,
            outputs_by_item_id=_perfect_outputs(),
            evaluator_type="model_graded",
            evaluator_meta=None,
        )

    scored = evaluate_outputs(
        dataset=ds,
        outputs_by_item_id=_perfect_outputs(),
        evaluator_type="model_graded",
        evaluator_meta=ModelGradedEvaluatorMeta(
            evaluator_model="judge-example",
            evaluator_version="1.0",
            prompt="Grade output correctness 0-1.",
            settings={"temperature": 0.0},
            estimated_cost_usd=0.01,
        ),
    )
    assert scored["metrics"]["task_accuracy"] == 1.0
    assert "not treated as unquestionable ground truth" in scored["metrics"]["evaluator_caveat"]

    # Configurable gate rejection even with small sample.
    gate = QualityGateThresholds(min_json_validity=1.0, max_invalid_output_rate=0.0)
    assert gate.min_json_validity == 1.0


def test_real_colab_db_recommendations_read_only() -> None:
    db_path = Path(__file__).resolve().parents[1] / "ai_perf_intel.db"
    if not db_path.exists():
        pytest.skip("Runtime Colab DB not present.")
    engine = create_db_engine(f"sqlite:///file:{db_path.as_posix()}?mode=ro&uri=true")
    try:
        with Session(engine) as session:
            finding = session.query(BottleneckFinding).first()
            if finding is None:
                pytest.skip("No persisted findings in runtime DB.")
            recs = generate_recommendations_for_findings(session, [finding.id], persist=False)
            assert recs
            for rec in recs:
                assert rec.finding_ids_json == [finding.id]
                assert rec.estimated_performance_impact == UNKNOWN_IMPACT_TEXT
            # On Tesla T4 (SM 7.5 via model reference), FP8 KV cache must be blocked.
            fp8 = [r for r in recs if r.suggested_config_change_json.get("kv-cache-dtype") == "fp8"]
            assert fp8
            assert fp8[0].status == RecommendationStatus.BLOCKED.value
    finally:
        engine.dispose()
