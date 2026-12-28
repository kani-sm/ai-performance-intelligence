"""Tests for deterministic, idempotent Colab experiment artifact importer."""

import hashlib
import json
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from app.core.enums import ProvenanceTag
from app.data.models import BenchmarkRun, MetricSample
from app.measurement.colab_importer import (
    B2_REPEAT_RUN_ID,
    EXPERIMENT_C_ALLOWED_RUN_IDS,
    EXPERIMENT_C_CANONICAL_TELEMETRY,
    EXPERIMENT_C_ID,
    ArtifactIntegrityError,
    import_colab_artifacts,
)


def _write_json(path: Path, payload: object) -> tuple[int, str]:
    raw = json.dumps(payload).encode("utf-8")
    path.write_bytes(raw)
    return len(raw), hashlib.sha256(raw).hexdigest()


def _build_minimal_bundle(
    target_dir: Path,
    *,
    include_null_gpu: bool = True,
    tamper_sha: bool = False,
    inject_secret: bool = False,
    corrupt_exp_c: bool = False,
) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    gpu_uuid = "GPU-test-0000-1111"

    model_lbl = 'engine="0",model_name="Qwen/Qwen2.5-1.5B-Instruct"'

    def _telem_rec(ts: str, gid: str, *, null_gpu: bool = False) -> dict[str, object]:
        return {
            "timestamp_utc": ts,
            "group_id": gid,
            "vllm_metrics": {
                f"vllm:num_requests_running{{{model_lbl}}}": 4.0,
                f"vllm:num_requests_waiting{{{model_lbl}}}": 2.0,
                f'vllm:num_requests_waiting_by_reason{{{model_lbl},reason="capacity"}}': 2.0,
                f'vllm:num_requests_waiting_by_reason{{{model_lbl},reason="deferred"}}': 0.0,
                f"vllm:kv_cache_usage_perc{{{model_lbl}}}": 0.91,
                f"vllm:num_preemptions_total{{{model_lbl}}}": 0.0,
                f"vllm:request_num_preemptions_count{{{model_lbl}}}": 80.0,
            },
            "gpu": (
                None
                if null_gpu
                else [
                    {
                        "gpu_uuid": gpu_uuid,
                        "gpu_util_percent": "95",
                        "memory_util_percent": "60",
                        "memory_used_mib": "12487",
                        "power_watts": "65.5",
                    }
                ]
            ),
        }

    b2_requests = [
        {
            "request": i + 1,
            "status": 200,
            "latency_seconds": 100.0 + i,
            "usage": {"prompt_tokens": 3084, "completion_tokens": 512, "total_tokens": 3596},
            "finish_reason": "length",
        }
        for i in range(80)
    ]

    historical = _telem_rec("2026-12-28T07:30:05+00:00", "TELEMETRY_VALIDATION_C4")
    b2_rec_1 = _telem_rec("2026-12-28T07:49:29+00:00", B2_REPEAT_RUN_ID)
    b2_rec_2 = _telem_rec("2026-12-28T07:49:30+00:00", B2_REPEAT_RUN_ID, null_gpu=include_null_gpu)

    prom_text = (
        "# TYPE vllm:num_preemptions_total counter\n"
        'vllm:num_preemptions_total{engine="0",model_name="Qwen/Qwen2.5-1.5B-Instruct"} 0.0\n'
        'vllm:cache_config_info{enable_prefix_caching="True",gpu_memory_utilization="0.85"} 1.0\n'
    )
    if inject_secret:
        prom_text += "# leaked hf_ABCDEFGHIJKLMNOPQRSTUVWX\n"

    exp_c_runs = []
    exp_c_telem = [historical, b2_rec_1, b2_rec_2]
    for idx, run_id in enumerate(EXPERIMENT_C_ALLOWED_RUN_IDS):
        if corrupt_exp_c and idx == 3:
            continue
        cfg = "CANDIDATE" if "CANDIDATE" in run_id else "BASELINE"
        pt = 1024 if cfg == "CANDIDATE" else 3055
        ts = f"2026-12-28T08:2{idx}:00+00:00"
        exp_c_telem.append(_telem_rec(ts, run_id))
        exp_c_runs.append(
            {
                "run_id": run_id,
                "configuration": cfg,
                "timestamp_utc": ts,
                "prompt_tokens_target": pt,
                "concurrency": 80,
                "max_tokens": 512,
                "completed": 80,
                "successful": 80,
                "failed": 0,
                "interrupted": False,
                "elapsed_seconds": 75.0 if cfg == "CANDIDATE" else 275.0,
                "total_output_tokens": 40960,
                "aggregate_throughput_tokens_per_second": 546.0 if cfg == "CANDIDATE" else 148.9,
                "results": [
                    {
                        "request": j + 1,
                        "status": 200,
                        "latency_seconds": 50.0,
                        "usage": {
                            "prompt_tokens": 1001 if cfg == "CANDIDATE" else 3087,
                            "completion_tokens": 512,
                        },
                        "finish_reason": "length",
                    }
                    for j in range(2)
                ],
                "metrics_before": prom_text,
                "metrics_after": prom_text,
                "telemetry_filename": f"{run_id}_telemetry.json",
            }
        )

    files_spec = []
    for fname, payload in (
        ("run_b2_repeat_c80.json", [historical, b2_rec_1, b2_rec_2]),
        (
            "run_b2_repeat_results.json",
            {
                "run_id": B2_REPEAT_RUN_ID,
                "model": "Qwen/Qwen2.5-1.5B-Instruct",
                "concurrency": 80,
                "max_tokens": 512,
                "interrupted": False,
                "completed_requests": 80,
                "results": b2_requests,
            },
        ),
        (
            "run_b2_repeat_summary.json",
            {
                "run_id": B2_REPEAT_RUN_ID,
                "timestamp_utc": "2026-12-28T07:54:04+00:00",
                "model": "Qwen/Qwen2.5-1.5B-Instruct",
                "gpu": "Tesla T4",
                "concurrency": 80,
                "prompt_tokens": 3054,
                "max_tokens": 512,
                "interrupted": False,
                "metrics_before": prom_text,
                "metrics_after": prom_text,
            },
        ),
        (
            "experiment_c_results.json",
            {
                "experiment": EXPERIMENT_C_ID,
                "model": "Qwen/Qwen2.5-1.5B-Instruct",
                "concurrency": 80,
                "max_tokens": 512,
                "run_order": [
                    "CANDIDATE",
                    "BASELINE",
                    "BASELINE",
                    "BASELINE",
                    "CANDIDATE",
                    "CANDIDATE",
                ],
                "runs": exp_c_runs,
            },
        ),
        (EXPERIMENT_C_CANONICAL_TELEMETRY, exp_c_telem),
    ):
        size_b, sha = _write_json(target_dir / fname, payload)
        if tamper_sha and fname == "run_b2_repeat_results.json":
            sha = "0" * 64
        files_spec.append({"filename": fname, "size_bytes": size_b, "sha256": sha})

    manifest = {
        "project": "AI Performance Intelligence",
        "bundle_created_utc": "2026-12-28T08:54:59+00:00",
        "experiments": [B2_REPEAT_RUN_ID, "EXPERIMENT_C"],
        "provenance": "MEASURED",
        "files": files_spec,
    }
    _write_json(target_dir / "manifest.json", manifest)
    return target_dir


def test_valid_manifest_imports_idempotently_and_excludes_historical(
    db_session: Session, tmp_path: Path
) -> None:
    bundle = _build_minimal_bundle(tmp_path / "bundle", include_null_gpu=True)
    summary_1 = import_colab_artifacts(db_session, bundle)

    assert summary_1.files_validated == 5
    assert summary_1.runs_created == 7  # 1 B2 repeat + 6 Experiment C
    assert summary_1.runs_skipped == 0
    assert summary_1.unavailable_samples_recorded >= 4  # null GPU record (4 fields)
    assert summary_1.metric_samples_inserted > 0

    runs = db_session.query(BenchmarkRun).all()
    run_ids = {r.id for r in runs}
    assert B2_REPEAT_RUN_ID in run_ids
    assert set(EXPERIMENT_C_ALLOWED_RUN_IDS).issubset(run_ids)
    assert "TELEMETRY_VALIDATION_C4" not in run_ids

    exp_c_runs = db_session.query(BenchmarkRun).filter_by(experiment_id=EXPERIMENT_C_ID).all()
    assert len(exp_c_runs) == 6
    assert {r.configuration_label for r in exp_c_runs} == {"BASELINE", "CANDIDATE"}

    b2 = db_session.get(BenchmarkRun, B2_REPEAT_RUN_ID)
    assert b2 is not None
    assert len(b2.environment_snapshot_json["raw_requests"]) == 80
    assert b2.environment_snapshot_json["planned_prompt_tokens"] == 3054
    assert b2.environment_snapshot_json["raw_requests"][0]["usage"]["prompt_tokens"] == 3084
    assert b2.collector_host_id is None
    assert b2.full_vllm_launch_command is None
    assert b2.vllm_version is None

    # Null GPU record persisted as UNAVAILABLE with NULL value.
    null_gpu_samples = (
        db_session.query(MetricSample)
        .filter_by(benchmark_id=B2_REPEAT_RUN_ID, provenance=ProvenanceTag.UNAVAILABLE.value)
        .filter(MetricSample.source == "colab_nvml_telemetry")
        .all()
    )
    assert len(null_gpu_samples) == 4
    assert all(s.value is None for s in null_gpu_samples)

    # Numeric CSV strings from nvidia-smi parse as MEASURED floats.
    measured_gpu_power = (
        db_session.query(MetricSample)
        .filter_by(
            benchmark_id=B2_REPEAT_RUN_ID,
            metric_name="gpu_power_watts",
            provenance=ProvenanceTag.MEASURED.value,
        )
        .all()
    )
    assert len(measured_gpu_power) == 1
    assert measured_gpu_power[0].value == 65.5

    # Zero preemptions stay MEASURED 0.0.
    preempt_samples = (
        db_session.query(MetricSample)
        .filter_by(
            benchmark_id=B2_REPEAT_RUN_ID,
            metric_name="vllm_preemptions_total",
            source="colab_vllm_telemetry",
        )
        .all()
    )
    assert len(preempt_samples) == 2
    assert all(
        s.value == 0.0 and s.provenance == ProvenanceTag.MEASURED.value for s in preempt_samples
    )

    # Second import is completely idempotent.
    total_samples_before = db_session.query(MetricSample).count()
    summary_2 = import_colab_artifacts(db_session, bundle)
    total_samples_after = db_session.query(MetricSample).count()
    assert summary_2.runs_created == 0
    assert summary_2.runs_skipped == 7
    assert summary_2.metric_samples_inserted == 0
    assert summary_2.duplicate_samples_skipped == summary_1.metric_samples_inserted
    assert total_samples_after == total_samples_before


def test_invalid_sha256_and_secret_rejected(db_session: Session, tmp_path: Path) -> None:
    bad_sha = _build_minimal_bundle(tmp_path / "bad_sha", tamper_sha=True)
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        import_colab_artifacts(db_session, bad_sha)
    assert db_session.query(BenchmarkRun).count() == 0

    with_secret = _build_minimal_bundle(tmp_path / "secret", inject_secret=True)
    with pytest.raises(ArtifactIntegrityError, match="Potential credential detected"):
        import_colab_artifacts(db_session, with_secret)
    assert db_session.query(BenchmarkRun).count() == 0


def test_failed_import_rolls_back_atomically(db_session: Session, tmp_path: Path) -> None:
    broken = _build_minimal_bundle(tmp_path / "broken", corrupt_exp_c=True)
    with pytest.raises(ArtifactIntegrityError, match="Expected Experiment C run missing"):
        import_colab_artifacts(db_session, broken)
    assert db_session.query(BenchmarkRun).count() == 0
    assert db_session.query(MetricSample).count() == 0
