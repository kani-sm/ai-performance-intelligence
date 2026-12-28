"""Tests for read-only catalog APIs (empty DB, imported records, pagination, 404, unavailable)."""

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.measurement.colab_importer import (
    B2_REPEAT_RUN_ID,
    EXPERIMENT_C_ID,
    import_colab_artifacts,
)
from tests.test_colab_importer import _build_minimal_bundle


def test_empty_database_returns_empty_pages(api_client: TestClient) -> None:
    for path in (
        "/api/v1/benchmarks",
        "/api/v1/experiments",
        "/api/v1/hardware",
        "/api/v1/models",
    ):
        resp = api_client.get(path)
        assert resp.status_code == 200
        body = resp.json()
        assert body["items"] == []
        assert body["total"] == 0


def test_invalid_benchmark_id_returns_404(api_client: TestClient) -> None:
    for suffix in ("", "/metrics", "/findings"):
        resp = api_client.get(f"/api/v1/benchmarks/does-not-exist{suffix}")
        assert resp.status_code == 404


def test_imported_records_filtering_pagination_and_unavailable(
    api_client: TestClient,
    db_session: Session,
    tmp_path: Path,
) -> None:
    bundle = _build_minimal_bundle(tmp_path / "bundle", include_null_gpu=True)
    import_colab_artifacts(db_session, bundle)

    # Benchmarks list + filter + pagination
    all_runs = api_client.get("/api/v1/benchmarks?limit=3&offset=0")
    assert all_runs.status_code == 200
    assert all_runs.json()["total"] == 7
    assert len(all_runs.json()["items"]) == 3

    exp_c = api_client.get(f"/api/v1/benchmarks?experiment_id={EXPERIMENT_C_ID}")
    assert exp_c.status_code == 200
    assert exp_c.json()["total"] == 6

    baseline_only = api_client.get(
        f"/api/v1/benchmarks?experiment_id={EXPERIMENT_C_ID}&configuration_label=BASELINE"
    )
    assert baseline_only.status_code == 200
    assert baseline_only.json()["total"] == 3

    # Detail endpoint exposes missing evidence summary cleanly
    detail = api_client.get(f"/api/v1/benchmarks/{B2_REPEAT_RUN_ID}")
    assert detail.status_code == 200
    detail_body = detail.json()
    assert detail_body["id"] == B2_REPEAT_RUN_ID
    assert detail_body["experiment_id"] == B2_REPEAT_RUN_ID
    assert detail_body["missing_evidence_summary"]["collector_host_id_unavailable"] is True
    assert detail_body["missing_evidence_summary"]["unavailable_metric_sample_count"] >= 4

    # Unavailable metric samples preserved with null value
    unavail = api_client.get(
        f"/api/v1/benchmarks/{B2_REPEAT_RUN_ID}/metrics?provenance=UNAVAILABLE"
    )
    assert unavail.status_code == 200
    assert unavail.json()["total"] >= 4
    assert all(
        item["provenance"] == "UNAVAILABLE" and item["value"] is None
        for item in unavail.json()["items"]
    )

    # Experiments, hardware, models endpoints
    exps = api_client.get("/api/v1/experiments")
    assert exps.status_code == 200
    exp_ids = {item["experiment_id"] for item in exps.json()["items"]}
    assert {EXPERIMENT_C_ID, B2_REPEAT_RUN_ID}.issubset(exp_ids)

    hw = api_client.get("/api/v1/hardware")
    assert hw.status_code == 200
    assert hw.json()["total"] == 1
    assert hw.json()["items"][0]["peak_memory_bandwidth_gbps"] is None

    models = api_client.get("/api/v1/models")
    assert models.status_code == 200
    assert models.json()["total"] == 1
    assert models.json()["items"][0]["model_name"] == "Qwen/Qwen2.5-1.5B-Instruct"

    # Findings empty before Intelligence Engine runs
    findings = api_client.get(f"/api/v1/benchmarks/{B2_REPEAT_RUN_ID}/findings")
    assert findings.status_code == 200
    assert findings.json()["total"] == 0
