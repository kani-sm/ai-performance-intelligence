"""Deterministic, idempotent importer for Google Colab vLLM experiment artifacts.

Reads ``artifacts/colab_experiments/`` strictly as immutable input:
- Verifies ``manifest.json`` file existence, exact byte sizes, and SHA-256 digests.
- Scans JSON content for credential/secret patterns before persisting.
- Uses canonical cumulative telemetry supersets filtered by exact target group IDs
  (never imports duplicate prefixes or unrelated historical groups).
- Never fabricates missing metadata or substitutes zeros for null GPU records.
- Persists atomically inside a single SQLAlchemy transaction.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.core.enums import BenchmarkStatus, ProvenanceTag
from app.data.models import BenchmarkRun, HardwareProfile, MetricSample, ModelSpec, Workload
from app.measurement.prometheus import map_vllm_metrics, parse_prometheus_text
from app.measurement.statistics import summarize_distribution

logger = logging.getLogger(__name__)

EXPERIMENT_C_ID = "EXPERIMENT_C_PROMPT_LENGTH"
EXPERIMENT_C_ALLOWED_RUN_IDS: tuple[str, ...] = (
    "RUN_C_CANDIDATE_R1",
    "RUN_C_BASELINE_R2",
    "RUN_C_BASELINE_R3",
    "RUN_C_BASELINE_R4",
    "RUN_C_CANDIDATE_R5",
    "RUN_C_CANDIDATE_R6",
)
EXPERIMENT_C_CANONICAL_TELEMETRY = "RUN_C_CANDIDATE_R6_telemetry.json"

B2_REPEAT_RUN_ID = "RUN_B2_REPEAT_KV_PRESSURE_C80"
B2_REPEAT_CANONICAL_TELEMETRY = "run_b2_repeat_c80.json"

_INLINE_METRIC_RE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{([^}]*)\})?$")
_INLINE_LABEL_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:\\.|[^"\\])*)"')

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    ("sk_token", re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b")),
    ("api_key_flag", re.compile(r"(?i)(?:--api[-_]?key|--auth[-_]?token)\s+\S+")),
    ("bearer_token", re.compile(r"(?i)\bauthorization\s*:\s*bearer\s+[A-Za-z0-9._\-]{8,}")),
    (
        "secret_env_assign",
        re.compile(
            r"(?i)\b(?:HF_TOKEN|OPENAI_API_KEY|VLLM_API_KEY|ANTHROPIC_API_KEY|"
            r"AWS_SECRET_ACCESS_KEY)\s*=\s*['\"]?[^\s'\"]{6,}"
        ),
    ),
)

_GPU_FIELD_SPECS: tuple[tuple[str, str, str, dict[str, Any]], ...] = (
    ("gpu_util_percent", "gpu_sm_utilization_pct", "%", {"raw_field": "gpu_util_percent"}),
    (
        "memory_util_percent",
        "gpu_nvml_memory_controller_utilization_pct",
        "%",
        {
            "raw_field": "memory_util_percent",
            "semantics": "nvml_memory_controller_activity_pct_not_bandwidth",
        },
    ),
    ("memory_used_mib", "gpu_vram_used_mib", "MiB", {"raw_field": "memory_used_mib"}),
    ("power_watts", "gpu_power_watts", "W", {"raw_field": "power_watts"}),
)


class ArtifactIntegrityError(ValueError):
    """Raised when manifest, byte size, SHA-256, or secret scan validation fails."""


class ImportSummary(BaseModel):
    """Deterministic summary emitted after a Colab artifact import attempt."""

    model_config = ConfigDict(extra="forbid")

    files_validated: int = Field(ge=0, default=0)
    runs_created: int = Field(ge=0, default=0)
    runs_updated: int = Field(ge=0, default=0)
    runs_skipped: int = Field(ge=0, default=0)
    metric_samples_inserted: int = Field(ge=0, default=0)
    duplicate_samples_skipped: int = Field(ge=0, default=0)
    unavailable_samples_recorded: int = Field(ge=0, default=0)
    rejected_records: int = Field(ge=0, default=0)
    warnings: list[str] = Field(default_factory=list)


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _scan_text_for_secrets(text: str, filename: str) -> None:
    for rule_name, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            raise ArtifactIntegrityError(
                f"Potential credential detected in {filename} (matched rule: {rule_name}). "
                "Import aborted without logging secret content."
            )


def _canonical_labels_key(labels: dict[str, Any] | None) -> str:
    return json.dumps(labels or {}, sort_keys=True, separators=(",", ":"))


def _dedup_key(
    *,
    benchmark_id: str,
    group_id: str,
    timestamp_iso: str,
    metric_name: str,
    source: str,
    raw_metric_name: str | None,
    labels: dict[str, Any] | None,
) -> tuple[str, str, str, str, str, str, str]:
    """Deterministic sample identity key independent of floating-point equality."""
    return (
        benchmark_id,
        group_id,
        timestamp_iso,
        metric_name,
        source,
        raw_metric_name or "",
        _canonical_labels_key(labels),
    )


def _normalize_iso_utc(ts_str: str) -> datetime:
    dt = datetime.fromisoformat(ts_str)
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp missing timezone offset: {ts_str}")
    return dt


def _parse_inline_metric_key(raw_key: str) -> tuple[str, dict[str, str]]:
    match = _INLINE_METRIC_RE.match(raw_key.strip())
    if not match:
        return raw_key.strip(), {}
    name = match.group(1)
    label_block = match.group(2)
    labels: dict[str, str] = {}
    if label_block:
        for lm in _INLINE_LABEL_RE.finditer(label_block):
            val = lm.group(2).replace(r"\\", "\\").replace(r"\"", '"').replace(r"\n", "\n")
            labels[lm.group(1)] = val
    return name, labels


def validate_and_load_manifest(
    artifacts_dir: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Validate manifest.json, exact byte sizes, SHA-256 digests, and secret hygiene.

    Returns ``(manifest_dict, file_meta_by_name)`` where ``file_meta_by_name`` maps
    filename -> ``{"path": Path, "size_bytes": int, "sha256": str}``.
    """
    manifest_path = artifacts_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ArtifactIntegrityError(f"manifest.json not found in {artifacts_dir}")

    raw_manifest = manifest_path.read_bytes()
    manifest_text = raw_manifest.decode("utf-8")
    _scan_text_for_secrets(manifest_text, "manifest.json")
    manifest = json.loads(manifest_text)
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise ArtifactIntegrityError("manifest.json missing non-empty 'files' list")

    file_meta: dict[str, dict[str, Any]] = {}
    for entry in entries:
        filename = entry.get("filename")
        expected_size = entry.get("size_bytes")
        expected_sha = entry.get("sha256")
        if not filename or not isinstance(filename, str):
            raise ArtifactIntegrityError("manifest entry missing filename")
        file_path = (artifacts_dir / filename).resolve()
        if file_path.parent != artifacts_dir.resolve():
            raise ArtifactIntegrityError(f"manifest entry escapes artifacts directory: {filename}")
        if not file_path.is_file():
            raise ArtifactIntegrityError(f"Listed artifact missing on disk: {filename}")
        raw_bytes = file_path.read_bytes()
        actual_size = len(raw_bytes)
        actual_sha = _sha256_bytes(raw_bytes)
        if expected_size is not None and actual_size != expected_size:
            raise ArtifactIntegrityError(
                f"Byte size mismatch for {filename}: expected {expected_size}, got {actual_size}"
            )
        if not expected_sha or actual_sha.lower() != str(expected_sha).lower():
            raise ArtifactIntegrityError(
                f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}"
            )
        _scan_text_for_secrets(raw_bytes.decode("utf-8"), filename)
        file_meta[filename] = {
            "path": file_path,
            "size_bytes": actual_size,
            "sha256": actual_sha,
        }

    return manifest, file_meta


def _get_or_create_model_spec(session: Session, model_name: str) -> ModelSpec:
    existing = session.query(ModelSpec).filter_by(model_name=model_name).first()
    if existing is not None:
        return existing
    spec = ModelSpec(
        model_name=model_name,
        metadata_json={
            "source": "colab_experiment_import",
            "architecture_fields_note": (
                "Architecture parameters were not exported in the Colab JSON artifacts and "
                "were intentionally left NULL rather than fabricated."
            ),
        },
    )
    session.add(spec)
    session.flush()
    return spec


def _get_or_create_hardware_profile(
    session: Session,
    *,
    gpu_model: str,
    gpu_uuid: str | None,
) -> HardwareProfile:
    query = session.query(HardwareProfile).filter_by(gpu_model=gpu_model)
    if gpu_uuid:
        existing = query.filter_by(gpu_uuid=gpu_uuid).first()
        if existing is not None:
            return existing
    else:
        existing = query.filter(HardwareProfile.gpu_uuid.is_(None)).first()
        if existing is not None:
            return existing
    hw = HardwareProfile(
        gpu_model=gpu_model,
        gpu_uuid=gpu_uuid,
        peak_memory_bandwidth_gbps=None,
        peak_compute_tflops=None,
        compute_capability=None,
        hardware_spec_provenance=ProvenanceTag.UNAVAILABLE.value,
        discovered_fields_json={
            "gpu_uuid": gpu_uuid,
            "source": "colab_nvml_telemetry",
            "note": (
                "Only gpu_uuid, gpu_util_percent, memory_util_percent, memory_used_mib, "
                "and power_watts were exported; compute capability, total VRAM, and theoretical "
                "peak specs were not fabricated."
            ),
        },
        theoretical_fields_json=None,
    )
    session.add(hw)
    session.flush()
    return hw


def _get_or_create_workload(
    session: Session,
    *,
    workload_name: str,
    prompt_length: int | None,
    output_length: int | None,
    concurrency: int | None,
    metadata_json: dict[str, Any],
) -> Workload:
    existing = session.query(Workload).filter_by(workload_name=workload_name).first()
    if existing is not None:
        return existing
    wl = Workload(
        workload_name=workload_name,
        workload_type="text_generation",
        prompt_length=prompt_length,
        output_length=output_length,
        concurrency=concurrency,
        cache_control=None,
        metadata_json=metadata_json,
    )
    session.add(wl)
    session.flush()
    return wl


def _load_existing_dedup_keys(session: Session, benchmark_id: str) -> set[tuple[str, ...]]:
    rows = (
        session.query(
            MetricSample.benchmark_id,
            MetricSample.timestamp,
            MetricSample.metric_name,
            MetricSample.source,
            MetricSample.raw_metric_name,
            MetricSample.labels_json,
        )
        .filter_by(benchmark_id=benchmark_id)
        .all()
    )
    keys: set[tuple[str, ...]] = set()
    for bench_id, ts, m_name, source, raw_name, labels in rows:
        lbl = labels if isinstance(labels, dict) else {}
        group_id = str(lbl.get("group_id", bench_id))
        ts_iso = ts.isoformat() if isinstance(ts, datetime) else str(ts)
        # Normalize naive SQLite round-tripped timestamps to match aware ISO keys via UTC suffix.
        if ts_iso.endswith("+00:00"):
            pass
        elif "+" not in ts_iso and "Z" not in ts_iso:
            ts_iso = f"{ts_iso}+00:00"
        keys.add(
            _dedup_key(
                benchmark_id=bench_id,
                group_id=group_id,
                timestamp_iso=ts_iso,
                metric_name=m_name,
                source=source,
                raw_metric_name=raw_name,
                labels=lbl,
            )
        )
    return keys


def _queue_sample(
    *,
    session: Session,
    existing_keys: set[tuple[str, ...]],
    pending: list[MetricSample],
    summary: ImportSummary,
    benchmark_id: str,
    group_id: str,
    metric_name: str,
    value: float | None,
    unit: str,
    timestamp: datetime,
    source: str,
    provenance: ProvenanceTag,
    labels: dict[str, Any] | None,
    raw_metric_name: str | None = None,
) -> None:
    full_labels: dict[str, Any] = {**(labels or {}), "group_id": group_id}
    ts_iso = timestamp.isoformat()
    key = _dedup_key(
        benchmark_id=benchmark_id,
        group_id=group_id,
        timestamp_iso=ts_iso,
        metric_name=metric_name,
        source=source,
        raw_metric_name=raw_metric_name,
        labels=full_labels,
    )
    if key in existing_keys:
        summary.duplicate_samples_skipped += 1
        return
    if provenance == ProvenanceTag.UNAVAILABLE:
        if value is not None:
            summary.rejected_records += 1
            return
        summary.unavailable_samples_recorded += 1
    elif value is None or not math.isfinite(value):
        summary.rejected_records += 1
        return

    existing_keys.add(key)
    pending.append(
        MetricSample(
            benchmark_id=benchmark_id,
            metric_name=metric_name,
            value=value,
            unit=unit,
            timestamp=timestamp,
            source=source,
            provenance=provenance.value,
            labels_json=full_labels,
            raw_metric_name=raw_metric_name,
        )
    )
    summary.metric_samples_inserted += 1


def _parse_numeric_gpu_value(raw_val: Any) -> float | None:
    """Parse NVML/nvidia-smi numeric values (numbers or numeric CSV strings).

    Rejects booleans, empty strings, ``[N/A]``/``[Not Supported]``, NaN, and Inf.
    """
    if raw_val is None or isinstance(raw_val, bool):
        return None
    if isinstance(raw_val, (int, float)):
        fval = float(raw_val)
    elif isinstance(raw_val, str):
        text = raw_val.strip()
        if not text:
            return None
        try:
            fval = float(text)
        except ValueError:
            return None
    else:
        return None
    return fval if math.isfinite(fval) else None


def _ingest_telemetry_records(
    *,
    session: Session,
    existing_keys: set[tuple[str, ...]],
    pending: list[MetricSample],
    summary: ImportSummary,
    benchmark_id: str,
    group_id: str,
    records: Sequence[dict[str, Any]],
) -> tuple[datetime | None, datetime | None]:
    """Flatten vLLM + nested GPU telemetry records strictly for one group_id."""
    ts_min: datetime | None = None
    ts_max: datetime | None = None

    for rec in records:
        if rec.get("group_id") != group_id:
            continue
        ts_raw = rec.get("timestamp_utc")
        if not isinstance(ts_raw, str):
            summary.rejected_records += 1
            continue
        try:
            ts = _normalize_iso_utc(ts_raw)
        except ValueError:
            summary.rejected_records += 1
            continue
        if ts_min is None or ts < ts_min:
            ts_min = ts
        if ts_max is None or ts > ts_max:
            ts_max = ts

        # 1) vLLM Prometheus dictionary (exact raw keys preserved)
        vllm_metrics = rec.get("vllm_metrics")
        if isinstance(vllm_metrics, dict):
            parsed_raw = []
            for raw_key, raw_val in vllm_metrics.items():
                if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                    summary.rejected_records += 1
                    continue
                if not math.isfinite(float(raw_val)):
                    summary.rejected_records += 1
                    continue
                m_name, m_labels = _parse_inline_metric_key(raw_key)
                from app.measurement.contracts import RawPrometheusMetric

                parsed_raw.append(
                    RawPrometheusMetric(
                        raw_metric_name=m_name,
                        value=float(raw_val),
                        labels=m_labels,
                        timestamp=ts,
                    )
                )
            mapped, _ = map_vllm_metrics(
                benchmark_id=benchmark_id,
                raw_metrics=parsed_raw,
                source="colab_vllm_telemetry",
                provenance=ProvenanceTag.MEASURED,
            )
            for s in mapped:
                _queue_sample(
                    session=session,
                    existing_keys=existing_keys,
                    pending=pending,
                    summary=summary,
                    benchmark_id=benchmark_id,
                    group_id=group_id,
                    metric_name=s.metric_name,
                    value=s.value,
                    unit=s.unit,
                    timestamp=s.timestamp,
                    source=s.source,
                    provenance=s.provenance,
                    labels=s.labels_json,
                    raw_metric_name=s.raw_metric_name,
                )

        # 2) Nested GPU telemetry list (null/empty -> explicit UNAVAILABLE samples with NULL value)
        gpu_entries = rec.get("gpu")
        if not gpu_entries or not isinstance(gpu_entries, list):
            for raw_field, canon_name, unit, extra_labels in _GPU_FIELD_SPECS:
                _queue_sample(
                    session=session,
                    existing_keys=existing_keys,
                    pending=pending,
                    summary=summary,
                    benchmark_id=benchmark_id,
                    group_id=group_id,
                    metric_name=canon_name,
                    value=None,
                    unit=unit,
                    timestamp=ts,
                    source="colab_nvml_telemetry",
                    provenance=ProvenanceTag.UNAVAILABLE,
                    labels={**extra_labels, "reason": "null_gpu_record"},
                    raw_metric_name=raw_field,
                )
            continue

        for g_idx, gpu_item in enumerate(gpu_entries):
            if not isinstance(gpu_item, dict):
                summary.rejected_records += 1
                continue
            gpu_uuid = gpu_item.get("gpu_uuid")
            for raw_field, canon_name, unit, extra_labels in _GPU_FIELD_SPECS:
                raw_val = gpu_item.get(raw_field)
                parsed_val = _parse_numeric_gpu_value(raw_val)
                labels = {**extra_labels, "gpu_uuid": gpu_uuid, "gpu_index": g_idx}
                if parsed_val is None:
                    _queue_sample(
                        session=session,
                        existing_keys=existing_keys,
                        pending=pending,
                        summary=summary,
                        benchmark_id=benchmark_id,
                        group_id=group_id,
                        metric_name=canon_name,
                        value=None,
                        unit=unit,
                        timestamp=ts,
                        source="colab_nvml_telemetry",
                        provenance=ProvenanceTag.UNAVAILABLE,
                        labels={**labels, "reason": "missing_or_invalid_gpu_field"},
                        raw_metric_name=raw_field,
                    )
                else:
                    _queue_sample(
                        session=session,
                        existing_keys=existing_keys,
                        pending=pending,
                        summary=summary,
                        benchmark_id=benchmark_id,
                        group_id=group_id,
                        metric_name=canon_name,
                        value=parsed_val,
                        unit=unit,
                        timestamp=ts,
                        source="colab_nvml_telemetry",
                        provenance=ProvenanceTag.MEASURED,
                        labels=labels,
                        raw_metric_name=raw_field,
                    )

    return ts_min, ts_max


def _ingest_prometheus_snapshot(
    *,
    session: Session,
    existing_keys: set[tuple[str, ...]],
    pending: list[MetricSample],
    summary: ImportSummary,
    benchmark_id: str,
    group_id: str,
    prom_text: str | None,
    phase: str,
    timestamp: datetime,
) -> None:
    if not prom_text:
        return
    raw_metrics = parse_prometheus_text(prom_text, timestamp=timestamp)
    # Keep only vLLM metrics (avoid flooding DB with python_gc / process runtime noise).
    vllm_only = [m for m in raw_metrics if m.raw_metric_name.startswith("vllm:")]
    mapped, _ = map_vllm_metrics(
        benchmark_id=benchmark_id,
        raw_metrics=vllm_only,
        source="colab_vllm_metrics_snapshot",
        provenance=ProvenanceTag.MEASURED,
    )
    for s in mapped:
        labels = {**(s.labels_json or {}), "snapshot_phase": phase}
        _queue_sample(
            session=session,
            existing_keys=existing_keys,
            pending=pending,
            summary=summary,
            benchmark_id=benchmark_id,
            group_id=group_id,
            metric_name=s.metric_name,
            value=s.value,
            unit=s.unit,
            timestamp=s.timestamp,
            source=s.source,
            provenance=s.provenance,
            labels=labels,
            raw_metric_name=s.raw_metric_name,
        )


def _ingest_request_aggregates(
    *,
    session: Session,
    existing_keys: set[tuple[str, ...]],
    pending: list[MetricSample],
    summary: ImportSummary,
    benchmark_id: str,
    group_id: str,
    timestamp: datetime,
    results: Sequence[dict[str, Any]],
    elapsed_seconds: float | None = None,
    aggregate_throughput_tps: float | None = None,
) -> None:
    latencies = [
        float(r["latency_seconds"])
        for r in results
        if isinstance(r.get("latency_seconds"), (int, float))
        and not isinstance(r.get("latency_seconds"), bool)
    ]
    prompt_tokens = [
        r["usage"]["prompt_tokens"]
        for r in results
        if isinstance(r.get("usage"), dict)
        and isinstance(r["usage"].get("prompt_tokens"), int)
        and not isinstance(r["usage"].get("prompt_tokens"), bool)
    ]
    comp_tokens = [
        r["usage"]["completion_tokens"]
        for r in results
        if isinstance(r.get("usage"), dict)
        and isinstance(r["usage"].get("completion_tokens"), int)
        and not isinstance(r["usage"].get("completion_tokens"), bool)
    ]
    dist = summarize_distribution(latencies, provenance=ProvenanceTag.MEASURED)
    agg_items: list[tuple[str, float | None, str, ProvenanceTag]] = [
        ("request_latency_seconds.mean", dist.mean, "seconds", dist.provenance),
        ("request_latency_seconds.median", dist.median, "seconds", dist.provenance),
        ("request_latency_seconds.std_dev", dist.std_dev, "seconds", dist.provenance),
        ("request_latency_seconds.p50", dist.p50, "seconds", dist.provenance),
        ("request_latency_seconds.p95", dist.p95, "seconds", dist.provenance),
        ("request_latency_seconds.p99", dist.p99, "seconds", dist.provenance),
        ("completed_requests", float(len(results)), "requests", ProvenanceTag.MEASURED),
        (
            "total_input_tokens",
            float(sum(prompt_tokens)) if prompt_tokens else None,
            "tokens",
            ProvenanceTag.MEASURED if prompt_tokens else ProvenanceTag.UNAVAILABLE,
        ),
        (
            "total_output_tokens",
            float(sum(comp_tokens)) if comp_tokens else None,
            "tokens",
            ProvenanceTag.MEASURED if comp_tokens else ProvenanceTag.UNAVAILABLE,
        ),
    ]
    if elapsed_seconds is not None:
        agg_items.append(
            ("elapsed_seconds", float(elapsed_seconds), "seconds", ProvenanceTag.MEASURED)
        )
    if aggregate_throughput_tps is not None:
        agg_items.append(
            (
                "output_tokens_per_sec",
                float(aggregate_throughput_tps),
                "tokens/s",
                ProvenanceTag.MEASURED,
            )
        )
    # Explicitly record missing streaming latencies as UNAVAILABLE (never fabricate).
    agg_items.append(("client_ttft_mean_ms", None, "ms", ProvenanceTag.UNAVAILABLE))
    agg_items.append(("client_tpot_mean_ms", None, "ms", ProvenanceTag.UNAVAILABLE))

    for name, value, unit, prov in agg_items:
        _queue_sample(
            session=session,
            existing_keys=existing_keys,
            pending=pending,
            summary=summary,
            benchmark_id=benchmark_id,
            group_id=group_id,
            metric_name=name,
            value=value,
            unit=unit,
            timestamp=timestamp,
            source="colab_experiment_results",
            provenance=prov,
            labels={"non_streaming": True} if name.startswith("client_") else None,
        )


def _extract_gpu_uuid(records: Sequence[dict[str, Any]], group_id: str) -> str | None:
    for rec in records:
        if rec.get("group_id") != group_id:
            continue
        for g in rec.get("gpu") or []:
            if isinstance(g, dict) and g.get("gpu_uuid"):
                return str(g["gpu_uuid"])
    return None


def import_colab_artifacts(
    session: Session,
    artifacts_dir: Path,
    *,
    external_vllm_version: str | None = None,
) -> ImportSummary:
    """Validate and idempotently import Colab B2 repeat + Experiment C artifacts.

    Runs inside a single transaction; rolls back completely on any error.
    """
    summary = ImportSummary()
    manifest, file_meta = validate_and_load_manifest(artifacts_dir)
    summary.files_validated = len(file_meta)

    for required in (
        "experiment_c_results.json",
        EXPERIMENT_C_CANONICAL_TELEMETRY,
        "run_b2_repeat_results.json",
        "run_b2_repeat_summary.json",
        B2_REPEAT_CANONICAL_TELEMETRY,
    ):
        if required not in file_meta:
            raise ArtifactIntegrityError(
                f"Required canonical file missing from manifest: {required}"
            )

    exp_c_data = json.loads(
        file_meta["experiment_c_results.json"]["path"].read_text(encoding="utf-8")
    )
    exp_c_telem = json.loads(
        file_meta[EXPERIMENT_C_CANONICAL_TELEMETRY]["path"].read_text(encoding="utf-8")
    )
    b2_results = json.loads(
        file_meta["run_b2_repeat_results.json"]["path"].read_text(encoding="utf-8")
    )
    b2_summary = json.loads(
        file_meta["run_b2_repeat_summary.json"]["path"].read_text(encoding="utf-8")
    )
    b2_telem = json.loads(
        file_meta[B2_REPEAT_CANONICAL_TELEMETRY]["path"].read_text(encoding="utf-8")
    )

    # Note excluded historical groups explicitly.
    summary.warnings.append(
        "Unrelated historical groups in cumulative telemetry files "
        "(TELEMETRY_VALIDATION_C4, RUN_B_KV_PRESSURE_C8, RUN_B2_KV_PRESSURE_C80) were excluded."
    )
    if external_vllm_version:
        summary.warnings.append(
            f"vllm_version={external_vllm_version!r} was recorded as externally supplied Colab "
            "session metadata (not independently verified inside exported JSON artifacts)."
        )

    pending_samples: list[MetricSample] = []

    try:
        # --- 1) Run B2 Repeat ---
        if b2_results.get("run_id") != B2_REPEAT_RUN_ID:
            raise ArtifactIntegrityError(f"Unexpected B2 repeat run_id: {b2_results.get('run_id')}")

        b2_model = _get_or_create_model_spec(session, b2_results["model"])
        b2_gpu_uuid = _extract_gpu_uuid(b2_telem, B2_REPEAT_RUN_ID)
        b2_hw = _get_or_create_hardware_profile(
            session, gpu_model=b2_summary.get("gpu", "Tesla T4"), gpu_uuid=b2_gpu_uuid
        )
        b2_wl = _get_or_create_workload(
            session,
            workload_name=f"{B2_REPEAT_RUN_ID}_workload",
            prompt_length=b2_summary.get("prompt_tokens"),
            output_length=b2_results.get("max_tokens"),
            concurrency=b2_results.get("concurrency"),
            metadata_json={
                "planned_prompt_tokens": b2_summary.get("prompt_tokens"),
                "actual_api_prompt_tokens_sample": (
                    b2_results["results"][0]["usage"]["prompt_tokens"]
                    if b2_results.get("results")
                    else None
                ),
                "note": (
                    "Planned summary prompt_tokens (3054) and actual API usage prompt_tokens "
                    "(3084) are preserved separately without silent reconciliation."
                ),
            },
        )
        b2_ts = _normalize_iso_utc(b2_summary["timestamp_utc"])
        b2_existing = session.get(BenchmarkRun, B2_REPEAT_RUN_ID)
        if b2_existing is None:
            b2_env: dict[str, Any] = {
                "bundle_created_utc": manifest.get("bundle_created_utc"),
                "source_files": {
                    "results": "run_b2_repeat_results.json",
                    "summary": "run_b2_repeat_summary.json",
                    "telemetry": B2_REPEAT_CANONICAL_TELEMETRY,
                },
                "planned_prompt_tokens": b2_summary.get("prompt_tokens"),
                "interrupted": b2_results.get("interrupted"),
                "completed_requests": b2_results.get("completed_requests"),
                "raw_requests": b2_results.get("results", []),
                "colocation_verified": False,
                "vllm_version_provenance": (
                    "EXTERNALLY_SUPPLIED_COLAB_SESSION_METADATA"
                    if external_vllm_version
                    else "UNAVAILABLE"
                ),
            }
            b2_existing = BenchmarkRun(
                id=B2_REPEAT_RUN_ID,
                workload_id=b2_wl.id,
                model_spec_id=b2_model.id,
                hardware_profile_id=b2_hw.id,
                status=BenchmarkStatus.COMPLETED.value,
                vllm_version=external_vllm_version,
                experiment_id=B2_REPEAT_RUN_ID,
                configuration_label="CONSTRAINED_C80",
                artifact_filename="run_b2_repeat_results.json",
                artifact_sha256=file_meta["run_b2_repeat_results.json"]["sha256"],
                repetition_group_id=B2_REPEAT_RUN_ID,
                repetition_index=0,
                concurrency=b2_results.get("concurrency"),
                max_in_flight_requests=b2_results.get("concurrency"),
                measured_request_count=len(b2_results.get("results", [])),
                gpu_uuid=b2_gpu_uuid,
                collector_host_id=None,
                full_vllm_launch_command=None,
                environment_snapshot_json=b2_env,
                completed_at=b2_ts,
            )
            session.add(b2_existing)
            session.flush()
            summary.runs_created += 1
        else:
            summary.runs_skipped += 1

        b2_keys = _load_existing_dedup_keys(session, B2_REPEAT_RUN_ID)
        b2_ts_min, b2_ts_max = _ingest_telemetry_records(
            session=session,
            existing_keys=b2_keys,
            pending=pending_samples,
            summary=summary,
            benchmark_id=B2_REPEAT_RUN_ID,
            group_id=B2_REPEAT_RUN_ID,
            records=b2_telem,
        )
        if b2_existing.started_at is None and b2_ts_min is not None:
            b2_existing.started_at = b2_ts_min
        if b2_existing.completed_at is None and b2_ts_max is not None:
            b2_existing.completed_at = b2_ts_max

        _ingest_prometheus_snapshot(
            session=session,
            existing_keys=b2_keys,
            pending=pending_samples,
            summary=summary,
            benchmark_id=B2_REPEAT_RUN_ID,
            group_id=B2_REPEAT_RUN_ID,
            prom_text=b2_summary.get("metrics_before"),
            phase="before",
            timestamp=b2_ts_min or b2_ts,
        )
        _ingest_prometheus_snapshot(
            session=session,
            existing_keys=b2_keys,
            pending=pending_samples,
            summary=summary,
            benchmark_id=B2_REPEAT_RUN_ID,
            group_id=B2_REPEAT_RUN_ID,
            prom_text=b2_summary.get("metrics_after"),
            phase="after",
            timestamp=b2_ts,
        )
        _ingest_request_aggregates(
            session=session,
            existing_keys=b2_keys,
            pending=pending_samples,
            summary=summary,
            benchmark_id=B2_REPEAT_RUN_ID,
            group_id=B2_REPEAT_RUN_ID,
            timestamp=b2_ts,
            results=b2_results.get("results", []),
        )

        # --- 2) Experiment C (exact 6 runs from experiment_c_results.json + R6 superset) ---
        runs_by_id = {r.get("run_id"): r for r in exp_c_data.get("runs", [])}
        rep_counters: dict[str, int] = {}

        for order_idx, run_id in enumerate(EXPERIMENT_C_ALLOWED_RUN_IDS, start=1):
            run_entry = runs_by_id.get(run_id)
            if run_entry is None:
                raise ArtifactIntegrityError(f"Expected Experiment C run missing: {run_id}")
            config_label = str(run_entry["configuration"])
            rep_idx = rep_counters.get(config_label, 0)
            rep_counters[config_label] = rep_idx + 1

            c_model = _get_or_create_model_spec(session, exp_c_data["model"])
            c_gpu_uuid = _extract_gpu_uuid(exp_c_telem, run_id)
            c_hw = _get_or_create_hardware_profile(
                session, gpu_model="Tesla T4", gpu_uuid=c_gpu_uuid
            )
            c_wl = _get_or_create_workload(
                session,
                workload_name=f"{EXPERIMENT_C_ID}_{config_label}",
                prompt_length=run_entry.get("prompt_tokens_target"),
                output_length=run_entry.get("max_tokens"),
                concurrency=run_entry.get("concurrency"),
                metadata_json={
                    "experiment_id": EXPERIMENT_C_ID,
                    "configuration_label": config_label,
                    "prompt_tokens_target": run_entry.get("prompt_tokens_target"),
                },
            )
            c_ts = _normalize_iso_utc(run_entry["timestamp_utc"])
            c_existing = session.get(BenchmarkRun, run_id)
            if c_existing is None:
                c_env: dict[str, Any] = {
                    "bundle_created_utc": manifest.get("bundle_created_utc"),
                    "run_order": order_idx,
                    "run_order_sequence": exp_c_data.get("run_order"),
                    "telemetry_filename": run_entry.get("telemetry_filename"),
                    "canonical_telemetry_source": EXPERIMENT_C_CANONICAL_TELEMETRY,
                    "prompt_tokens_target": run_entry.get("prompt_tokens_target"),
                    "completed": run_entry.get("completed"),
                    "successful": run_entry.get("successful"),
                    "failed": run_entry.get("failed"),
                    "interrupted": run_entry.get("interrupted"),
                    "elapsed_seconds": run_entry.get("elapsed_seconds"),
                    "total_output_tokens": run_entry.get("total_output_tokens"),
                    "aggregate_throughput_tokens_per_second": run_entry.get(
                        "aggregate_throughput_tokens_per_second"
                    ),
                    "raw_requests": run_entry.get("results", []),
                    "colocation_verified": False,
                    "vllm_version_provenance": (
                        "EXTERNALLY_SUPPLIED_COLAB_SESSION_METADATA"
                        if external_vllm_version
                        else "UNAVAILABLE"
                    ),
                }
                c_existing = BenchmarkRun(
                    id=run_id,
                    workload_id=c_wl.id,
                    model_spec_id=c_model.id,
                    hardware_profile_id=c_hw.id,
                    status=BenchmarkStatus.COMPLETED.value,
                    vllm_version=external_vllm_version,
                    experiment_id=EXPERIMENT_C_ID,
                    configuration_label=config_label,
                    artifact_filename="experiment_c_results.json",
                    artifact_sha256=file_meta["experiment_c_results.json"]["sha256"],
                    repetition_group_id=f"{EXPERIMENT_C_ID}_{config_label}",
                    repetition_index=rep_idx,
                    concurrency=run_entry.get("concurrency"),
                    max_in_flight_requests=run_entry.get("concurrency"),
                    measured_request_count=run_entry.get("completed"),
                    gpu_uuid=c_gpu_uuid,
                    collector_host_id=None,
                    full_vllm_launch_command=None,
                    environment_snapshot_json=c_env,
                    completed_at=c_ts,
                )
                session.add(c_existing)
                session.flush()
                summary.runs_created += 1
            else:
                summary.runs_skipped += 1

            c_keys = _load_existing_dedup_keys(session, run_id)
            c_ts_min, c_ts_max = _ingest_telemetry_records(
                session=session,
                existing_keys=c_keys,
                pending=pending_samples,
                summary=summary,
                benchmark_id=run_id,
                group_id=run_id,
                records=exp_c_telem,
            )
            if c_existing.started_at is None and c_ts_min is not None:
                c_existing.started_at = c_ts_min
            if c_existing.completed_at is None and c_ts_max is not None:
                c_existing.completed_at = c_ts_max

            _ingest_prometheus_snapshot(
                session=session,
                existing_keys=c_keys,
                pending=pending_samples,
                summary=summary,
                benchmark_id=run_id,
                group_id=run_id,
                prom_text=run_entry.get("metrics_before"),
                phase="before",
                timestamp=c_ts_min or c_ts,
            )
            _ingest_prometheus_snapshot(
                session=session,
                existing_keys=c_keys,
                pending=pending_samples,
                summary=summary,
                benchmark_id=run_id,
                group_id=run_id,
                prom_text=run_entry.get("metrics_after"),
                phase="after",
                timestamp=c_ts,
            )
            _ingest_request_aggregates(
                session=session,
                existing_keys=c_keys,
                pending=pending_samples,
                summary=summary,
                benchmark_id=run_id,
                group_id=run_id,
                timestamp=c_ts,
                results=run_entry.get("results", []),
                elapsed_seconds=run_entry.get("elapsed_seconds"),
                aggregate_throughput_tps=run_entry.get("aggregate_throughput_tokens_per_second"),
            )

        if pending_samples:
            session.add_all(pending_samples)
        session.commit()
    except Exception:
        session.rollback()
        logger.exception("Colab artifact import failed and rolled back cleanly.")
        raise

    logger.info(
        "Colab artifact import completed: runs_created=%d runs_skipped=%d "
        "samples_inserted=%d duplicates_skipped=%d unavailable=%d rejected=%d",
        summary.runs_created,
        summary.runs_skipped,
        summary.metric_samples_inserted,
        summary.duplicate_samples_skipped,
        summary.unavailable_samples_recorded,
        summary.rejected_records,
    )
    return summary
