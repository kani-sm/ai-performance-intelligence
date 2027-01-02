"""Strict, CPU-testable importer for Nsight Compute (``ncu-parse``) DRAM bandwidth samples.

Evidence-safety guarantees (Stage 2A hardened):
- Treats input JSON strictly as immutable evidence; validates file existence,
  UTF-8 decoding, SHA-256 digest, and secret hygiene without logging secrets.
- Requires an existing target ``BenchmarkRun`` and exact ``benchmark_id`` agreement
  across every record (never silently rewrites IDs).
- Requires explicit ``gpu_uuid`` matching the target ``BenchmarkRun.gpu_uuid`` (and
  ``HardwareProfile.gpu_uuid`` when populated).
- Requires matching ``collector_host_id`` whenever ``BenchmarkRun.collector_host_id``
  is recorded on the target run.
- Validates metric name, unit (``GB/s``), source (``nsight_compute``), provenance
  (``MEASURED`` or ``UNAVAILABLE``), finite non-negative values, raw counter identity,
  kernel identity metadata, and an explicit measurement-method allowlist:
  - ``si_bytes_over_duration`` (verifies non-negative bytes, ``duration_s > 0``, and
    SI rate recomputation within ``1e-3 GB/s``)
  - ``direct_ncu_dram_bytes_per_second`` (verifies non-empty ``raw_unit`` and
    ``raw_metric_name == "dram__bytes.sum.per_second"``)
- Timestamp semantics:
  - Rejects naive timestamps on ``captured_at`` and every input record.
  - Rejects future timestamps exceeding ``now + MAX_FUTURE_SKEW_S`` (``300 s``).
  - ``inline_ncu``: requires ``started_at`` and ``completed_at`` and checks both
    ``captured_at`` and every per-record timestamp fall within
    ``[started_at - INLINE_TIMESTAMP_TOLERANCE_S, completed_at + INLINE_TIMESTAMP_TOLERANCE_S]``
    (``±5 s``).
  - ``offline_ncu_replay``: requires ``captured_at > completed_at`` when
    ``completed_at`` is recorded (otherwise ``>= started_at``), marks
    ``isolated_from_benchmark_timings=True``, and rejects per-record timestamps
    outside the allowed replay range (``> now + MAX_FUTURE_SKEW_S`` or preceding
    ``started_at``).
- Aggregation safety:
  - **Multi-kernel canonical aggregation is disabled** until the parser supplies
    verified execution-order, CUDA stream, and replay-pass evidence. Caller-supplied
    ``kernel_execution_model`` is recorded as informational metadata only and is
    **never** trusted as proof of sequential execution.
  - Individual per-kernel records are always preserved under
    ``dram_bandwidth_kernel_achieved_gbps`` for auditability.
  - A single-kernel canonical ``dram_bandwidth_achieved_gbps`` sample is emitted
    **only** when zero ``UNAVAILABLE`` records and only one distinct kernel
    invocation exist across the **entire capture** (persisted + incoming rows for
    the same ``source_csv_sha256``).
- Deduplication & canonical uniqueness:
  - Per-kernel identity key is
    ``(benchmark_id, source, source_csv_sha256, ncu_invocation_id, kernel_name)``
    so arbitrary label drift cannot silently create duplicate rows.
  - Exact re-imports (matching ``value``, ``provenance``, ``raw_metric_name``, and
    ``method``) are idempotent; any conflicting field raises ``NcuImportError``.
  - At most **one** canonical ``dram_bandwidth_achieved_gbps`` row is permitted per
    benchmark (a different ``source_csv_sha256`` raises ``NcuImportError``).
- Supports ``dry_run=True`` by default and atomic rollback on any error.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.core.enums import ProvenanceTag
from app.data.models import BenchmarkRun, MetricSample
from app.data.schemas import MetricSampleCreate
from app.measurement.colab_importer import ArtifactIntegrityError, _scan_text_for_secrets

CANONICAL_DRAM_BW_METRIC = "dram_bandwidth_achieved_gbps"
PER_KERNEL_DRAM_BW_METRIC = "dram_bandwidth_kernel_achieved_gbps"
EXPECTED_NCU_SOURCE = "nsight_compute"
EXPECTED_NCU_UNIT = "GB/s"
ALLOWED_NCU_PROVENANCE = frozenset({ProvenanceTag.MEASURED.value, ProvenanceTag.UNAVAILABLE.value})
ALLOWED_NCU_METHODS = frozenset({"si_bytes_over_duration", "direct_ncu_dram_bytes_per_second"})
INLINE_TIMESTAMP_TOLERANCE_S = 5.0
MAX_FUTURE_SKEW_S = 300.0
_FORBIDDEN_RAW_SUBSTRINGS = (
    "memory_util",
    "nvml",
    "dram_active",
    "vram",
    "fb_used",
)
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_DERIVED_BW_TOL_GBPS = 1e-3

CaptureMode = Literal["inline_ncu", "offline_ncu_replay"]
KernelExecutionModel = Literal["unverified", "single_invocation", "non_overlapping_sequential"]


class NcuImportError(ValueError):
    """Raised when NCU DRAM bandwidth evidence fails integrity or attribution checks."""


class NcuImportSummary(BaseModel):
    """Deterministic summary returned by ``import_ncu_dram_bandwidth_json()``."""

    model_config = ConfigDict(extra="forbid")

    benchmark_id: str
    dry_run: bool
    capture_mode: CaptureMode
    gpu_uuid: str
    artifact_sha256: str
    source_csv_sha256: str
    records_read: int = Field(ge=0, default=0)
    per_kernel_inserted: int = Field(ge=0, default=0)
    unavailable_recorded: int = Field(ge=0, default=0)
    duplicates_skipped: int = Field(ge=0, default=0)
    aggregate_emitted: bool = False
    aggregate_inserted: bool = False
    aggregate_value_gbps: float | None = None
    aggregate_method: str | None = None
    aggregate_skipped_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)


def _sha256_hex(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _parse_tz_aware_dt(raw: str | datetime | None, field_name: str) -> datetime:
    if isinstance(raw, datetime):
        dt = raw
    elif isinstance(raw, str) and raw.strip():
        try:
            dt = datetime.fromisoformat(raw.strip())
        except ValueError as exc:
            raise NcuImportError(f"Invalid ISO-8601 timestamp for {field_name}: {raw!r}") from exc
    else:
        raise NcuImportError(f"Missing required timestamp for {field_name}")
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise NcuImportError(f"Timestamp for {field_name} must include timezone offset: {dt!r}")
    return dt


def _coerce_db_dt_utc(dt: datetime) -> datetime:
    """Normalize SQLite-returned naive datetimes (stored as UTC) without weakening input checks."""
    return dt if (dt.tzinfo is not None and dt.utcoffset() is not None) else dt.replace(tzinfo=UTC)


def _ensure_sha256(value: str | None, field_name: str) -> str:
    if not value or not isinstance(value, str) or not _SHA256_RE.match(value.strip()):
        raise NcuImportError(f"{field_name} must be a 64-character hex SHA-256 digest.")
    return value.strip().lower()


def _is_forbidden_raw_metric(raw_metric_name: str | None) -> bool:
    if not raw_metric_name:
        return False
    low = raw_metric_name.strip().lower()
    return any(tok in low for tok in _FORBIDDEN_RAW_SUBSTRINGS)


def _validate_numeric_non_negative(val: Any, field_name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise NcuImportError(f"Expected finite numeric {field_name}, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise NcuImportError(f"Expected finite non-negative {field_name}, got {val!r}")
    return fval


def _per_kernel_identity_key(
    *,
    benchmark_id: str,
    source_csv_sha256: str,
    ncu_invocation_id: str,
    kernel_name: str,
) -> tuple[str, str, str, str, str]:
    """Stable per-kernel identity independent of auxiliary label drift."""
    return (
        benchmark_id,
        EXPECTED_NCU_SOURCE,
        source_csv_sha256,
        ncu_invocation_id,
        kernel_name,
    )


def _validate_benchmark_and_gpu_identity(
    session: Session,
    *,
    target_benchmark_id: str,
    gpu_uuid: str,
    collector_host_id: str | None,
) -> BenchmarkRun:
    clean_uuid = gpu_uuid.strip() if isinstance(gpu_uuid, str) else ""
    if not clean_uuid:
        raise NcuImportError("Explicit gpu_uuid is required for NCU evidence import.")

    run = session.get(BenchmarkRun, target_benchmark_id)
    if run is None:
        raise NcuImportError(f"Target BenchmarkRun not found: {target_benchmark_id}")

    if not run.gpu_uuid:
        raise NcuImportError(
            f"Target BenchmarkRun {target_benchmark_id} has no recorded gpu_uuid; "
            "refusing unattributed NCU attachment."
        )
    if run.gpu_uuid.strip() != clean_uuid:
        raise NcuImportError(
            f"GPU UUID mismatch for {target_benchmark_id}: expected {run.gpu_uuid}, "
            f"got {clean_uuid}"
        )

    hw_uuid = run.hardware_profile.gpu_uuid if run.hardware_profile else None
    if hw_uuid and hw_uuid.strip() != clean_uuid:
        raise NcuImportError(
            f"HardwareProfile GPU UUID mismatch for {target_benchmark_id}: "
            f"expected {hw_uuid}, got {clean_uuid}"
        )

    # Enforce collector_host_id consistency whenever recorded on the target run.
    clean_host = collector_host_id.strip() if isinstance(collector_host_id, str) else ""
    if run.collector_host_id:
        if not clean_host:
            raise NcuImportError(
                f"collector_host_id is required because BenchmarkRun {target_benchmark_id} "
                f"records collector_host_id={run.collector_host_id!r}."
            )
        if clean_host != run.collector_host_id.strip():
            raise NcuImportError(
                f"collector_host_id mismatch for {target_benchmark_id}: "
                f"expected {run.collector_host_id}, got {clean_host}"
            )
    return run


def _validate_capture_timestamp(
    run: BenchmarkRun,
    *,
    captured_at: datetime,
    capture_mode: CaptureMode,
    reference_now: datetime,
    inline_tolerance_s: float = INLINE_TIMESTAMP_TOLERANCE_S,
) -> dict[str, str | None]:
    max_allowed = reference_now + timedelta(seconds=MAX_FUTURE_SKEW_S)
    if captured_at > max_allowed:
        raise NcuImportError(
            f"captured_at ({captured_at.isoformat()}) exceeds allowed future clock skew "
            f"({MAX_FUTURE_SKEW_S:.0f}s beyond {reference_now.isoformat()})."
        )

    start_dt = _coerce_db_dt_utc(run.started_at) if run.started_at else None
    end_dt = _coerce_db_dt_utc(run.completed_at) if run.completed_at else None
    window = {
        "started_at": start_dt.isoformat() if start_dt else None,
        "completed_at": end_dt.isoformat() if end_dt else None,
    }
    if capture_mode == "inline_ncu":
        if start_dt is None or end_dt is None:
            raise NcuImportError(
                "inline_ncu capture requires target BenchmarkRun started_at and completed_at "
                "to verify timestamp containment."
            )
        tol = timedelta(seconds=max(0.0, inline_tolerance_s))
        if captured_at < (start_dt - tol) or captured_at > (end_dt + tol):
            raise NcuImportError(
                f"inline_ncu captured_at ({captured_at.isoformat()}) falls outside "
                f"BenchmarkRun window [{start_dt.isoformat()}, {end_dt.isoformat()}] "
                f"(tolerance=±{inline_tolerance_s:.1f}s)."
            )
    else:
        # Offline replay must not misrepresent the original benchmark execution period.
        if end_dt is not None and captured_at <= end_dt:
            raise NcuImportError(
                f"offline_ncu_replay captured_at ({captured_at.isoformat()}) must follow "
                f"BenchmarkRun.completed_at ({end_dt.isoformat()})."
            )
        if end_dt is None and start_dt is not None and captured_at < start_dt:
            raise NcuImportError(
                f"offline_ncu_replay captured_at ({captured_at.isoformat()}) precedes "
                f"BenchmarkRun.started_at ({start_dt.isoformat()})."
            )
    return window


def _validate_record_timestamp(
    rec_dt: datetime,
    *,
    field_name: str,
    run: BenchmarkRun,
    capture_mode: CaptureMode,
    reference_now: datetime,
    inline_tolerance_s: float,
) -> None:
    max_allowed = reference_now + timedelta(seconds=MAX_FUTURE_SKEW_S)
    if rec_dt > max_allowed:
        raise NcuImportError(
            f"{field_name} ({rec_dt.isoformat()}) exceeds allowed future clock skew "
            f"({MAX_FUTURE_SKEW_S:.0f}s beyond {reference_now.isoformat()})."
        )
    start_dt = _coerce_db_dt_utc(run.started_at) if run.started_at else None
    end_dt = _coerce_db_dt_utc(run.completed_at) if run.completed_at else None
    if capture_mode == "inline_ncu":
        assert start_dt is not None and end_dt is not None
        tol = timedelta(seconds=max(0.0, inline_tolerance_s))
        if rec_dt < (start_dt - tol) or rec_dt > (end_dt + tol):
            raise NcuImportError(
                f"inline_ncu {field_name} ({rec_dt.isoformat()}) falls outside "
                f"BenchmarkRun window [{start_dt.isoformat()}, {end_dt.isoformat()}] "
                f"(tolerance=±{inline_tolerance_s:.1f}s)."
            )
    elif start_dt is not None and rec_dt < start_dt:
        raise NcuImportError(
            f"offline_ncu_replay {field_name} ({rec_dt.isoformat()}) precedes "
            f"BenchmarkRun.started_at ({start_dt.isoformat()})."
        )


def _build_common_labels(
    *,
    base_labels: dict[str, Any],
    artifact_sha256: str,
    source_csv_sha256: str,
    capture_mode: CaptureMode,
    captured_at: datetime,
    gpu_uuid: str,
    collector_host_id: str | None,
    run: BenchmarkRun,
    benchmark_window: dict[str, str | None],
    record_role: str,
) -> dict[str, Any]:
    merged = dict(base_labels)
    merged.update(
        {
            "artifact_sha256": artifact_sha256,
            "source_csv_sha256": source_csv_sha256,
            "capture_mode": capture_mode,
            "captured_at": captured_at.isoformat(),
            "isolated_from_benchmark_timings": capture_mode == "offline_ncu_replay",
            "gpu_uuid": gpu_uuid,
            "collector_host_id": (
                collector_host_id.strip() if collector_host_id else run.collector_host_id
            ),
            "benchmark_id": run.id,
            "repetition_group_id": run.repetition_group_id,
            "repetition_index": run.repetition_index,
            "benchmark_window": benchmark_window,
            "record_role": record_role,
        }
    )
    return merged


def _evaluate_single_kernel_canonical(
    *,
    capture_has_unavailable: bool,
    capture_measured_records: list[dict[str, Any]],
    kernel_execution_model: KernelExecutionModel,
    peak_bw_gbps: float | None,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Return ``(aggregate_spec, aggregation_method, skipped_reason)``.

    Exact Stage 2A hardened semantics:
    - Multi-kernel canonical aggregation is **disabled** until the NCU parser provides
      verified execution-order, CUDA stream, and replay-pass evidence. Caller-supplied
      ``kernel_execution_model`` is NEVER trusted as proof of sequential execution.
    - If **any** record for the capture (persisted or incoming for the same
      ``source_csv_sha256``) is ``UNAVAILABLE``, no canonical aggregate is emitted.
    - Emits ``dram_bandwidth_achieved_gbps`` **only** for a complete single-kernel
      capture (exactly one ``MEASURED`` invocation and zero ``UNAVAILABLE`` records).
    """
    if capture_has_unavailable:
        return None, None, "incomplete_capture_contains_unavailable_records"
    if not capture_measured_records:
        return None, None, "no_measured_records"
    if len(capture_measured_records) > 1:
        return None, None, "multi_kernel_aggregation_disabled_missing_execution_evidence"

    only = capture_measured_records[0]
    val = float(only["value"])
    if peak_bw_gbps is not None and peak_bw_gbps > 0 and val > peak_bw_gbps:
        raise NcuImportError(
            f"Measured DRAM bandwidth ({val} GB/s) exceeds HardwareProfile "
            f"peak_memory_bandwidth_gbps ({peak_bw_gbps} GB/s)."
        )
    return (
        {
            "value": val,
            "raw_metric_name": only["raw_metric_name"],
            "extra_labels": {
                "aggregation_method": "single_kernel_invocation",
                "caller_declared_execution_model": kernel_execution_model,
                "kernel_count": 1,
                "ncu_invocation_id": only["labels_json"]["ncu_invocation_id"],
                "kernel_name": only["labels_json"]["kernel_name"],
                "method": only["labels_json"]["method"],
                "scope_complete": True,
            },
        },
        "single_kernel_invocation",
        None,
    )


def import_ncu_dram_bandwidth_json(
    session: Session,
    *,
    json_path: Path,
    target_benchmark_id: str,
    gpu_uuid: str,
    source_csv_sha256: str,
    captured_at: datetime | str,
    capture_mode: CaptureMode = "offline_ncu_replay",
    kernel_execution_model: KernelExecutionModel = "unverified",
    collector_host_id: str | None = None,
    dry_run: bool = True,
    inline_tolerance_s: float = INLINE_TIMESTAMP_TOLERANCE_S,
    now: datetime | None = None,
) -> NcuImportSummary:
    """Validate and optionally persist ``ncu-parse`` DRAM bandwidth JSON samples.

    Defaults to ``dry_run=True`` so callers must opt in to database mutation.
    ``now`` allows deterministic future-clock-skew testing; defaults to UTC now.
    """
    path = Path(json_path)
    if not path.is_file():
        raise NcuImportError(f"NCU JSON artifact not found: {path}")

    raw_bytes = path.read_bytes()
    artifact_sha256 = _sha256_hex(raw_bytes)
    csv_sha256 = _ensure_sha256(source_csv_sha256, "source_csv_sha256")
    captured_dt = _parse_tz_aware_dt(captured_at, "captured_at")
    reference_now = _parse_tz_aware_dt(now, "now") if now is not None else datetime.now(UTC)

    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise NcuImportError(f"NCU JSON artifact is not valid UTF-8: {path}") from exc
    try:
        _scan_text_for_secrets(raw_text, path.name)
    except ArtifactIntegrityError as exc:
        raise NcuImportError(str(exc)) from exc

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise NcuImportError(f"Invalid JSON in NCU artifact {path.name}: {exc}") from exc
    if not isinstance(payload, list) or not payload:
        raise NcuImportError("NCU JSON artifact must be a non-empty JSON array of sample objects.")

    run = _validate_benchmark_and_gpu_identity(
        session,
        target_benchmark_id=target_benchmark_id,
        gpu_uuid=gpu_uuid,
        collector_host_id=collector_host_id,
    )
    clean_gpu_uuid = gpu_uuid.strip()
    benchmark_window = _validate_capture_timestamp(
        run,
        captured_at=captured_dt,
        capture_mode=capture_mode,
        reference_now=reference_now,
        inline_tolerance_s=inline_tolerance_s,
    )
    peak_bw = run.hardware_profile.peak_memory_bandwidth_gbps if run.hardware_profile else None

    validated_records: list[dict[str, Any]] = []
    seen_invocations: set[tuple[str, str]] = set()
    for idx, item in enumerate(payload):
        if not isinstance(item, dict):
            raise NcuImportError(f"NCU record {idx} must be a JSON object.")

        bench_id = item.get("benchmark_id")
        if bench_id != target_benchmark_id:
            raise NcuImportError(
                f"NCU record {idx} benchmark_id mismatch: expected {target_benchmark_id!r}, "
                f"got {bench_id!r}"
            )
        if item.get("metric_name") != CANONICAL_DRAM_BW_METRIC:
            raise NcuImportError(
                f"NCU record {idx} unexpected metric_name: {item.get('metric_name')!r}"
            )
        if item.get("unit") != EXPECTED_NCU_UNIT:
            raise NcuImportError(
                f"NCU record {idx} invalid unit {item.get('unit')!r}; "
                f"expected {EXPECTED_NCU_UNIT!r}"
            )
        if item.get("source") != EXPECTED_NCU_SOURCE:
            raise NcuImportError(
                f"NCU record {idx} unexpected source {item.get('source')!r}; "
                f"expected {EXPECTED_NCU_SOURCE!r}"
            )
        prov = item.get("provenance")
        if prov not in ALLOWED_NCU_PROVENANCE:
            raise NcuImportError(
                f"NCU record {idx} disallowed provenance {prov!r}; "
                f"expected one of {sorted(ALLOWED_NCU_PROVENANCE)}"
            )
        raw_metric_name = item.get("raw_metric_name")
        if _is_forbidden_raw_metric(raw_metric_name):
            raise NcuImportError(
                f"NCU record {idx} uses forbidden non-bandwidth raw_metric_name: "
                f"{raw_metric_name!r}"
            )
        labels = item.get("labels_json")
        if not isinstance(labels, dict):
            raise NcuImportError(f"NCU record {idx} missing required dict labels_json.")

        rec_dt = _parse_tz_aware_dt(item.get("timestamp"), f"record[{idx}].timestamp")
        _validate_record_timestamp(
            rec_dt,
            field_name=f"record[{idx}].timestamp",
            run=run,
            capture_mode=capture_mode,
            reference_now=reference_now,
            inline_tolerance_s=inline_tolerance_s,
        )

        val = item.get("value")
        inv_id_raw = labels.get("ncu_invocation_id")
        kernel_name_raw = labels.get("kernel_name")
        if prov == ProvenanceTag.MEASURED.value:
            if not raw_metric_name or not isinstance(raw_metric_name, str):
                raise NcuImportError(f"MEASURED NCU record {idx} missing raw_metric_name.")
            if not inv_id_raw or not kernel_name_raw:
                raise NcuImportError(
                    f"MEASURED NCU record {idx} missing ncu_invocation_id or kernel_name."
                )
            method = labels.get("method")
            if method not in ALLOWED_NCU_METHODS:
                raise NcuImportError(
                    f"MEASURED NCU record {idx} unsupported or missing measurement method: "
                    f"{method!r}; allowed={sorted(ALLOWED_NCU_METHODS)}"
                )
            inv_pair = (str(inv_id_raw), str(kernel_name_raw))
            if inv_pair in seen_invocations:
                raise NcuImportError(
                    f"Duplicate (ncu_invocation_id, kernel_name) inside NCU JSON: {inv_pair}"
                )
            seen_invocations.add(inv_pair)

            fval = _validate_numeric_non_negative(val, f"record[{idx}].value")
            if peak_bw is not None and peak_bw > 0 and fval > peak_bw:
                raise NcuImportError(
                    f"NCU record {idx} value ({fval} GB/s) exceeds HardwareProfile "
                    f"peak_memory_bandwidth_gbps ({peak_bw} GB/s)."
                )
            if method == "si_bytes_over_duration":
                r_b = _validate_numeric_non_negative(
                    labels.get("raw_read_bytes"), f"record[{idx}].labels_json.raw_read_bytes"
                )
                w_b = _validate_numeric_non_negative(
                    labels.get("raw_write_bytes"), f"record[{idx}].labels_json.raw_write_bytes"
                )
                d_s = _validate_numeric_non_negative(
                    labels.get("duration_s"), f"record[{idx}].labels_json.duration_s"
                )
                if d_s <= 0.0:
                    raise NcuImportError(f"NCU record {idx} duration_s must be > 0, got {d_s!r}")
                recomputed = (r_b + w_b) / (d_s * 1e9)
                if abs(recomputed - fval) > _DERIVED_BW_TOL_GBPS:
                    raise NcuImportError(
                        f"NCU record {idx} value ({fval}) disagrees with derived SI rate "
                        f"({recomputed:.6f} GB/s)."
                    )
            elif method == "direct_ncu_dram_bytes_per_second":
                if raw_metric_name != "dram__bytes.sum.per_second":
                    raise NcuImportError(
                        f"NCU record {idx} direct method requires "
                        f"raw_metric_name='dram__bytes.sum.per_second', got {raw_metric_name!r}"
                    )
                raw_unit = labels.get("raw_unit")
                if not isinstance(raw_unit, str) or not raw_unit.strip():
                    raise NcuImportError(
                        f"NCU record {idx} direct method requires non-empty labels_json.raw_unit."
                    )
            val_out: float | None = fval
        else:
            if val is not None:
                raise NcuImportError(
                    f"UNAVAILABLE NCU record {idx} must have value=None, got {val!r}."
                )
            val_out = None

        validated_records.append(
            {
                "benchmark_id": target_benchmark_id,
                "metric_name": PER_KERNEL_DRAM_BW_METRIC,
                "value": val_out,
                "unit": EXPECTED_NCU_UNIT,
                "provenance": prov,
                "raw_metric_name": raw_metric_name,
                "labels_json": _build_common_labels(
                    base_labels={**labels, "original_metric_name": CANONICAL_DRAM_BW_METRIC},
                    artifact_sha256=artifact_sha256,
                    source_csv_sha256=csv_sha256,
                    capture_mode=capture_mode,
                    captured_at=captured_dt,
                    gpu_uuid=clean_gpu_uuid,
                    collector_host_id=collector_host_id,
                    run=run,
                    benchmark_window=benchmark_window,
                    record_role=(
                        "per_kernel"
                        if prov == ProvenanceTag.MEASURED.value
                        else "per_kernel_unavailable"
                    ),
                ),
            }
        )

    existing_rows = (
        session.query(MetricSample)
        .filter_by(benchmark_id=target_benchmark_id, source=EXPECTED_NCU_SOURCE)
        .all()
    )
    existing_per_kernel: dict[tuple[str, str, str, str, str], MetricSample] = {}
    existing_canonicals: list[MetricSample] = []
    for row in existing_rows:
        lbl = row.labels_json if isinstance(row.labels_json, dict) else {}
        if row.metric_name == PER_KERNEL_DRAM_BW_METRIC:
            pkey = _per_kernel_identity_key(
                benchmark_id=row.benchmark_id,
                source_csv_sha256=str(lbl.get("source_csv_sha256") or ""),
                ncu_invocation_id=str(lbl.get("ncu_invocation_id") or ""),
                kernel_name=str(lbl.get("kernel_name") or ""),
            )
            existing_per_kernel[pkey] = row
        elif row.metric_name == CANONICAL_DRAM_BW_METRIC:
            existing_canonicals.append(row)

    if len(existing_canonicals) > 1:
        raise NcuImportError(
            f"BenchmarkRun {target_benchmark_id} already contains multiple canonical "
            f"{CANONICAL_DRAM_BW_METRIC} rows; refusing further imports until resolved."
        )

    warnings: list[str] = []
    if capture_mode == "offline_ncu_replay":
        warnings.append(
            "Offline NCU replay evidence is isolated from benchmark latency and throughput timings."
        )

    # Check incoming per-kernel rows against persisted identity keys (no label-drift duplicates).
    to_insert: list[MetricSample] = []
    per_kernel_inserted = 0
    unavailable_recorded = 0
    duplicates_skipped = 0
    capture_records_by_key: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}

    for pkey, row in existing_per_kernel.items():
        if pkey[2] == csv_sha256:
            capture_records_by_key[pkey] = {
                "value": row.value,
                "provenance": row.provenance,
                "raw_metric_name": row.raw_metric_name,
                "labels_json": row.labels_json if isinstance(row.labels_json, dict) else {},
            }

    for rec in validated_records:
        rlbl = rec["labels_json"]
        pkey = _per_kernel_identity_key(
            benchmark_id=rec["benchmark_id"],
            source_csv_sha256=csv_sha256,
            ncu_invocation_id=str(rlbl.get("ncu_invocation_id") or ""),
            kernel_name=str(rlbl.get("kernel_name") or ""),
        )
        if pkey in existing_per_kernel:
            prev_row = existing_per_kernel[pkey]
            prev_lbl = prev_row.labels_json if isinstance(prev_row.labels_json, dict) else {}
            val_mismatch = (prev_row.value is None) != (rec["value"] is None) or (
                prev_row.value is not None
                and rec["value"] is not None
                and not math.isclose(prev_row.value, rec["value"], abs_tol=1e-6)
            )
            if (
                val_mismatch
                or prev_row.provenance != rec["provenance"]
                or (prev_row.raw_metric_name or "") != (rec["raw_metric_name"] or "")
                or prev_lbl.get("method") != rlbl.get("method")
            ):
                raise NcuImportError(
                    f"Conflicting duplicate per-kernel NCU sample for "
                    f"{rlbl.get('ncu_invocation_id')}/{rlbl.get('kernel_name')}: "
                    f"existing=(val={prev_row.value}, prov={prev_row.provenance}, "
                    f"raw={prev_row.raw_metric_name}, method={prev_lbl.get('method')}), "
                    f"incoming=(val={rec['value']}, prov={rec['provenance']}, "
                    f"raw={rec['raw_metric_name']}, method={rlbl.get('method')})"
                )
            duplicates_skipped += 1
            continue

        sample_schema = MetricSampleCreate(
            benchmark_id=rec["benchmark_id"],
            metric_name=rec["metric_name"],
            value=rec["value"],
            unit=rec["unit"],
            timestamp=captured_dt,
            source=EXPECTED_NCU_SOURCE,
            provenance=ProvenanceTag(rec["provenance"]),
            labels_json=rlbl,
            raw_metric_name=rec["raw_metric_name"],
        )
        dump = sample_schema.model_dump(mode="python")
        dump["provenance"] = sample_schema.provenance.value
        to_insert.append(MetricSample(**dump))
        capture_records_by_key[pkey] = rec
        if sample_schema.provenance == ProvenanceTag.UNAVAILABLE:
            unavailable_recorded += 1
        else:
            per_kernel_inserted += 1

    # Evaluate canonical eligibility over ALL records for this capture (persisted + incoming).
    all_capture_records = list(capture_records_by_key.values())
    capture_has_unavailable = any(
        r["provenance"] == ProvenanceTag.UNAVAILABLE.value for r in all_capture_records
    )
    capture_measured_records = [
        r for r in all_capture_records if r["provenance"] == ProvenanceTag.MEASURED.value
    ]

    existing_canonical = existing_canonicals[0] if existing_canonicals else None
    if existing_canonical is not None:
        ec_lbl = (
            existing_canonical.labels_json
            if isinstance(existing_canonical.labels_json, dict)
            else {}
        )
        ec_csv_sha = str(ec_lbl.get("source_csv_sha256") or "")
        if ec_csv_sha != csv_sha256:
            raise NcuImportError(
                f"Conflicting canonical NCU aggregate for {target_benchmark_id}: "
                f"benchmark already has canonical {CANONICAL_DRAM_BW_METRIC} from "
                f"source_csv_sha256={ec_csv_sha!r}, refusing second capture {csv_sha256!r}."
            )
        # Same capture received a new UNAVAILABLE or second kernel after canonical already existed.
        if capture_has_unavailable or len(capture_measured_records) > 1:
            raise NcuImportError(
                f"Existing canonical NCU aggregate for {target_benchmark_id} "
                f"(source_csv_sha256={csv_sha256}) conflicts with incomplete or "
                "multi-kernel records added for the same capture."
            )

    agg_spec, agg_method, agg_skipped_reason = _evaluate_single_kernel_canonical(
        capture_has_unavailable=capture_has_unavailable,
        capture_measured_records=capture_measured_records,
        kernel_execution_model=kernel_execution_model,
        peak_bw_gbps=peak_bw,
    )
    if kernel_execution_model == "non_overlapping_sequential" and len(capture_measured_records) > 1:
        warnings.append(
            "Caller-supplied kernel_execution_model='non_overlapping_sequential' was not "
            "trusted as proof of sequential execution; multi-kernel aggregation is disabled."
        )
    if agg_skipped_reason:
        warnings.append(f"Canonical aggregate not emitted: {agg_skipped_reason}.")

    aggregate_inserted = False
    if agg_spec is not None and agg_method is not None:
        if existing_canonical is not None:
            ec_lbl = (
                existing_canonical.labels_json
                if isinstance(existing_canonical.labels_json, dict)
                else {}
            )
            prev_agg = existing_canonical.value
            cur_agg = agg_spec["value"]
            if (
                prev_agg is None
                or not math.isclose(prev_agg, cur_agg, abs_tol=1e-6)
                or (existing_canonical.raw_metric_name or "") != (agg_spec["raw_metric_name"] or "")
                or ec_lbl.get("aggregation_method") != agg_method
            ):
                raise NcuImportError(
                    f"Conflicting duplicate canonical NCU aggregate for {target_benchmark_id}: "
                    f"existing={prev_agg}, incoming={cur_agg}"
                )
            duplicates_skipped += 1
        else:
            agg_labels = _build_common_labels(
                base_labels=agg_spec["extra_labels"],
                artifact_sha256=artifact_sha256,
                source_csv_sha256=csv_sha256,
                capture_mode=capture_mode,
                captured_at=captured_dt,
                gpu_uuid=clean_gpu_uuid,
                collector_host_id=collector_host_id,
                run=run,
                benchmark_window=benchmark_window,
                record_role="canonical_aggregate",
            )
            agg_schema = MetricSampleCreate(
                benchmark_id=target_benchmark_id,
                metric_name=CANONICAL_DRAM_BW_METRIC,
                value=agg_spec["value"],
                unit=EXPECTED_NCU_UNIT,
                timestamp=captured_dt,
                source=EXPECTED_NCU_SOURCE,
                provenance=ProvenanceTag.MEASURED,
                labels_json=agg_labels,
                raw_metric_name=agg_spec["raw_metric_name"],
            )
            agg_dump = agg_schema.model_dump(mode="python")
            agg_dump["provenance"] = agg_schema.provenance.value
            to_insert.append(MetricSample(**agg_dump))
            aggregate_inserted = True

    summary = NcuImportSummary(
        benchmark_id=target_benchmark_id,
        dry_run=dry_run,
        capture_mode=capture_mode,
        gpu_uuid=clean_gpu_uuid,
        artifact_sha256=artifact_sha256,
        source_csv_sha256=csv_sha256,
        records_read=len(validated_records),
        per_kernel_inserted=0 if dry_run else per_kernel_inserted,
        unavailable_recorded=0 if dry_run else unavailable_recorded,
        duplicates_skipped=duplicates_skipped,
        aggregate_emitted=agg_spec is not None,
        aggregate_inserted=False if dry_run else aggregate_inserted,
        aggregate_value_gbps=agg_spec["value"] if agg_spec is not None else None,
        aggregate_method=agg_method,
        aggregate_skipped_reason=agg_skipped_reason,
        warnings=warnings,
    )
    if dry_run:
        summary.warnings.append("dry_run=True: no database rows were inserted.")
        return summary

    try:
        if to_insert:
            session.add_all(to_insert)
        session.commit()
    except Exception:
        session.rollback()
        raise

    return summary
