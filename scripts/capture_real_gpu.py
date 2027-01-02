#!/usr/bin/env python3
"""Real NVIDIA GPU trace capture, scenario evaluation, validation, and SQLite import.

This script refuses to fabricate observations or substitute synthetic data.
Executing live scenarios (Run A through Run F) requires:
  - A live vLLM server (/health, /version, /metrics, /v1/chat/completions)
  - Explicit co-location confirmation (--confirm-colocation)
  - Real NVML GPU visibility on the same physical host (unless --allow-cpu-smoke
    is explicitly passed solely for non-GPU debugging, which tags GPU signals UNAVAILABLE)

Portable JSON archives are saved under ``data/traces/``.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import io
import json
import math
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import (
    DEFAULT_DATABASE_URL,
    DEFAULT_SQLITE_DB_PATH,
    resolve_database_url,
)
from app.core.enums import (
    ArrivalProcess,
    CacheControlPolicy,
    ExecutionMode,
    FindingStatus,
    OverloadPolicy,
    ProvenanceTag,
)
from app.core.security import validate_launch_command_no_secrets
from app.data.database import create_db_engine
from app.data.models import (
    Base,
    BenchmarkRun,
    HardwareProfile,
    MetricSample,
    ModelSpec,
    Workload,
)
from app.data.schemas import (
    BenchmarkRunCreate,
    HardwareProfileCreate,
    MetricSampleCreate,
    ModelSpecCreate,
    WorkloadCreate,
)
from app.intelligence.diagnostics import run_diagnostic_suite
from app.measurement import (
    BenchmarkRunConfig,
    BenchmarkRunner,
    HardwareDiscoveryCollector,
    RequestInvocation,
    RequestObservation,
    TelemetrySampler,
    VLLMAdapter,
    build_metric_availability_report,
    discover_model_spec,
    discover_model_spec_from_files,
    verify_gpu_colocation,
)
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import Session

TRACES_DIR = REPO_ROOT / "data" / "traces"
SCHEMA_VERSION = "1.0.0"

SCENARIO_IDS = (
    "run_a_healthy_baseline",
    "run_b_kv_cache_pressure",
    "run_c_decode_batch_sweep",
    "run_d_queueing_saturation",
    "run_e_negative_control",
    "run_f_optimized_candidate",
)


_FORBIDDEN_NCU_METRICS = frozenset(
    {
        "gpu_nvml_memory_controller_utilization_pct",
        "nvml_memory_utilization",
        "memory_util_percent",
        "gpu_dcgm_dram_active_ratio",
        "dcgm_dram_active",
        "gpu_vram_utilization_pct",
    }
)

_BYTE_UNIT_FACTORS: dict[str, float] = {
    "byte": 1.0,
    "bytes": 1.0,
    "b": 1.0,
    "kbyte": 1e3,
    "kbytes": 1e3,
    "kb": 1e3,
    "mbyte": 1e6,
    "mbytes": 1e6,
    "mb": 1e6,
    "gbyte": 1e9,
    "gbytes": 1e9,
    "gb": 1e9,
    "tbyte": 1e12,
    "tbytes": 1e12,
    "tb": 1e12,
}

_TIME_UNIT_SECONDS: dict[str, float] = {
    "ns": 1e-9,
    "nsecond": 1e-9,
    "nanosecond": 1e-9,
    "us": 1e-6,
    "usecond": 1e-6,
    "microsecond": 1e-6,
    "ms": 1e-3,
    "msecond": 1e-3,
    "millisecond": 1e-3,
    "s": 1.0,
    "sec": 1.0,
    "second": 1.0,
}

_BW_UNIT_GBPS: dict[str, float] = {
    "byte/s": 1e-9,
    "byte/second": 1e-9,
    "bytes/s": 1e-9,
    "b/s": 1e-9,
    "kbyte/s": 1e-6,
    "kbyte/second": 1e-6,
    "kb/s": 1e-6,
    "mbyte/s": 1e-3,
    "mbyte/second": 1e-3,
    "mb/s": 1e-3,
    "gbyte/s": 1.0,
    "gbyte/second": 1.0,
    "gb/s": 1.0,
    "tbyte/s": 1e3,
    "tbyte/second": 1e3,
    "tb/s": 1e3,
}


def _try_import_psutil() -> Any | None:
    try:
        return importlib.import_module("psutil")
    except ImportError:
        return None


def discover_process_tree_pids(
    root_pid: int | None,
    *,
    psutil_module: Any | None = None,
) -> dict[str, Any]:
    """Recursively discover managed PIDs rooted at ``root_pid`` without guessing.

    Safely handles ``NoSuchProcess``, ``AccessDenied``, and missing ``psutil``.
    Never classifies unrelated processes as managed.
    """
    if root_pid is None:
        return {
            "root_pid": None,
            "descendant_pids": [],
            "managed_pids": [],
            "psutil_available": False,
            "warnings": ["No --vllm-pid supplied; cannot build process tree."],
        }

    ps = psutil_module if psutil_module is not None else _try_import_psutil()
    if ps is None:
        return {
            "root_pid": root_pid,
            "descendant_pids": [],
            "managed_pids": [root_pid],
            "psutil_available": False,
            "warnings": [
                (
                    "psutil is not installed; only root --vllm-pid can be checked against NVML. "
                    "If vLLM spawns a child worker holding the CUDA context, install psutil or "
                    "pass the GPU-owning worker PID explicitly."
                )
            ],
        }

    no_such_exc = getattr(ps, "NoSuchProcess", LookupError)
    access_denied_exc = getattr(ps, "AccessDenied", PermissionError)
    warnings: list[str] = []
    descendants: list[int] = []

    try:
        root_proc = ps.Process(root_pid)
        children = root_proc.children(recursive=True)
        for child in children:
            try:
                descendants.append(int(child.pid))
            except (no_such_exc, access_denied_exc):
                warnings.append(
                    "Encountered inaccessible or exited child process during scan."
                )
    except no_such_exc:
        warnings.append(f"Process {root_pid} not found while scanning process tree.")
    except access_denied_exc:
        warnings.append(
            f"AccessDenied reading descendants of PID {root_pid}; only root PID checked."
        )

    unique_descendants = sorted(set(descendants) - {root_pid})
    managed = sorted({root_pid, *unique_descendants})
    return {
        "root_pid": root_pid,
        "descendant_pids": unique_descendants,
        "managed_pids": managed,
        "psutil_available": True,
        "warnings": warnings,
    }


def _extract_endpoint_port(endpoint_url: str | None) -> int | None:
    if not endpoint_url:
        return None
    parsed = urlparse(endpoint_url)
    if parsed.port is not None:
        return parsed.port
    if parsed.scheme == "https":
        return 443
    if parsed.scheme == "http":
        return 80
    return None


def check_listening_port_owner(
    pids: Sequence[int],
    endpoint_url: str | None,
    *,
    psutil_module: Any | None = None,
) -> dict[str, Any]:
    """Best-effort check whether any PID in ``pids`` owns the listening port of ``endpoint_url``.

    Advisory diagnostic only — NEVER replaces explicit ``--confirm-colocation`` or proves
    a loopback URL is not tunneled.
    """
    port = _extract_endpoint_port(endpoint_url)
    if port is None or not pids:
        return {
            "status": "UNAVAILABLE",
            "port": port,
            "owner_pids": [],
            "warnings": [
                "Listening-socket ownership check skipped (missing port or PIDs)."
            ],
        }

    ps = psutil_module if psutil_module is not None else _try_import_psutil()
    if ps is None:
        return {
            "status": "UNAVAILABLE",
            "port": port,
            "owner_pids": [],
            "warnings": [
                "psutil unavailable; listening-socket ownership check skipped."
            ],
        }

    no_such_exc = getattr(ps, "NoSuchProcess", LookupError)
    access_denied_exc = getattr(ps, "AccessDenied", PermissionError)
    listen_status = getattr(ps, "CONN_LISTEN", "LISTEN")
    owner_pids: list[int] = []
    access_denied = False

    for pid in pids:
        try:
            proc = ps.Process(pid)
            conns_fn = getattr(proc, "net_connections", None) or getattr(
                proc, "connections", None
            )
            if conns_fn is None:
                continue
            conns = conns_fn(kind="tcp")
        except no_such_exc:
            continue
        except access_denied_exc:
            access_denied = True
            continue
        for conn in conns:
            laddr = getattr(conn, "laddr", None)
            status = getattr(conn, "status", None)
            lport = getattr(laddr, "port", None)
            if lport == port and status == listen_status:
                owner_pids.append(pid)
                break

    if owner_pids:
        return {
            "status": "MATCHED",
            "port": port,
            "owner_pids": sorted(set(owner_pids)),
            "warnings": [],
        }
    if access_denied:
        return {
            "status": "UNAVAILABLE",
            "port": port,
            "owner_pids": [],
            "warnings": [
                f"AccessDenied inspecting TCP sockets for port {port}; ownership unverified."
            ],
        }
    return {
        "status": "NOT_FOUND",
        "port": port,
        "owner_pids": [],
        "warnings": [
            (
                f"None of the inspected PIDs {list(pids)} were observed LISTENing on TCP port {port}. "
                "Verify --vllm-pid matches the vLLM API server serving --base-url."
            )
        ],
    }


def resolve_colocation_target_pid(
    *,
    vllm_pid: int | None,
    gpu_process_pids: Sequence[int],
    endpoint_url: str | None,
    explicit_colocation_confirmed: bool,
    gpu_uuid: str | None,
    psutil_module: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Resolve managed vLLM process tree against NVML GPU PIDs and verify co-location.

    Accepts a child worker PID on the GPU ONLY when it belongs to the recursive process
    tree of ``--vllm-pid``. Rejects unrelated GPU PIDs and never bypasses explicit
    co-location confirmation or loopback warnings.
    """
    tree = discover_process_tree_pids(vllm_pid, psutil_module=psutil_module)
    managed_set = set(tree["managed_pids"])
    nvml_pids = sorted(set(gpu_process_pids))
    matched_gpu_pids = sorted(managed_set.intersection(nvml_pids))
    port_check = check_listening_port_owner(
        tree["managed_pids"], endpoint_url, psutil_module=psutil_module
    )

    selected_pid: int | None
    if matched_gpu_pids:
        # Prefer root PID if itself holds the GPU context, otherwise first verified child PID.
        selected_pid = vllm_pid if vllm_pid in matched_gpu_pids else matched_gpu_pids[0]
    else:
        selected_pid = vllm_pid

    coloc = verify_gpu_colocation(
        endpoint_url=endpoint_url,
        explicit_colocation_confirmed=explicit_colocation_confirmed,
        gpu_uuid=gpu_uuid,
        target_pid=selected_pid,
        gpu_process_pids=nvml_pids,
        allowed_target_pids=managed_set if vllm_pid is not None else None,
    )

    diagnostics: dict[str, Any] = {
        **tree,
        "gpu_process_pids": nvml_pids,
        "matched_gpu_pids": matched_gpu_pids,
        "selected_target_pid": selected_pid,
        "port_owner_check": port_check,
    }
    return coloc, diagnostics


def _parse_float_strict(raw: str | None) -> float | None:
    if raw is None:
        return None
    cleaned = raw.strip().replace(",", "")
    if not cleaned:
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


_REQUIRED_NCU_CSV_COLUMNS = frozenset(
    {"ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value"}
)
_SUPPORTED_FINDING_STATUSES = frozenset(s.value for s in FindingStatus)


def parse_ncu_dram_bandwidth_csv(
    csv_text: str,
    *,
    benchmark_id: str,
    timestamp: datetime | None = None,
    kernel_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Parse Nsight Compute (``ncu --csv``) output into achieved DRAM bandwidth samples.

    Strictly requires explicit Nsight Compute CSV identity columns and DRAM counters/units:
      - Required columns: ``ID``, ``Kernel Name``, ``Metric Name``, ``Metric Unit``,
        ``Metric Value``.
      - Direct rate: ``dram__bytes.sum.per_second`` (with unit in ``_BW_UNIT_GBPS``), OR
      - Derived rate: ``(dram__bytes_read.sum + dram__bytes_write.sum) / gpu__time_duration.sum``
        converted via exact decimal SI units (``1 GB/s = 1e9 bytes/s``).

    NEVER uses NVML memory-controller utilization ``%`` or DCGM ``DRAM_ACTIVE``.
    Returns ``UNAVAILABLE`` (``value=None``) whenever required columns, identity values,
    counters, units, uniqueness, or positive finite duration/bandwidth checks fail.
    """
    ts = (timestamp or datetime.now(UTC)).isoformat()
    cleaned_text = csv_text.lstrip("\ufeff")
    lines = cleaned_text.splitlines()
    header_idx: int | None = None
    for idx, raw_line in enumerate(lines):
        if not raw_line.strip():
            continue
        parsed_cols = next(csv.reader([raw_line]), [])
        col_set = {col.strip() for col in parsed_cols}
        if _REQUIRED_NCU_CSV_COLUMNS.issubset(col_set):
            header_idx = idx
            break
    if header_idx is not None and header_idx > 0:
        cleaned_text = "\n".join(lines[header_idx:])

    reader = csv.DictReader(io.StringIO(cleaned_text))
    if not reader.fieldnames:
        return [
            {
                "benchmark_id": benchmark_id,
                "metric_name": "dram_bandwidth_achieved_gbps",
                "value": None,
                "unit": "GB/s",
                "timestamp": ts,
                "source": "nsight_compute",
                "provenance": ProvenanceTag.UNAVAILABLE.value,
                "raw_metric_name": None,
                "labels_json": {"reason": "empty_or_invalid_ncu_csv"},
            }
        ]

    header_set = {col.strip() for col in reader.fieldnames if col is not None}
    missing_cols = sorted(_REQUIRED_NCU_CSV_COLUMNS - header_set)
    if missing_cols:
        return [
            {
                "benchmark_id": benchmark_id,
                "metric_name": "dram_bandwidth_achieved_gbps",
                "value": None,
                "unit": "GB/s",
                "timestamp": ts,
                "source": "nsight_compute",
                "provenance": ProvenanceTag.UNAVAILABLE.value,
                "raw_metric_name": None,
                "labels_json": {
                    "reason": "missing_required_ncu_csv_columns",
                    "missing_columns": missing_cols,
                },
            }
        ]

    # Group raw rows by (ID, Kernel Name) for long-form `ncu --csv` output.
    grouped: dict[tuple[str, str], dict[str, tuple[float, str]]] = {}
    duplicate_metrics: dict[tuple[str, str], set[str]] = {}
    malformed_rows: list[dict[str, Any]] = []
    invalid_value_rows: dict[tuple[str, str], list[str]] = {}
    ignored_forbidden: list[str] = []

    for row_num, row in enumerate(reader, start=2):
        metric_name = (row.get("Metric Name") or "").strip()
        metric_lower = metric_name.lower()
        if not metric_name:
            continue
        if metric_lower in _FORBIDDEN_NCU_METRICS:
            ignored_forbidden.append(metric_name)
            continue

        row_id = (row.get("ID") or "").strip()
        kernel_name = (row.get("Kernel Name") or "").strip()
        if not row_id or not kernel_name:
            malformed_rows.append(
                {
                    "row": row_num,
                    "metric_name": metric_name,
                    "id": row_id or None,
                    "kernel_name": kernel_name or None,
                }
            )
            continue
        if kernel_filter and kernel_filter not in kernel_name:
            continue

        unit = (row.get("Metric Unit") or "").strip()
        raw_value = row.get("Metric Value")
        # Skip blank unit header rows emitted by `ncu --csv --page raw`.
        if raw_value is None or not raw_value.strip():
            continue
        val = _parse_float_strict(raw_value)
        key = (row_id, kernel_name)
        if val is None:
            invalid_value_rows.setdefault(key, []).append(
                f"{metric_name}={raw_value.strip()!r}"
            )
            continue

        bucket = grouped.setdefault(key, {})
        if metric_lower in bucket:
            duplicate_metrics.setdefault(key, set()).add(metric_name)
            continue
        bucket[metric_lower] = (val, unit)

    def _unavail(labels: dict[str, Any]) -> dict[str, Any]:
        return {
            "benchmark_id": benchmark_id,
            "metric_name": "dram_bandwidth_achieved_gbps",
            "value": None,
            "unit": "GB/s",
            "timestamp": ts,
            "source": "nsight_compute",
            "provenance": ProvenanceTag.UNAVAILABLE.value,
            "raw_metric_name": None,
            "labels_json": labels,
        }

    samples: list[dict[str, Any]] = []
    if malformed_rows:
        samples.append(
            _unavail(
                {
                    "reason": "malformed_ncu_identity_column",
                    "malformed_rows": malformed_rows,
                }
            )
        )

    all_keys = sorted(set(grouped.keys()) | set(invalid_value_rows.keys()))
    if not all_keys:
        if not samples:
            samples.append(
                _unavail(
                    {
                        "reason": "no_matching_ncu_metric_rows",
                        "ignored_forbidden_metrics": sorted(set(ignored_forbidden)),
                    }
                )
            )
        return samples

    for key in all_keys:
        row_id, kernel_name = key
        if key in duplicate_metrics:
            samples.append(
                _unavail(
                    {
                        "ncu_invocation_id": row_id,
                        "kernel_name": kernel_name,
                        "reason": "duplicate_ncu_metric_row",
                        "duplicate_metrics": sorted(duplicate_metrics[key]),
                    }
                )
            )
            continue

        if key in invalid_value_rows:
            samples.append(
                _unavail(
                    {
                        "ncu_invocation_id": row_id,
                        "kernel_name": kernel_name,
                        "reason": "invalid_ncu_metric_value",
                        "invalid_values": invalid_value_rows[key],
                    }
                )
            )
            continue

        metrics = grouped[key]
        direct = metrics.get("dram__bytes.sum.per_second")
        if direct is not None:
            raw_val, raw_unit = direct
            factor = _BW_UNIT_GBPS.get(raw_unit.lower())
            if factor is None or raw_val < 0:
                samples.append(
                    _unavail(
                        {
                            "ncu_invocation_id": row_id,
                            "kernel_name": kernel_name,
                            "reason": "invalid_ncu_direct_bandwidth_unit_or_value",
                            "raw_unit": raw_unit,
                            "raw_value": raw_val,
                        }
                    )
                )
                continue
            direct_gbps = raw_val * factor
            if not math.isfinite(direct_gbps) or direct_gbps < 0:
                samples.append(
                    _unavail(
                        {
                            "ncu_invocation_id": row_id,
                            "kernel_name": kernel_name,
                            "reason": "non_finite_ncu_bandwidth",
                            "raw_unit": raw_unit,
                        }
                    )
                )
                continue
            samples.append(
                {
                    "benchmark_id": benchmark_id,
                    "metric_name": "dram_bandwidth_achieved_gbps",
                    "value": round(direct_gbps, 6),
                    "unit": "GB/s",
                    "timestamp": ts,
                    "source": "nsight_compute",
                    "provenance": ProvenanceTag.MEASURED.value,
                    "raw_metric_name": "dram__bytes.sum.per_second",
                    "labels_json": {
                        "ncu_invocation_id": row_id,
                        "kernel_name": kernel_name,
                        "raw_unit": raw_unit,
                        "method": "direct_ncu_dram_bytes_per_second",
                    },
                }
            )
            continue

        read_entry = metrics.get("dram__bytes_read.sum")
        write_entry = metrics.get("dram__bytes_write.sum")
        dur_entry = metrics.get("gpu__time_duration.sum")
        if read_entry is None or write_entry is None or dur_entry is None:
            missing = []
            if read_entry is None:
                missing.append("dram__bytes_read.sum")
            if write_entry is None:
                missing.append("dram__bytes_write.sum")
            if dur_entry is None:
                missing.append("gpu__time_duration.sum")
            samples.append(
                _unavail(
                    {
                        "ncu_invocation_id": row_id,
                        "kernel_name": kernel_name,
                        "reason": "missing_required_ncu_counters",
                        "missing_counters": missing,
                    }
                )
            )
            continue

        r_val, r_unit = read_entry
        w_val, w_unit = write_entry
        d_val, d_unit = dur_entry
        r_factor = _BYTE_UNIT_FACTORS.get(r_unit.lower())
        w_factor = _BYTE_UNIT_FACTORS.get(w_unit.lower())
        d_factor = _TIME_UNIT_SECONDS.get(d_unit.lower())

        if (
            r_factor is None
            or w_factor is None
            or d_factor is None
            or r_val < 0
            or w_val < 0
            or d_val <= 0
        ):
            samples.append(
                _unavail(
                    {
                        "ncu_invocation_id": row_id,
                        "kernel_name": kernel_name,
                        "reason": "invalid_ncu_units_or_non_positive_duration",
                        "units": {"read": r_unit, "write": w_unit, "duration": d_unit},
                    }
                )
            )
            continue

        total_bytes = (r_val * r_factor) + (w_val * w_factor)
        duration_s = d_val * d_factor
        achieved_gbps = (
            total_bytes / (duration_s * 1e9)
            if (
                duration_s > 0
                and math.isfinite(total_bytes)
                and math.isfinite(duration_s)
            )
            else float("nan")
        )
        if not math.isfinite(achieved_gbps) or achieved_gbps < 0:
            samples.append(
                _unavail(
                    {
                        "ncu_invocation_id": row_id,
                        "kernel_name": kernel_name,
                        "reason": "non_finite_ncu_bandwidth",
                        "units": {"read": r_unit, "write": w_unit, "duration": d_unit},
                    }
                )
            )
            continue
        samples.append(
            {
                "benchmark_id": benchmark_id,
                "metric_name": "dram_bandwidth_achieved_gbps",
                "value": round(achieved_gbps, 6),
                "unit": "GB/s",
                "timestamp": ts,
                "source": "nsight_compute",
                "provenance": ProvenanceTag.MEASURED.value,
                "raw_metric_name": (
                    "dram__bytes_read.sum+dram__bytes_write.sum/gpu__time_duration.sum"
                ),
                "labels_json": {
                    "ncu_invocation_id": row_id,
                    "kernel_name": kernel_name,
                    "raw_read_bytes": r_val * r_factor,
                    "raw_write_bytes": w_val * w_factor,
                    "duration_s": duration_s,
                    "method": "si_bytes_over_duration",
                },
            }
        )

    return samples


EXPECTED_DIAGNOSTIC_RULE_IDS: tuple[str, ...] = (
    "RULE_EVIDENCE_RELIABILITY",
    "RULE_GPU_COMPUTE_SATURATION",
    "RULE_C_MEMORY_BANDWIDTH_BOUND_DECODE",
    "RULE_KV_CACHE_PRESSURE",
    "RULE_A_KV_CACHE_PRESSURE_AND_PREEMPTION",
    "RULE_CAPACITY_RELATED_SCHEDULER_QUEUING",
    "RULE_B_QUEUEING_AND_SCHEDULING_SATURATION",
    "RULE_DECODE_VS_PREFILL",
    "RULE_CPU_HOST_BOTTLENECK",
)


def evaluate_run_e_negative_control(
    diagnostic_statuses: dict[str, Any] | None,
    *,
    expected_rule_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate Run E healthy negative control against diagnostic suite outputs.

    Strictly validates every entry against ``FindingStatus``:
    - ``DETECTED``
    - ``INSUFFICIENT_EVIDENCE``
    - ``NO_SIGNIFICANT_BOTTLENECK_DETECTED``

    When ``expected_rule_ids`` is supplied, every expected rule must be present; any
    missing expected rule fails closed to ``INVALID_DIAGNOSTIC_RESULTS`` (unless a
    ``DETECTED`` finding takes precedence as ``FALSE_POSITIVE_DETECTED``).

    Unknown, malformed, missing, or unsupported statuses NEVER produce a pass.
    Partial evidence (mix of healthy and insufficient rules) produces
    ``NEGATIVE_CONTROL_PARTIAL_EVIDENCE`` rather than claiming the whole system is healthy.
    """
    expected_list = list(expected_rule_ids) if expected_rule_ids is not None else []
    if not isinstance(diagnostic_statuses, dict) or not diagnostic_statuses:
        return {
            "scenario": "run_e_negative_control",
            "status": "INVALID_DIAGNOSTIC_RESULTS"
            if expected_list
            else "INSUFFICIENT_EVIDENCE",
            "total_rules": 0,
            "evaluable_count": 0,
            "healthy_count": 0,
            "insufficient_count": 0,
            "detected_count": 0,
            "invalid_count": 0,
            "missing_rules": sorted(expected_list),
            "detected_rules": [],
            "insufficient_evidence_rules": [],
            "healthy_rules": [],
            "invalid_rules": {},
            "reason": (
                "No diagnostic statuses were supplied for negative-control evaluation."
                + (
                    f" Missing expected rule(s): {', '.join(sorted(expected_list))}."
                    if expected_list
                    else ""
                )
            ),
        }

    detected: list[str] = []
    insufficient: list[str] = []
    healthy: list[str] = []
    invalid_rules: dict[str, Any] = {}

    for raw_rule, raw_status in sorted(
        diagnostic_statuses.items(), key=lambda kv: str(kv[0])
    ):
        rule_key = str(raw_rule) if raw_rule is not None else "<missing_rule_id>"
        if not isinstance(raw_rule, str) or not raw_rule.strip():
            invalid_rules[rule_key] = raw_status
            continue
        if (
            not isinstance(raw_status, str)
            or raw_status not in _SUPPORTED_FINDING_STATUSES
        ):
            invalid_rules[rule_key] = raw_status
            continue
        if raw_status == FindingStatus.DETECTED.value:
            detected.append(rule_key)
        elif raw_status == FindingStatus.INSUFFICIENT_EVIDENCE.value:
            insufficient.append(rule_key)
        else:
            healthy.append(rule_key)

    present_keys = set(diagnostic_statuses.keys())
    missing_rules = sorted(r for r in expected_list if r not in present_keys)

    evaluable_count = len(detected) + len(healthy)
    total_rules = len(detected) + len(insufficient) + len(healthy) + len(invalid_rules)

    if detected:
        status = "FALSE_POSITIVE_DETECTED"
        reason = (
            f"Negative control flagged unexpected bottlenecks: {', '.join(detected)}."
            + (
                f" ({len(invalid_rules)} invalid status(es) also present.)"
                if invalid_rules
                else ""
            )
            + (
                f" ({len(missing_rules)} expected rule(s) missing.)"
                if missing_rules
                else ""
            )
        )
    elif invalid_rules or missing_rules:
        status = "INVALID_DIAGNOSTIC_RESULTS"
        parts: list[str] = []
        if invalid_rules:
            parts.append(
                "unsupported, missing, or malformed diagnostic status(es): "
                f"{', '.join(sorted(invalid_rules))}"
            )
        if missing_rules:
            parts.append(f"missing expected rule(s): {', '.join(missing_rules)}")
        reason = "Negative control cannot pass because of " + "; ".join(parts) + "."
    elif insufficient and not healthy:
        status = "INSUFFICIENT_EVIDENCE"
        reason = (
            "All evaluated diagnostic rules returned INSUFFICIENT_EVIDENCE; cannot confirm "
            "healthy negative control until required telemetry is present."
        )
    elif insufficient:
        status = "NEGATIVE_CONTROL_PARTIAL_EVIDENCE"
        reason = (
            f"No bottleneck DETECTED across {evaluable_count} evaluable rule(s), "
            f"but {len(insufficient)} rule(s) returned INSUFFICIENT_EVIDENCE; "
            "whole-system health is not established."
        )
    else:
        status = "NEGATIVE_CONTROL_PASSED"
        reason = (
            f"All {len(healthy)} supported diagnostic rule(s) returned "
            "NO_SIGNIFICANT_BOTTLENECK_DETECTED with zero invalid, missing, or insufficient "
            "entries."
        )

    return {
        "scenario": "run_e_negative_control",
        "status": status,
        "total_rules": total_rules,
        "evaluable_count": evaluable_count,
        "healthy_count": len(healthy),
        "insufficient_count": len(insufficient),
        "detected_count": len(detected),
        "invalid_count": len(invalid_rules),
        "missing_rules": missing_rules,
        "detected_rules": detected,
        "insufficient_evidence_rules": insufficient,
        "healthy_rules": healthy,
        "invalid_rules": invalid_rules,
        "reason": reason,
    }


def run_run_e_archive_evaluation(
    session: Session,
    archive: dict[str, Any],
    *,
    expected_rule_ids: Sequence[str] = EXPECTED_DIAGNOSTIC_RULE_IDS,
    diagnostic_runner: Any = run_diagnostic_suite,
) -> dict[str, Any]:
    """Import a validated trace archive, run all diagnostic rules, and evaluate Run E.

    Fails closed when any expected rule is missing, returns an invalid status, detects
    a bottleneck, or leaves the negative control incomplete.
    """
    imported_ids = import_trace_archive_to_sqlite(session, archive)
    run_evaluations: list[dict[str, Any]] = []

    for bench_id in imported_ids:
        report = diagnostic_runner(session, bench_id)
        assessments = getattr(report, "assessments", None)
        statuses: dict[str, Any] = {}
        if isinstance(assessments, Sequence):
            for item in assessments:
                rule_id = getattr(item, "rule_id", None)
                finding = getattr(item, "finding", None)
                raw_status = getattr(finding, "status", None)
                status_val = (
                    raw_status.value if hasattr(raw_status, "value") else raw_status
                )
                statuses[rule_id] = status_val
        evaluation = evaluate_run_e_negative_control(
            statuses,
            expected_rule_ids=expected_rule_ids,
        )
        run_evaluations.append(
            {
                "benchmark_id": bench_id,
                "overall_provenance": (
                    report.overall_provenance.value
                    if hasattr(getattr(report, "overall_provenance", None), "value")
                    else getattr(report, "overall_provenance", None)
                ),
                "diagnostic_statuses": statuses,
                "evaluation": evaluation,
            }
        )

    statuses_all = [r["evaluation"]["status"] for r in run_evaluations]
    if not statuses_all:
        overall = "INSUFFICIENT_EVIDENCE"
    elif "FALSE_POSITIVE_DETECTED" in statuses_all:
        overall = "FALSE_POSITIVE_DETECTED"
    elif "INVALID_DIAGNOSTIC_RESULTS" in statuses_all:
        overall = "INVALID_DIAGNOSTIC_RESULTS"
    elif "INSUFFICIENT_EVIDENCE" in statuses_all:
        overall = "INSUFFICIENT_EVIDENCE"
    elif "NEGATIVE_CONTROL_PARTIAL_EVIDENCE" in statuses_all:
        overall = "NEGATIVE_CONTROL_PARTIAL_EVIDENCE"
    else:
        overall = "NEGATIVE_CONTROL_PASSED"

    return {
        "scenario": "run_e_negative_control",
        "overall_status": overall,
        "expected_rule_ids": list(expected_rule_ids),
        "imported_benchmark_ids": imported_ids,
        "runs": run_evaluations,
    }


def evaluate_run_b_preemption_hypothesis(
    preemption_counts: Sequence[float],
    kv_cache_ratios: Sequence[float],
) -> dict[str, Any]:
    """Validate Run B: high VRAM/KV-cache alone does NOT prove preemption occurred."""
    delta = (
        (max(preemption_counts) - min(preemption_counts))
        if len(preemption_counts) >= 2
        else 0.0
    )
    max_kv = max(kv_cache_ratios) if kv_cache_ratios else None
    preemption_observed = delta > 0.0
    if not preemption_counts:
        status = "INSUFFICIENT_EVIDENCE"
        reason = "Preemption counter metric was not exposed or collected."
    elif preemption_observed:
        status = "PREEMPTION_VALIDATED"
        reason = (
            f"Preemption counter increased by {delta:.1f} during the constrained run."
        )
    else:
        status = "HYPOTHESIS_NOT_TRIGGERED"
        reason = (
            "Preemption counter did NOT increase (delta=0). High KV-cache or VRAM usage "
            "alone is not evidence of preemption; adjust workload or memory budget."
        )
    return {
        "scenario": "run_b_kv_cache_pressure",
        "status": status,
        "preemption_delta": delta if preemption_counts else None,
        "max_kv_cache_usage_ratio": max_kv,
        "reason": reason,
    }


def evaluate_run_c_bandwidth_hypothesis(
    *,
    achieved_dram_bandwidth_gbps: Sequence[float],
    nvml_mem_ctrl_util_pct: Sequence[float],
    dcgm_dram_active_ratio: Sequence[float],
    sm_util_pct: Sequence[float],
) -> dict[str, Any]:
    """Validate Run C: never treat NVML memory-controller % as achieved GB/s."""
    if not achieved_dram_bandwidth_gbps:
        return {
            "scenario": "run_c_decode_batch_sweep",
            "status": "INSUFFICIENT_EVIDENCE",
            "achieved_dram_bandwidth_available": False,
            "nvml_mem_ctrl_util_samples": len(nvml_mem_ctrl_util_pct),
            "dcgm_dram_active_samples": len(dcgm_dram_active_ratio),
            "sm_util_samples": len(sm_util_pct),
            "reason": (
                "Achieved DRAM bandwidth (GB/s) profiler counters are UNAVAILABLE. "
                "NVML memory-controller utilization % and DCGM DRAM_ACTIVE cannot be "
                "substituted as achieved GB/s."
            ),
        }
    return {
        "scenario": "run_c_decode_batch_sweep",
        "status": "EVIDENCE_COLLECTED",
        "achieved_dram_bandwidth_available": True,
        "max_achieved_dram_bandwidth_gbps": max(achieved_dram_bandwidth_gbps),
        "reason": (
            "Achieved DRAM bandwidth counters collected; analyze alongside estimated "
            "arithmetic intensity and SM utilization (larger batches may shift toward compute)."
        ),
    }


def evaluate_run_d_queueing_hypothesis(
    *,
    target_arrival_rate_rps: float,
    actual_dispatch_rate_rps: float | None,
    completed_request_rate_rps: float | None,
    dropped_count: int,
    client_queue_delays_ms: Sequence[float],
    server_waiting_requests: Sequence[float],
) -> dict[str, Any]:
    """Distinguish client-side scheduling delay from server-side waiting queue growth."""
    max_client_q = max(client_queue_delays_ms) if client_queue_delays_ms else None
    max_server_wait = max(server_waiting_requests) if server_waiting_requests else None
    client_queueing = (
        max_client_q is not None and max_client_q > 5.0
    ) or dropped_count > 0
    server_queueing = max_server_wait is not None and max_server_wait >= 1.0

    if (
        not server_waiting_requests
        and not client_queue_delays_ms
        and dropped_count == 0
    ):
        status = "INSUFFICIENT_EVIDENCE"
    elif server_queueing:
        status = "SERVER_QUEUEING_OBSERVED"
    elif client_queueing:
        status = "CLIENT_SIDE_OVERLOAD_OBSERVED"
    else:
        status = "QUEUEING_NOT_OBSERVED"

    return {
        "scenario": "run_d_queueing_saturation",
        "status": status,
        "target_arrival_rate_rps": target_arrival_rate_rps,
        "actual_dispatch_rate_rps": actual_dispatch_rate_rps,
        "completed_request_rate_rps": completed_request_rate_rps,
        "dropped_count": dropped_count,
        "max_client_queue_delay_ms": max_client_q,
        "max_server_waiting_requests": max_server_wait,
        "client_side_queueing": client_queueing,
        "server_side_queueing": server_queueing,
    }


def validate_trace_archive(archive: dict[str, Any]) -> list[str]:
    """Validate portability, provenance, uniqueness, timestamps, and secret hygiene."""
    errors: list[str] = []
    if archive.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"unexpected_schema_version:{archive.get('schema_version')}")

    runs = archive.get("runs")
    if not isinstance(runs, list) or not runs:
        errors.append("missing_or_empty_runs")
        return errors

    seen_ids: set[str] = set()
    seen_group_indices: set[tuple[str, int]] = set()
    valid_provenance = {tag.value for tag in ProvenanceTag}

    for idx, entry in enumerate(runs):
        bench = entry.get("benchmark_run")
        if not isinstance(bench, dict):
            errors.append(f"run_{idx}_missing_benchmark_run")
            continue

        bench_id = bench.get("id")
        if not bench_id or not isinstance(bench_id, str):
            errors.append(f"run_{idx}_missing_benchmark_id")
        elif bench_id in seen_ids:
            errors.append(f"duplicate_benchmark_id:{bench_id}")
        else:
            seen_ids.add(bench_id)

        rep_group = bench.get("repetition_group_id")
        rep_index = bench.get("repetition_index")
        if rep_group is not None and rep_index is not None:
            pair = (str(rep_group), int(rep_index))
            if pair in seen_group_indices:
                errors.append(f"duplicate_repetition_index:{pair[0]}:{pair[1]}")
            seen_group_indices.add(pair)

        launch_cmd = bench.get("full_vllm_launch_command")
        try:
            validate_launch_command_no_secrets(launch_cmd)
        except ValueError as exc:
            errors.append(f"secret_detected_in_launch_command:{bench_id}:{exc}")

        samples = entry.get("metric_samples", [])
        if not isinstance(samples, list):
            errors.append(f"run_{idx}_invalid_metric_samples")
            continue

        for s_idx, sample in enumerate(samples):
            if not isinstance(sample, dict):
                errors.append(f"run_{idx}_sample_{s_idx}_not_dict")
                continue
            prov = sample.get("provenance")
            if prov not in valid_provenance:
                errors.append(f"run_{idx}_sample_{s_idx}_invalid_provenance:{prov}")
            if not sample.get("unit"):
                errors.append(f"run_{idx}_sample_{s_idx}_missing_unit")
            ts = sample.get("timestamp")
            if not isinstance(ts, str):
                errors.append(f"run_{idx}_sample_{s_idx}_missing_timestamp")
            else:
                try:
                    datetime.fromisoformat(ts)
                except ValueError:
                    errors.append(f"run_{idx}_sample_{s_idx}_invalid_timestamp:{ts}")
            if (
                prov == ProvenanceTag.UNAVAILABLE.value
                and sample.get("value") is not None
            ):
                errors.append(f"run_{idx}_sample_{s_idx}_unavailable_has_value")
            if prov != ProvenanceTag.UNAVAILABLE.value and sample.get("value") is None:
                errors.append(f"run_{idx}_sample_{s_idx}_missing_value_for_{prov}")

    return errors


def import_trace_archive_to_sqlite(
    session: Session, archive: dict[str, Any]
) -> list[str]:
    """Validate and import a portable JSON trace archive into SQLite.

    Returns the list of imported ``BenchmarkRun`` IDs.
    """
    validation_errors = validate_trace_archive(archive)
    if validation_errors:
        raise ValueError(f"Trace archive failed validation: {validation_errors}")

    imported_ids: list[str] = []
    for entry in archive["runs"]:
        ms_data = ModelSpecCreate.model_validate(entry["model_spec"])
        hw_data = HardwareProfileCreate.model_validate(entry["hardware_profile"])
        wl_data = WorkloadCreate.model_validate(entry["workload"])
        br_raw = dict(entry["benchmark_run"])
        bench_id = br_raw.pop("id")

        ms_row = ModelSpec(**ms_data.model_dump(mode="python"))
        hw_row = HardwareProfile(
            **{
                **hw_data.model_dump(mode="python"),
                "hardware_spec_provenance": hw_data.hardware_spec_provenance.value,
            }
        )
        wl_row = Workload(**wl_data.model_dump(mode="python"))
        session.add_all([ms_row, hw_row, wl_row])
        session.flush()

        br_raw["model_spec_id"] = ms_row.id
        br_raw["hardware_profile_id"] = hw_row.id
        br_raw["workload_id"] = wl_row.id
        br_data = BenchmarkRunCreate.model_validate(br_raw)
        br_dump = br_data.model_dump(mode="python")
        br_dump["status"] = br_data.status.value
        br_row = BenchmarkRun(id=bench_id, **br_dump)
        session.add(br_row)
        session.flush()

        for raw_sample in entry.get("metric_samples", []):
            sample_payload = dict(raw_sample)
            sample_payload["benchmark_id"] = br_row.id
            validated = MetricSampleCreate.model_validate(sample_payload)
            s_dump = validated.model_dump(mode="python")
            s_dump["provenance"] = validated.provenance.value
            session.add(MetricSample(**s_dump))

        imported_ids.append(br_row.id)

    session.commit()
    return imported_ids


def _make_vllm_executor(
    adapter: VLLMAdapter,
    model_name: str,
    *,
    temperature: float = 0.0,
    seed: int = 42,
    cache_control: str = CacheControlPolicy.UNIQUE_PREFIXES.value,
) -> Any:
    """Create a BenchmarkRunner executor backed by live VLLMAdapter streaming calls."""

    def _exec(inv: RequestInvocation) -> RequestObservation:
        cfg_stub = {
            "benchmark_id": "live-req",
            "model_name": model_name,
            "prompt_length": inv.prompt_length,
            "output_length": inv.output_length,
            "request_count": 1,
            "warmup_request_count": 0,
            "concurrency": 1,
            "temperature": temperature,
            "seed": seed,
            "cache_control": cache_control,
        }
        from app.measurement.contracts import WorkloadConfig

        timing = adapter._execute_single_request(
            WorkloadConfig(**cfg_stub),
            inv.request_index,
            inv.prompt,
            inv.is_warmup,
        )
        return RequestObservation(
            succeeded=timing.succeeded,
            ttft_ms=timing.ttft_ms,
            tpot_ms=timing.tpot_ms,
            end_to_end_latency_ms=timing.end_to_end_latency_ms,
            input_tokens=timing.input_tokens,
            output_tokens=timing.output_tokens,
            error=timing.error,
        )

    return _exec


def _capture_live_scenario(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one live scenario against a real vLLM server and build archive dict."""
    launch_cmd = validate_launch_command_no_secrets(args.launch_command or None)
    adapter = VLLMAdapter(args.base_url)
    try:
        if not adapter.readiness_check():
            raise RuntimeError(
                f"vLLM server at {args.base_url} failed readiness check; refusing to capture."
            )
        version_info = adapter.fetch_version()
        theoretical_hw = (
            json.loads(args.theoretical_hw_json.read_text(encoding="utf-8"))
            if args.theoretical_hw_json
            else None
        )
        hw_collector = HardwareDiscoveryCollector()
        hw_initial = hw_collector.discover(
            theoretical_specs=theoretical_hw,
            hardware_spec_source=args.hw_spec_source or None,
        )
        coloc, coloc_diag = resolve_colocation_target_pid(
            vllm_pid=args.vllm_pid,
            gpu_process_pids=hw_initial.gpu_process_pids,
            endpoint_url=args.base_url,
            explicit_colocation_confirmed=args.confirm_colocation,
            gpu_uuid=hw_initial.profile.gpu_uuid if hw_initial.profile else None,
        )
        if not coloc.attach_gpu_telemetry and not args.allow_cpu_smoke:
            raise RuntimeError(
                "GPU co-location could not be verified. "
                f"Diagnostics: {json.dumps(coloc_diag)} | "
                "Warnings: "
                + " | ".join(coloc.warnings + coloc_diag.get("warnings", []))
            )

        if args.model_config_json or args.tokenizer_config_json:
            spec_result = discover_model_spec_from_files(
                args.model_name,
                config_path=args.model_config_json,
                tokenizer_config_path=args.tokenizer_config_json,
            )
        else:
            spec_result = discover_model_spec(args.model_name)
        runs_payload: list[dict[str, Any]] = []
        group_id = f"{args.scenario}-{uuid4().hex[:8]}"

        for rep_idx in range(args.repetitions):
            bench_id = str(uuid4())
            sampler = TelemetrySampler(
                benchmark_id=bench_id,
                sampling_interval_s=args.sampling_interval_ms / 1000.0,
                hardware_collector=hw_collector,
                vllm_adapter=adapter,
                attach_gpu_telemetry=coloc.attach_gpu_telemetry,
                vllm_version=version_info.version,
            )
            runner = BenchmarkRunner(
                _make_vllm_executor(
                    adapter,
                    args.model_name,
                    temperature=args.temperature,
                    seed=args.seed + rep_idx,
                    cache_control=args.cache_control,
                ),
                sampler=sampler,
                source_name="real_gpu_capture",
            )
            cfg = BenchmarkRunConfig(
                workload_id="pending-import",
                model_spec_id="pending-import",
                hardware_profile_id="pending-import",
                execution_mode=ExecutionMode(args.execution_mode),
                arrival_process=ArrivalProcess(args.arrival_process),
                overload_policy=OverloadPolicy(args.overload_policy),
                prompt_length=args.prompt_length,
                output_length=args.output_length,
                concurrency=args.concurrency,
                max_in_flight_requests=args.max_in_flight or args.concurrency,
                target_arrival_rate_rps=args.arrival_rate_rps,
                request_count=args.request_count,
                warmup_request_count=args.warmup_count,
                seed=args.seed + rep_idx,
                cache_control=CacheControlPolicy(args.cache_control),
                full_vllm_launch_command=launch_cmd,
                vllm_version=version_info.version,
                repetition_group_id=group_id,
                repetition_index=rep_idx,
                collector_host_id=coloc.collector_host_id,
                gpu_uuid=coloc.gpu_uuid,
                provenance=ProvenanceTag.MEASURED,
            )
            res = runner.run(cfg, benchmark_id=bench_id)
            avail = build_metric_availability_report(
                benchmark_id=bench_id,
                samples=res.samples,
                sampling_interval_ms=args.sampling_interval_ms,
                collection_errors=res.errors,
                warnings=res.warnings + coloc.warnings,
            )
            hw_profile = hw_initial.profile or HardwareProfileCreate(
                gpu_model="UNAVAILABLE",
                hardware_spec_provenance=ProvenanceTag.UNAVAILABLE,
            )
            runs_payload.append(
                {
                    "scenario": args.scenario,
                    "benchmark_run": {
                        "id": bench_id,
                        "status": res.status.value,
                        "full_vllm_launch_command": launch_cmd,
                        "vllm_version": version_info.version,
                        "repetition_group_id": group_id,
                        "repetition_index": rep_idx,
                        "target_arrival_rate_rps": res.target_arrival_rate_rps,
                        "actual_dispatch_rate_rps": res.actual_dispatch_rate_rps,
                        "concurrency": res.configured_concurrency,
                        "max_in_flight_requests": res.max_in_flight_requests,
                        "overload_policy": res.overload_policy.value,
                        "warmup_request_count": res.warmup_request_count,
                        "measured_request_count": res.scheduled_request_count,
                        "collector_host_id": coloc.collector_host_id,
                        "gpu_uuid": coloc.gpu_uuid,
                        "environment_snapshot_json": {
                            "colocation": coloc.model_dump(mode="json"),
                            "colocation_diagnostics": coloc_diag,
                            "completed_request_count": res.completed_request_count,
                        },
                        "started_at": res.started_at.isoformat()
                        if res.started_at
                        else None,
                        "completed_at": res.completed_at.isoformat()
                        if res.completed_at
                        else None,
                    },
                    "model_spec": spec_result.model_spec.model_dump(mode="json"),
                    "hardware_profile": hw_profile.model_dump(mode="json"),
                    "workload": {
                        "workload_name": (
                            f"{args.scenario}-{args.prompt_length}x{args.output_length}"
                        ),
                        "workload_type": "text_generation",
                        "prompt_length": args.prompt_length,
                        "output_length": args.output_length,
                        "arrival_rate_rps": args.arrival_rate_rps,
                        "concurrency": args.concurrency,
                        "seed": args.seed + rep_idx,
                        "cache_control": args.cache_control,
                    },
                    "raw_requests": [r.model_dump(mode="json") for r in res.requests],
                    "metric_samples": [s.model_dump(mode="json") for s in res.samples],
                    "availability_report": avail.model_dump(mode="json"),
                    "execution_logs": {"errors": res.errors, "warnings": res.warnings},
                }
            )
    finally:
        adapter.close()

    return {
        "schema_version": SCHEMA_VERSION,
        "captured_at": datetime.now(UTC).isoformat(),
        "scenario": args.scenario,
        "runs": runs_payload,
    }


def _is_default_database_url(raw_url: str | None) -> bool:
    """Return True if ``raw_url`` targets the default application SQLite DB file.

    Uses SQLAlchemy ``make_url()`` so driver-qualified SQLite URLs (such as
    ``sqlite+pysqlite:///`` and ``sqlite+pysqlite:////``) are detected alongside
    ``sqlite:///``. Normalizes ``file:`` URIs, query strings, fragments,
    percent-encoding, relative paths (against both ``BACKEND_DIR`` and ``cwd``),
    ``.`` / ``..`` segments, slash direction, and platform case (Windows).

    Hardlinks or exotic SQLite VFS aliases are outside pure path normalization;
    always pass ``sqlite:///:memory:`` or a fresh temporary database path.
    """
    if raw_url is None or not raw_url.strip():
        return True
    url_text = raw_url.strip()
    if url_text == DEFAULT_DATABASE_URL:
        return True

    # Strip fragment before SQLAlchemy parsing so `#frag` cannot hide inside db path.
    url_no_frag = url_text.split("#", 1)[0]
    try:
        parsed = make_url(url_no_frag)
    except ArgumentError:
        return False

    if parsed.get_backend_name() != "sqlite":
        return False

    db_target = parsed.database
    if not db_target or db_target == ":memory:":
        return False

    tail = unquote(db_target.split("?", 1)[0].split("#", 1)[0])
    if tail.lower().startswith("file:"):
        tail = tail[len("file:") :]
        if tail.startswith("//localhost/"):
            tail = tail[len("//localhost") :]
        elif tail.startswith("//"):
            tail = tail[2:]
    # Strip leading slash before Windows drive letter (e.g., /C:/... from ////{abs} or file:///).
    if len(tail) >= 3 and tail[0] == "/" and tail[2] == ":" and tail[1].isalpha():
        tail = tail[1:]
    if not tail or tail == ":memory:":
        return False

    try:
        default_norm = os.path.normcase(str(DEFAULT_SQLITE_DB_PATH.resolve()))
    except OSError:
        return False

    candidate = Path(tail)
    candidate_roots = (
        [candidate]
        if candidate.is_absolute()
        else [BACKEND_DIR / candidate, Path.cwd() / candidate, REPO_ROOT / candidate]
    )
    for path_opt in candidate_roots:
        try:
            if os.path.normcase(str(path_opt.resolve())) == default_norm:
                return True
        except OSError:
            continue
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Capture or validate real NVIDIA GPU trace archives."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cap = sub.add_parser("capture", help="Execute a live GPU scenario against vLLM.")
    cap.add_argument("--scenario", choices=SCENARIO_IDS, required=True)
    cap.add_argument("--base-url", required=True)
    cap.add_argument("--model-name", required=True)
    cap.add_argument("--launch-command", default="")
    cap.add_argument("--vllm-pid", type=int, default=None)
    cap.add_argument("--confirm-colocation", action="store_true")
    cap.add_argument("--allow-cpu-smoke", action="store_true")
    cap.add_argument(
        "--execution-mode",
        choices=[m.value for m in ExecutionMode],
        default="CLOSED_LOOP",
    )
    cap.add_argument(
        "--arrival-process", choices=[p.value for p in ArrivalProcess], default="FIXED"
    )
    cap.add_argument(
        "--overload-policy", choices=[p.value for p in OverloadPolicy], default="BLOCK"
    )
    cap.add_argument("--prompt-length", type=int, default=512)
    cap.add_argument("--output-length", type=int, default=128)
    cap.add_argument("--concurrency", type=int, default=4)
    cap.add_argument("--max-in-flight", type=int, default=None)
    cap.add_argument("--arrival-rate-rps", type=float, default=None)
    cap.add_argument("--request-count", type=int, default=20)
    cap.add_argument("--warmup-count", type=int, default=3)
    cap.add_argument("--repetitions", type=int, default=3)
    cap.add_argument("--sampling-interval-ms", type=int, default=500)
    cap.add_argument("--seed", type=int, default=42)
    cap.add_argument("--temperature", type=float, default=0.0)
    cap.add_argument("--model-config-json", type=Path, default=None)
    cap.add_argument("--tokenizer-config-json", type=Path, default=None)
    cap.add_argument("--theoretical-hw-json", type=Path, default=None)
    cap.add_argument("--hw-spec-source", default="")
    cap.add_argument(
        "--cache-control",
        choices=[c.value for c in CacheControlPolicy],
        default=CacheControlPolicy.UNIQUE_PREFIXES.value,
    )
    cap.add_argument("--output", type=Path, default=None)

    val = sub.add_parser("validate", help="Validate an existing JSON trace archive.")
    val.add_argument("archive", type=Path)

    ncu = sub.add_parser(
        "ncu-parse",
        help="Parse Nsight Compute CSV counters into achieved DRAM bandwidth MetricSamples.",
    )
    ncu.add_argument("csv_path", type=Path)
    ncu.add_argument("--benchmark-id", required=True)
    ncu.add_argument("--kernel-filter", default=None)
    ncu.add_argument("--output", type=Path, default=None)

    ev_e = sub.add_parser(
        "eval-run-e",
        help=(
            "Import a Run E trace archive into an isolated SQLite DB, execute all 9 diagnostic "
            "rules, and run evaluate_run_e_negative_control()."
        ),
    )
    ev_e.add_argument("archive", type=Path)
    ev_e.add_argument("--database-url", default="sqlite:///:memory:")
    ev_e.add_argument("--output", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.command == "eval-run-e":
        if _is_default_database_url(args.database_url):
            raise ValueError(
                "eval-run-e refuses to write to the application default database; "
                "use sqlite:///:memory: or an isolated --database-url."
            )
        resolved_url = resolve_database_url(args.database_url)
        archive = json.loads(args.archive.read_text(encoding="utf-8"))
        engine = create_db_engine(resolved_url)
        try:
            Base.metadata.create_all(engine)
            with Session(engine) as session:
                result = run_run_e_archive_evaluation(session, archive)
        finally:
            engine.dispose()
        rendered = json.dumps(result, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
            print(f"Saved Run E evaluation report to {args.output}")
        else:
            print(rendered)
        return 0 if result["overall_status"] == "NEGATIVE_CONTROL_PASSED" else 1
    if args.command == "ncu-parse":
        csv_text = args.csv_path.read_text(encoding="utf-8")
        samples = parse_ncu_dram_bandwidth_csv(
            csv_text,
            benchmark_id=args.benchmark_id,
            kernel_filter=args.kernel_filter,
        )
        rendered = json.dumps(samples, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
            print(f"Saved {len(samples)} Nsight Compute sample(s) to {args.output}")
        else:
            print(rendered)
        return 0
    if args.command == "validate":
        data = json.loads(args.archive.read_text(encoding="utf-8"))
        errs = validate_trace_archive(data)
        if errs:
            print(json.dumps({"valid": False, "errors": errs}, indent=2))
            return 1
        print(json.dumps({"valid": True, "errors": []}, indent=2))
        return 0

    archive = _capture_live_scenario(args)
    errs = validate_trace_archive(archive)
    if errs:
        print(f"ERROR: Captured archive failed validation: {errs}", file=sys.stderr)
        return 1
    out_path = args.output or (
        TRACES_DIR
        / f"{args.scenario}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(archive, indent=2) + "\n", encoding="utf-8")
    print(f"Saved validated trace archive to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
