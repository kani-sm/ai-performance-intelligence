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
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy.orm import Session  # noqa: E402

from app.core.enums import (  # noqa: E402
    ArrivalProcess,
    CacheControlPolicy,
    ExecutionMode,
    OverloadPolicy,
    ProvenanceTag,
)
from app.core.security import validate_launch_command_no_secrets  # noqa: E402
from app.data.models import (  # noqa: E402
    BenchmarkRun,
    HardwareProfile,
    MetricSample,
    ModelSpec,
    Workload,
)
from app.data.schemas import (  # noqa: E402
    BenchmarkRunCreate,
    HardwareProfileCreate,
    MetricSampleCreate,
    ModelSpecCreate,
    WorkloadCreate,
)
from app.measurement import (  # noqa: E402
    BenchmarkRunConfig,
    BenchmarkRunner,
    HardwareDiscoveryCollector,
    RequestInvocation,
    RequestObservation,
    TelemetrySampler,
    VLLMAdapter,
    build_metric_availability_report,
    discover_model_spec,
    verify_gpu_colocation,
)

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


def evaluate_run_b_preemption_hypothesis(
    preemption_counts: Sequence[float],
    kv_cache_ratios: Sequence[float],
) -> dict[str, Any]:
    """Validate Run B: high VRAM/KV-cache alone does NOT prove preemption occurred."""
    delta = (
        (max(preemption_counts) - min(preemption_counts)) if len(preemption_counts) >= 2 else 0.0
    )
    max_kv = max(kv_cache_ratios) if kv_cache_ratios else None
    preemption_observed = delta > 0.0
    if not preemption_counts:
        status = "INSUFFICIENT_EVIDENCE"
        reason = "Preemption counter metric was not exposed or collected."
    elif preemption_observed:
        status = "PREEMPTION_VALIDATED"
        reason = f"Preemption counter increased by {delta:.1f} during the constrained run."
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
    client_queueing = (max_client_q is not None and max_client_q > 5.0) or dropped_count > 0
    server_queueing = max_server_wait is not None and max_server_wait >= 1.0

    if not server_waiting_requests and not client_queue_delays_ms and dropped_count == 0:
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
            if prov == ProvenanceTag.UNAVAILABLE.value and sample.get("value") is not None:
                errors.append(f"run_{idx}_sample_{s_idx}_unavailable_has_value")
            if prov != ProvenanceTag.UNAVAILABLE.value and sample.get("value") is None:
                errors.append(f"run_{idx}_sample_{s_idx}_missing_value_for_{prov}")

    return errors


def import_trace_archive_to_sqlite(session: Session, archive: dict[str, Any]) -> list[str]:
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


def _make_vllm_executor(adapter: VLLMAdapter, model_name: str) -> Any:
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
        hw_collector = HardwareDiscoveryCollector()
        hw_initial = hw_collector.discover()
        coloc = verify_gpu_colocation(
            endpoint_url=args.base_url,
            explicit_colocation_confirmed=args.confirm_colocation,
            gpu_uuid=hw_initial.profile.gpu_uuid if hw_initial.profile else None,
            target_pid=args.vllm_pid,
            gpu_process_pids=hw_initial.gpu_process_pids,
        )
        if not coloc.attach_gpu_telemetry and not args.allow_cpu_smoke:
            raise RuntimeError(
                "GPU co-location could not be verified. Warnings: " + " | ".join(coloc.warnings)
            )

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
                _make_vllm_executor(adapter, args.model_name),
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
                        "environment_snapshot_json": {"colocation": coloc.model_dump(mode="json")},
                        "started_at": res.started_at.isoformat() if res.started_at else None,
                        "completed_at": res.completed_at.isoformat() if res.completed_at else None,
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
        "--execution-mode", choices=[m.value for m in ExecutionMode], default="CLOSED_LOOP"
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
    cap.add_argument(
        "--cache-control",
        choices=[c.value for c in CacheControlPolicy],
        default=CacheControlPolicy.UNIQUE_PREFIXES.value,
    )
    cap.add_argument("--output", type=Path, default=None)

    val = sub.add_parser("validate", help="Validate an existing JSON trace archive.")
    val.add_argument("archive", type=Path)

    args = parser.parse_args(argv)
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
        TRACES_DIR / f"{args.scenario}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(archive, indent=2) + "\n", encoding="utf-8")
    print(f"Saved validated trace archive to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
