"""Performance Validator: read-only audit of existing benchmark, trace, and profiler evidence.

Follows AGENTS.md Sections 4, 5, 7, 8, and 10:
- Never launches benchmarks, submits inference requests, or mutates persistent databases.
- Verifies manifest SHA-256 integrity, trace archive schemas, provenance honesty,
  repetition counts (>= 3), baseline/candidate comparability, and Nsight profiler evidence.
- Never fabricates missing metrics or treats a trace file's existence as proof of validity.
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from validation_agent.evidence.collector import compute_sha256_file
from validation_agent.orchestrator.contracts import (
    EvidenceKind,
    ProvenanceTag,
    StageResult,
    ValidationStageId,
    ValidationStatus,
)
from validation_agent.orchestrator.safety import (
    scan_for_secrets,
    validate_safe_relative_path,
)
from validation_agent.validators.base import ValidatorContext

MIN_INDEPENDENT_REPETITIONS = 3
_VALID_PROVENANCE = frozenset(tag.value for tag in ProvenanceTag)
_FORBIDDEN_NCU_SUBSTRINGS = ("nvml", "memory_util", "dram_active", "vram")


def _make_check(
    *,
    check_id: str,
    status: ValidationStatus,
    provenance: ProvenanceTag,
    duration_s: float,
    summary: str,
    details: dict[str, Any],
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "status": status.value,
        "provenance": provenance.value,
        "timestamp": datetime.now(UTC).isoformat(),
        "duration_s": round(max(0.0, duration_s), 4),
        "summary": summary,
        "details": details,
    }


def _validate_colab_manifest(colab_dir: Path) -> dict[str, Any]:
    """Verify ``artifacts/colab_experiments/manifest.json`` sizes, SHA-256s, and secret hygiene."""
    manifest_path = colab_dir / "manifest.json"
    if not manifest_path.is_file():
        return {"present": False, "valid": False, "errors": [], "files_verified": 0}

    errors: list[str] = []
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
    except OSError as exc:
        return {
            "present": True,
            "valid": False,
            "errors": [f"read_error:{exc}"],
            "files_verified": 0,
        }

    leaked = scan_for_secrets(raw_text)
    if leaked:
        errors.append(f"secret_detected_in_manifest:{leaked}")

    try:
        manifest = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return {
            "present": True,
            "valid": False,
            "errors": [f"malformed_manifest_json:{exc}"],
            "files_verified": 0,
        }

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        errors.append("manifest_missing_files_list")
        return {"present": True, "valid": False, "errors": errors, "files_verified": 0}

    verified = 0
    for entry in files:
        if not isinstance(entry, dict) or not entry.get("filename"):
            errors.append("manifest_entry_missing_filename")
            continue
        filename = str(entry["filename"])
        try:
            safe_rel = validate_safe_relative_path(filename)
        except ValueError:
            errors.append(f"manifest_unsafe_path:{filename}")
            continue
        fpath = (colab_dir / safe_rel).resolve(strict=False)
        if not fpath.is_file():
            errors.append(f"manifest_missing_file:{filename}")
            continue
        actual_sha, actual_size = compute_sha256_file(fpath)
        expected_size = entry.get("size_bytes")
        expected_sha = str(entry.get("sha256") or "").strip().lower()
        if expected_size is not None and actual_size != expected_size:
            errors.append(
                f"manifest_size_mismatch:{filename}(expected={expected_size},actual={actual_size})"
            )
            continue
        if not expected_sha or actual_sha != expected_sha:
            errors.append(
                f"manifest_sha256_mismatch:{filename}"
                f"(expected={expected_sha[:12]},actual={actual_sha[:12]})"
            )
            continue
        verified += 1

    return {
        "present": True,
        "valid": len(errors) == 0,
        "provenance": manifest.get("provenance"),
        "files_verified": verified,
        "errors": errors,
    }


def _validate_trace_archive_payload(
    data: dict[str, Any], filename: str
) -> dict[str, Any]:
    """Validate an AIPI portable trace archive (matching scripts/capture_real_gpu.py contract)."""
    errors: list[str] = []
    warnings: list[str] = []
    provenance_counts: dict[str, int] = {}
    rep_groups: dict[str, set[int]] = {}
    diagnostics: dict[str, Any] = {
        "throughput_tokens_per_s": [],
        "ttft_ms": [],
        "tpot_ms": [],
        "error_rate": [],
        "gpu_sm_utilization_pct": [],
        "gpu_vram_used_mib": [],
    }
    models: set[str] = set()
    gpus: set[str] = set()

    if data.get("schema_version") != "1.0.0":
        errors.append(
            f"{filename}:unexpected_schema_version:{data.get('schema_version')}"
        )

    runs = data.get("runs")
    if not isinstance(runs, list) or not runs:
        errors.append(f"{filename}:missing_or_empty_runs")
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "provenance_counts": provenance_counts,
            "diagnostics": diagnostics,
        }

    for idx, entry in enumerate(runs):
        if not isinstance(entry, dict):
            errors.append(f"{filename}:run_{idx}_not_object")
            continue
        bench = entry.get("benchmark_run")
        if not isinstance(bench, dict) or not bench.get("id"):
            errors.append(f"{filename}:run_{idx}_missing_benchmark_run_or_id")
            continue

        model_spec = (
            entry.get("model_spec") if isinstance(entry.get("model_spec"), dict) else {}
        )
        hw = (
            entry.get("hardware_profile")
            if isinstance(entry.get("hardware_profile"), dict)
            else {}
        )
        if model_spec.get("model_name"):
            models.add(str(model_spec["model_name"]))
        else:
            errors.append(f"{filename}:run_{idx}_missing_model_name")
        if hw.get("gpu_model"):
            gpus.add(str(hw["gpu_model"]))
        else:
            warnings.append(f"{filename}:run_{idx}_missing_gpu_model")

        rep_group = bench.get("repetition_group_id")
        rep_index = bench.get("repetition_index")
        if rep_group is not None and rep_index is not None:
            rep_groups.setdefault(str(rep_group), set()).add(int(rep_index))

        samples = entry.get("metric_samples")
        if not isinstance(samples, list):
            errors.append(f"{filename}:run_{idx}_invalid_metric_samples")
            continue

        for s_idx, sample in enumerate(samples):
            if not isinstance(sample, dict):
                errors.append(f"{filename}:run_{idx}_sample_{s_idx}_not_object")
                continue
            prov = sample.get("provenance")
            if prov not in _VALID_PROVENANCE:
                errors.append(
                    f"{filename}:run_{idx}_sample_{s_idx}_invalid_provenance:{prov}"
                )
                continue
            provenance_counts[prov] = provenance_counts.get(prov, 0) + 1
            if not sample.get("unit"):
                errors.append(f"{filename}:run_{idx}_sample_{s_idx}_missing_unit")
            val = sample.get("value")
            if prov == ProvenanceTag.UNAVAILABLE.value and val is not None:
                errors.append(
                    f"{filename}:run_{idx}_sample_{s_idx}_unavailable_has_value"
                )
            if prov != ProvenanceTag.UNAVAILABLE.value and val is None:
                errors.append(
                    f"{filename}:run_{idx}_sample_{s_idx}_missing_value_for_{prov}"
                )

            if prov == ProvenanceTag.MEASURED.value and isinstance(val, (int, float)):
                mname = str(sample.get("metric_name") or "")
                if mname in {"output_tokens_per_sec", "throughput_tokens_per_sec"}:
                    diagnostics["throughput_tokens_per_s"].append(float(val))
                elif mname in {"ttft_ms.mean", "client_ttft_mean_ms"}:
                    diagnostics["ttft_ms"].append(float(val))
                elif mname in {"tpot_ms.mean", "client_tpot_mean_ms"}:
                    diagnostics["tpot_ms"].append(float(val))
                elif mname in {"error_rate", "request_error_rate"}:
                    diagnostics["error_rate"].append(float(val))
                elif mname == "gpu_sm_utilization_pct":
                    diagnostics["gpu_sm_utilization_pct"].append(float(val))
                elif mname == "gpu_vram_used_mib":
                    diagnostics["gpu_vram_used_mib"].append(float(val))

    for group_id, indices in sorted(rep_groups.items()):
        if len(indices) < MIN_INDEPENDENT_REPETITIONS:
            errors.append(
                f"{filename}:insufficient_repetitions:{group_id}"
                f"(count={len(indices)},required>={MIN_INDEPENDENT_REPETITIONS})"
            )

    return {
        "valid": len(errors) == 0,
        "run_count": len(runs),
        "models": sorted(models),
        "gpus": sorted(gpus),
        "repetition_groups": {k: len(v) for k, v in sorted(rep_groups.items())},
        "provenance_counts": provenance_counts,
        "diagnostics": {
            k: round(statistics.median(v), 4) if v else None
            for k, v in diagnostics.items()
        },
        "errors": errors,
        "warnings": warnings,
    }


def _evaluate_experiment_bundle(data: dict[str, Any], filename: str) -> dict[str, Any]:
    """Audit a Colab experiment results bundle for completeness, repetitions, and comparability."""
    errors: list[str] = []
    warnings: list[str] = []

    model = data.get("model")
    if not model:
        errors.append(f"{filename}:missing_model_metadata")
    runs = data.get("runs")
    if not isinstance(runs, list) or not runs:
        errors.append(f"{filename}:missing_or_empty_runs")
        return {"valid": False, "errors": errors, "warnings": warnings}

    by_config: dict[str, list[dict[str, Any]]] = {}
    for idx, run in enumerate(runs):
        if not isinstance(run, dict):
            errors.append(f"{filename}:run_{idx}_not_object")
            continue
        cfg = str(run.get("configuration") or "UNKNOWN")
        by_config.setdefault(cfg, []).append(run)
        if run.get("aggregate_throughput_tokens_per_second") is None:
            errors.append(f"{filename}:run_{idx}_missing_throughput")

    for cfg, cfg_runs in sorted(by_config.items()):
        if len(cfg_runs) < MIN_INDEPENDENT_REPETITIONS:
            errors.append(
                f"{filename}:insufficient_repetitions:{cfg}"
                f"(count={len(cfg_runs)},required>={MIN_INDEPENDENT_REPETITIONS})"
            )

    # Check baseline vs candidate comparability before computing any delta.
    comparison: dict[str, Any] | None = None
    if "BASELINE" in by_config and "CANDIDATE" in by_config:
        base_runs = by_config["BASELINE"]
        cand_runs = by_config["CANDIDATE"]
        diff_fields: dict[str, Any] = {}
        for field in (
            "prompt_tokens_target",
            "max_tokens",
            "concurrency",
            "dtype",
            "gpu_uuid",
        ):
            base_vals = {r.get(field) for r in base_runs}
            cand_vals = {r.get(field) for r in cand_runs}
            if base_vals != cand_vals:
                diff_fields[field] = {
                    "baseline": sorted(str(v) for v in base_vals),
                    "candidate": sorted(str(v) for v in cand_vals),
                }

        # Comparable only when workload dimensions (prompt_tokens_target, max_tokens, concurrency)
        # and hardware identity match across baseline and candidate.
        blocking_diffs = {
            k: v
            for k, v in diff_fields.items()
            if k in {"prompt_tokens_target", "max_tokens", "concurrency", "gpu_uuid"}
        }
        comparable = len(blocking_diffs) == 0 and (
            len(base_runs) >= MIN_INDEPENDENT_REPETITIONS
            and len(cand_runs) >= MIN_INDEPENDENT_REPETITIONS
        )
        base_tps = [
            float(r["aggregate_throughput_tokens_per_second"])
            for r in base_runs
            if isinstance(r.get("aggregate_throughput_tokens_per_second"), (int, float))
        ]
        cand_tps = [
            float(r["aggregate_throughput_tokens_per_second"])
            for r in cand_runs
            if isinstance(r.get("aggregate_throughput_tokens_per_second"), (int, float))
        ]
        if comparable and base_tps and cand_tps:
            base_med = statistics.median(base_tps)
            cand_med = statistics.median(cand_tps)
            pct_delta = (
                round(((cand_med - base_med) / base_med) * 100.0, 2)
                if base_med > 0
                else None
            )
            comparison = {
                "comparable": True,
                "config_differences": diff_fields,
                "baseline_median_throughput_tps": round(base_med, 3),
                "candidate_median_throughput_tps": round(cand_med, 3),
                "throughput_delta_pct": pct_delta,
                "provenance": ProvenanceTag.MEASURED.value,
            }
        else:
            warnings.append(
                f"{filename}: Baseline and candidate runs are not directly comparable "
                f"(differences={sorted(blocking_diffs)}); performance improvement not claimed."
            )
            comparison = {
                "comparable": False,
                "config_differences": diff_fields,
                "blocking_differences": blocking_diffs,
                "throughput_delta_pct": None,
                "provenance": ProvenanceTag.UNAVAILABLE.value,
            }

    total_reqs = sum(int(r.get("completed", 0)) for r in runs if isinstance(r, dict))
    failed_reqs = sum(int(r.get("failed", 0)) for r in runs if isinstance(r, dict))
    error_rate = round(failed_reqs / total_reqs, 6) if total_reqs > 0 else None

    return {
        "valid": len(errors) == 0,
        "experiment": data.get("experiment"),
        "model": model,
        "concurrency": data.get("concurrency"),
        "max_tokens": data.get("max_tokens"),
        "run_counts_by_config": {k: len(v) for k, v in sorted(by_config.items())},
        "error_rate": error_rate,
        "comparison": comparison,
        "errors": errors,
        "warnings": warnings,
    }


def _validate_profiler_artifacts(traces_dir: Path) -> dict[str, Any]:
    """Inspect existing Nsight Systems and Nsight Compute files without assuming validity."""
    nsys_files: list[str] = []
    ncu_files: list[str] = []
    errors: list[str] = []
    warnings: list[str] = []
    kernel_evidence_valid = False
    cuda_api_evidence_valid = False

    if not traces_dir.is_dir():
        return {
            "nsys_files": [],
            "ncu_files": [],
            "kernel_level_evidence_available": False,
            "cuda_api_overhead_evidence_available": False,
            "errors": [],
            "warnings": [],
        }

    for fpath in sorted(traces_dir.rglob("*")):
        if not fpath.is_file():
            continue
        name_low = fpath.name.lower()
        rel = fpath.relative_to(traces_dir).as_posix()

        if name_low.endswith(".nsys-rep") or (
            "nsys" in name_low and name_low.endswith(".txt")
        ):
            nsys_files.append(rel)
            if fpath.stat().st_size == 0:
                errors.append(f"empty_nsys_trace:{rel}")
            else:
                cuda_api_evidence_valid = True

        elif "ncu" in name_low and name_low.endswith(".csv"):
            ncu_files.append(rel)
            text = fpath.read_text(encoding="utf-8", errors="replace")
            if not text.strip():
                errors.append(f"empty_ncu_csv:{rel}")
                continue
            first_line = text.splitlines()[0]
            required_cols = (
                "ID",
                "Kernel Name",
                "Metric Name",
                "Metric Unit",
                "Metric Value",
            )
            missing_cols = [c for c in required_cols if c not in first_line]
            if missing_cols:
                errors.append(f"invalid_ncu_csv_headers:{rel}:missing={missing_cols}")
            elif any(tok in text.lower() for tok in _FORBIDDEN_NCU_SUBSTRINGS):
                errors.append(f"forbidden_non_ncu_metric_in_csv:{rel}")
            else:
                kernel_evidence_valid = True

    if not ncu_files:
        warnings.append("No Nsight Compute (.csv) kernel-level evidence found.")
    if not nsys_files:
        warnings.append(
            "No Nsight Systems (.nsys-rep/.txt) CUDA API trace evidence found."
        )

    return {
        "nsys_files": nsys_files,
        "ncu_files": ncu_files,
        "kernel_level_evidence_available": kernel_evidence_valid,
        "cuda_api_overhead_evidence_available": cuda_api_evidence_valid,
        "errors": errors,
        "warnings": warnings,
    }


class PerformanceValidator:
    """Read-only validator for existing benchmark, trace, and profiler evidence."""

    stage_id = ValidationStageId.PERFORMANCE

    def run(self, context: ValidatorContext) -> StageResult:
        """Audit existing performance artifacts strictly read-only without running benchmarks."""
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()
        errors: list[str] = []
        warnings: list[str] = []
        evidence_ids: list[str] = []
        checks: list[dict[str, Any]] = []

        target = context.target_project_root
        colab_dir = target / "artifacts" / "colab_experiments"
        traces_dir = target / "data" / "traces"

        # 1. Manifest integrity check (artifacts/colab_experiments/manifest.json).
        manifest_res = _validate_colab_manifest(colab_dir)
        if manifest_res["present"]:
            errors.extend(manifest_res["errors"])
            checks.append(
                _make_check(
                    check_id="perf.manifest_integrity",
                    status=(
                        ValidationStatus.PASSED
                        if manifest_res["valid"]
                        else ValidationStatus.FAILED
                    ),
                    provenance=ProvenanceTag.MEASURED,
                    duration_s=0.0,
                    summary=(
                        f"Colab artifact manifest verified ({manifest_res['files_verified']} file(s))."
                        if manifest_res["valid"]
                        else f"Colab artifact manifest failed ({len(manifest_res['errors'])} error(s))."
                    ),
                    details=manifest_res,
                )
            )
        else:
            checks.append(
                _make_check(
                    check_id="perf.manifest_integrity",
                    status=ValidationStatus.UNAVAILABLE,
                    provenance=ProvenanceTag.UNAVAILABLE,
                    duration_s=0.0,
                    summary="No artifacts/colab_experiments/manifest.json present.",
                    details=manifest_res,
                )
            )

        # 2. Discover & validate trace archives and experiment JSON bundles.
        trace_reports: dict[str, Any] = {}
        experiment_reports: dict[str, Any] = {}
        all_provenances: set[str] = set()

        candidate_json_files: list[Path] = []
        if traces_dir.is_dir():
            candidate_json_files.extend(sorted(traces_dir.rglob("*.json")))
        if colab_dir.is_dir():
            candidate_json_files.extend(sorted(colab_dir.glob("*results*.json")))

        for jf in candidate_json_files:
            rel = jf.relative_to(target).as_posix()
            try:
                raw = jf.read_text(encoding="utf-8")
                leaked = scan_for_secrets(raw)
                if leaked:
                    errors.append(f"secret_detected_in_perf_artifact:{rel}:{leaked}")
                    continue
                payload = json.loads(raw)
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"malformed_benchmark_json:{rel}:{type(exc).__name__}")
                continue

            if not isinstance(payload, dict):
                errors.append(f"malformed_benchmark_json:{rel}:root_not_object")
                continue

            if "schema_version" in payload:
                tr = _validate_trace_archive_payload(payload, rel)
                trace_reports[rel] = tr
                errors.extend(tr["errors"])
                warnings.extend(tr["warnings"])
                all_provenances.update(tr["provenance_counts"].keys())
            elif "runs" in payload:
                er = _evaluate_experiment_bundle(payload, rel)
                experiment_reports[rel] = er
                errors.extend(er["errors"])
                warnings.extend(er["warnings"])
                if manifest_res.get("provenance") in _VALID_PROVENANCE:
                    all_provenances.add(str(manifest_res["provenance"]))

        # 3. Validate Nsight Systems / Nsight Compute profiler evidence.
        profiler_res = _validate_profiler_artifacts(traces_dir)
        errors.extend(profiler_res["errors"])
        warnings.extend(profiler_res["warnings"])
        checks.append(
            _make_check(
                check_id="perf.profiler_evidence",
                status=(
                    ValidationStatus.FAILED
                    if profiler_res["errors"]
                    else (
                        ValidationStatus.PASSED
                        if (
                            profiler_res["kernel_level_evidence_available"]
                            or profiler_res["cuda_api_overhead_evidence_available"]
                        )
                        else ValidationStatus.UNAVAILABLE
                    )
                ),
                provenance=(
                    ProvenanceTag.MEASURED
                    if (
                        profiler_res["kernel_level_evidence_available"]
                        or profiler_res["cuda_api_overhead_evidence_available"]
                    )
                    else ProvenanceTag.UNAVAILABLE
                ),
                duration_s=0.0,
                summary=(
                    f"Kernel evidence={profiler_res['kernel_level_evidence_available']}, "
                    f"CUDA API evidence={profiler_res['cuda_api_overhead_evidence_available']}."
                ),
                details=profiler_res,
            )
        )

        # Determine overall performance evidence status & provenance.
        has_any_evidence = bool(
            trace_reports
            or experiment_reports
            or manifest_res["present"]
            or profiler_res["nsys_files"]
            or profiler_res["ncu_files"]
        )
        non_measured_only = (
            bool(all_provenances)
            and ProvenanceTag.MEASURED.value not in all_provenances
        )
        if non_measured_only:
            warnings.append(
                f"Only non-MEASURED performance evidence found ({sorted(all_provenances)}); "
                "cannot claim real hardware performance validation."
            )

        summary_payload = {
            "evidence_found": has_any_evidence,
            "live_benchmark_executed": False,
            "live_experiment_requires_explicit_approval": True,
            "observed_provenances": sorted(all_provenances),
            "manifest_integrity": manifest_res,
            "trace_archives": trace_reports,
            "experiment_bundles": experiment_reports,
            "profiler_evidence": profiler_res,
            "checks": checks,
        }

        stage_provenance = (
            ProvenanceTag.MEASURED
            if (has_any_evidence and not non_measured_only)
            else (
                ProvenanceTag.SIMULATED
                if ProvenanceTag.SIMULATED.value in all_provenances
                else ProvenanceTag.UNAVAILABLE
            )
        )
        ev = context.evidence_collector.collect_json(
            stage_id=self.stage_id,
            kind=EvidenceKind.JSON_ARTIFACT,
            relative_path="performance/performance_validation.json",
            payload=summary_payload,
            provenance=stage_provenance,
            evidence_id="performance-validation-summary",
        )
        evidence_ids.append(ev.evidence_id)

        if errors:
            status = ValidationStatus.FAILED
            summary_msg = (
                f"Performance evidence validation failed ({len(errors)} error(s))."
            )
        elif not has_any_evidence:
            status = ValidationStatus.UNAVAILABLE
            summary_msg = (
                "No existing performance evidence found; live benchmarking requires explicit "
                "per-run approval."
            )
            warnings.append(
                "No existing benchmark or trace artifacts found in target project."
            )
        else:
            status = ValidationStatus.PASSED
            summary_msg = (
                f"Validated {len(trace_reports)} trace archive(s) and "
                f"{len(experiment_reports)} experiment bundle(s) read-only."
            )

        completed_at = datetime.now(UTC)
        return StageResult(
            stage_id=self.stage_id,
            status=status,
            provenance=stage_provenance,
            started_at=started_at,
            completed_at=completed_at,
            duration_s=round(time.perf_counter() - t0, 4),
            summary=summary_msg,
            evidence_ids=evidence_ids,
            warnings=warnings,
            errors=errors,
            details=summary_payload,
        )
