"""Export Mode artifact generation and observed configuration verification.

Safety rules (AGENTS.md Sections 8 & 11):
- NEVER restart or modify an external inference server automatically.
- NEVER execute generated launch commands.
- NEVER claim a proposed flag was applied until verified against observed server config.
- Emit explicit rollback commands and step-by-step reproduction instructions.
"""

from __future__ import annotations

import shlex
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.core.enums import ConfigVerificationStatus
from app.core.security import validate_launch_command_no_secrets
from app.data.models import BenchmarkRun, HardwareProfile, ModelSpec
from app.experimentation.capability_registry import (
    VLLM_FLAG_REGISTRY,
    build_vllm_launch_command,
    normalize_option_key,
    validate_vllm_config,
)


class RuntimeContext(BaseModel):
    """Explicit runtime environment context distinct from historical DB records.

    All fields are optional so missing runtime observations stay explicitly unset
    and produce ``UNVERIFIED`` validation states rather than fabricating defaults.
    """

    model_config = ConfigDict(extra="forbid")

    vllm_version: str | None = None
    gpu_model: str | None = None
    compute_capability: str | None = None
    memory_capacity_gb: float | None = None
    gpu_count: int | None = None
    model_name: str | None = None
    model_revision: str | None = None
    num_layers: int | None = None
    hidden_size: int | None = None
    num_attention_heads: int | None = None
    num_kv_heads: int | None = None
    intermediate_size: int | None = None
    vocab_size: int | None = None
    tensor_parallel_size: int | None = None
    weight_dtype: str | None = None
    metadata_source: str = "USER_SUPPLIED_RUNTIME_CONTEXT"


def parse_vllm_command_flags(command: str | None) -> dict[str, Any]:
    """Safely parse allowlisted flags from a recorded ``vllm serve`` command string.

    Never executes the command. Ignores unparseable tokens rather than failing.
    """
    if not command or not command.strip():
        return {}
    validate_launch_command_no_secrets(command)
    try:
        tokens = shlex.split(command)
    except ValueError:
        return {}

    parsed: dict[str, Any] = {}
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.startswith("--"):
            if "=" in tok:
                raw_key, raw_val = tok.split("=", 1)
                key = normalize_option_key(raw_key)
                spec = VLLM_FLAG_REGISTRY.get(key)
                if spec is not None:
                    parsed[key] = _coerce_flag_value(raw_val, spec.value_kind)
            else:
                key = normalize_option_key(tok)
                spec = VLLM_FLAG_REGISTRY.get(key)
                if spec is not None:
                    if spec.value_kind == "bool":
                        parsed[key] = True
                    elif idx + 1 < len(tokens) and not tokens[idx + 1].startswith("--"):
                        parsed[key] = _coerce_flag_value(tokens[idx + 1], spec.value_kind)
                        idx += 1
        idx += 1
    return parsed


def _coerce_flag_value(raw_val: str, value_kind: str) -> Any:
    if value_kind == "bool":
        return raw_val.strip().lower() in {"1", "true", "yes"}
    if value_kind == "int":
        try:
            return int(raw_val)
        except ValueError:
            return raw_val
    if value_kind == "float":
        try:
            return float(raw_val)
        except ValueError:
            return raw_val
    return raw_val.strip().lower()


def compute_flag_diff(
    baseline_config: dict[str, Any],
    candidate_config: dict[str, Any],
) -> dict[str, Any]:
    """Compute normalized flag-level diff between baseline and candidate configs."""
    base_norm = {normalize_option_key(k): v for k, v in baseline_config.items()}
    cand_norm = {normalize_option_key(k): v for k, v in candidate_config.items()}
    all_keys = sorted(set(base_norm.keys()) | set(cand_norm.keys()))

    added: dict[str, Any] = {}
    removed: dict[str, Any] = {}
    changed: dict[str, dict[str, Any]] = {}

    for key in all_keys:
        in_base = key in base_norm
        in_cand = key in cand_norm
        if in_cand and not in_base:
            added[key] = cand_norm[key]
        elif in_base and not in_cand:
            removed[key] = base_norm[key]
        elif base_norm[key] != cand_norm[key]:
            changed[key] = {"baseline": base_norm[key], "candidate": cand_norm[key]}

    changed_count = len(added) + len(removed) + len(changed)
    return {
        "added": added,
        "removed": removed,
        "changed": changed,
        "changed_dimensions_count": changed_count,
        "single_dimension_change": changed_count == 1,
    }


def _coerce_runtime_context(
    runtime_context: RuntimeContext | dict[str, Any] | None,
) -> RuntimeContext | None:
    if runtime_context is None:
        return None
    if isinstance(runtime_context, RuntimeContext):
        return runtime_context
    return RuntimeContext.model_validate(runtime_context)


def _missing_runtime_fields(rt: RuntimeContext) -> list[str]:
    required = (
        "vllm_version",
        "gpu_model",
        "compute_capability",
        "memory_capacity_gb",
        "gpu_count",
        "model_name",
    )
    missing: list[str] = []
    for field_name in required:
        val = getattr(rt, field_name)
        if val is None or (isinstance(val, str) and not val.strip()):
            missing.append(field_name)
    return missing


def _build_historical_context(
    baseline_run: BenchmarkRun,
    model_spec: ModelSpec | None,
    hardware: HardwareProfile | None,
) -> dict[str, Any]:
    return {
        "benchmark_run_id": baseline_run.id,
        "vllm_version": baseline_run.vllm_version,
        "full_vllm_launch_command": baseline_run.full_vllm_launch_command,
        "launch_command_available": bool(baseline_run.full_vllm_launch_command),
        "gpu_model": hardware.gpu_model if hardware else None,
        "gpu_uuid": hardware.gpu_uuid if hardware else None,
        "compute_capability": hardware.compute_capability if hardware else None,
        "memory_capacity_gb": hardware.memory_capacity_gb if hardware else None,
        "model_name": model_spec.model_name if model_spec else None,
        "model_revision": model_spec.model_revision if model_spec else None,
        "num_layers": model_spec.num_layers if model_spec else None,
        "hidden_size": model_spec.hidden_size if model_spec else None,
        "num_attention_heads": model_spec.num_attention_heads if model_spec else None,
        "num_kv_heads": model_spec.num_kv_heads if model_spec else None,
        "intermediate_size": model_spec.intermediate_size if model_spec else None,
        "vocab_size": model_spec.vocab_size if model_spec else None,
        "weight_dtype": model_spec.weight_dtype if model_spec else None,
    }


def _runtime_validation_targets(
    rt: RuntimeContext,
) -> tuple[HardwareProfile | None, ModelSpec | None, str | None, int]:
    """Construct transient in-memory HardwareProfile/ModelSpec strictly from runtime context.

    Never mutates or falls back to historical DB records.
    """
    transient_hw: HardwareProfile | None = None
    if rt.gpu_model or rt.compute_capability or rt.memory_capacity_gb is not None:
        transient_hw = HardwareProfile(
            gpu_model=rt.gpu_model or "UNKNOWN_RUNTIME_GPU",
            compute_capability=rt.compute_capability,
            memory_capacity_gb=rt.memory_capacity_gb,
        )
    transient_ms: ModelSpec | None = None
    if rt.model_name or any(
        getattr(rt, f) is not None
        for f in (
            "num_layers",
            "hidden_size",
            "num_attention_heads",
            "num_kv_heads",
            "intermediate_size",
            "vocab_size",
            "weight_dtype",
        )
    ):
        transient_ms = ModelSpec(
            model_name=rt.model_name or "UNKNOWN_RUNTIME_MODEL",
            model_revision=rt.model_revision,
            num_layers=rt.num_layers,
            hidden_size=rt.hidden_size,
            num_attention_heads=rt.num_attention_heads,
            num_kv_heads=rt.num_kv_heads,
            intermediate_size=rt.intermediate_size,
            vocab_size=rt.vocab_size,
            weight_dtype=rt.weight_dtype,
        )
    gpu_count = rt.gpu_count if rt.gpu_count is not None else 1
    return transient_hw, transient_ms, rt.vllm_version, gpu_count


def generate_export_artifact(
    *,
    baseline_run: BenchmarkRun,
    model_spec: ModelSpec | None,
    hardware: HardwareProfile | None,
    baseline_config: dict[str, Any],
    candidate_config_delta: dict[str, Any],
    host: str = "127.0.0.1",
    candidate_port: int = 8001,
    available_gpu_count: int = 1,
    runtime_context: RuntimeContext | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a reviewable Export Mode launch artifact without restarting any server.

    When ``runtime_context`` is supplied, both baseline and candidate configurations are
    validated strictly against that runtime environment without mutating or silently
    mixing in historical database metadata. Existing callers omitting ``runtime_context``
    retain backward compatibility.
    """
    historical_context = _build_historical_context(baseline_run, model_spec, hardware)
    rt = _coerce_runtime_context(runtime_context)

    recorded_baseline_flags = (
        parse_vllm_command_flags(baseline_run.full_vllm_launch_command)
        if baseline_run.full_vllm_launch_command
        else {}
    )
    merged_baseline = {normalize_option_key(k): v for k, v in baseline_config.items()}
    if not merged_baseline and recorded_baseline_flags:
        merged_baseline = dict(recorded_baseline_flags)

    normalized_delta = {normalize_option_key(k): v for k, v in candidate_config_delta.items()}
    merged_candidate = {**merged_baseline, **normalized_delta}

    missing_rt_fields: list[str] = []
    if rt is not None:
        val_hw, val_ms, val_vllm_version, val_gpu_count = _runtime_validation_targets(rt)
        missing_rt_fields = _missing_runtime_fields(rt)
        target_model_name = rt.model_name
        rt_payload: dict[str, Any] | None = rt.model_dump()
    else:
        val_hw = hardware
        val_ms = model_spec
        val_vllm_version = baseline_run.vllm_version
        val_gpu_count = available_gpu_count
        target_model_name = model_spec.model_name if model_spec else None
        rt_payload = None

    baseline_validation = validate_vllm_config(
        merged_baseline,
        hardware=val_hw,
        model_spec=val_ms,
        vllm_version=val_vllm_version,
        available_gpu_count=val_gpu_count,
    )
    candidate_validation = validate_vllm_config(
        merged_candidate,
        hardware=val_hw,
        model_spec=val_ms,
        vllm_version=val_vllm_version,
        available_gpu_count=val_gpu_count,
    )
    flag_diff = compute_flag_diff(merged_baseline, merged_candidate)

    # Derive explicit runtime_validation_status without ever claiming VERIFIED on incomplete data.
    if (
        baseline_validation.compatibility_status == "BLOCKED"
        or candidate_validation.compatibility_status == "BLOCKED"
    ):
        runtime_validation_status = "BLOCKED"
    elif (
        missing_rt_fields
        or baseline_validation.compatibility_status == "UNVERIFIED"
        or candidate_validation.compatibility_status == "UNVERIFIED"
    ):
        runtime_validation_status = "UNVERIFIED"
    else:
        runtime_validation_status = "COMPATIBLE"

    # Generate an execution-ready candidate launch command ONLY when compatibility is established.
    launch_command: str | None = None
    launch_command_withheld_reason: str | None = None
    if not candidate_validation.compatible:
        launch_command_withheld_reason = (
            "Candidate configuration has blocking compatibility errors."
        )
    elif candidate_validation.compatibility_status != "COMPATIBLE" or missing_rt_fields:
        missing_note = (
            f" Missing runtime fields: {', '.join(missing_rt_fields)}." if missing_rt_fields else ""
        )
        launch_command_withheld_reason = (
            "Runtime compatibility is UNVERIFIED; execution-ready launch command withheld "
            f"until required runtime metadata is provided.{missing_note}"
        )
    elif not target_model_name or not target_model_name.strip():
        launch_command_withheld_reason = (
            "Model name is unavailable; cannot construct candidate launch command."
        )
    else:
        launch_command = build_vllm_launch_command(
            target_model_name,
            candidate_validation.normalized_config,
            host=host,
            port=candidate_port,
        )

    if baseline_run.full_vllm_launch_command:
        rollback_command = baseline_run.full_vllm_launch_command
        rollback_note = "Exact baseline launch command recorded on baseline BenchmarkRun."
        if merged_baseline != recorded_baseline_flags:
            baseline_definition_status = "NEWLY_DEFINED_EXPERIMENTAL_BASELINE"
            baseline_definition_note = (
                "Supplied baseline_config differs from recorded historical launch flags; "
                "treat as a newly defined experimental baseline."
            )
        else:
            baseline_definition_status = "RECORDED_HISTORICAL_BASELINE"
            baseline_definition_note = (
                "Baseline matches recorded historical full_vllm_launch_command."
            )
    else:
        rollback_command = None
        rollback_note = (
            "Historical baseline launch command is unavailable; stop the candidate process "
            "and continue using the original baseline server flags."
        )
        baseline_definition_status = "NEWLY_DEFINED_EXPERIMENTAL_BASELINE"
        baseline_definition_note = (
            "Historical full_vllm_launch_command is unavailable; this baseline is a newly "
            "defined experimental baseline and NOT a verified reproduction of the historical "
            "benchmark."
        )

    warnings: list[str] = []
    if (
        rt is not None
        and baseline_run.vllm_version
        and rt.vllm_version
        and (rt.vllm_version != baseline_run.vllm_version)
    ):
        warnings.append(
            f"Runtime vLLM version ({rt.vllm_version}) differs from historical benchmark "
            f"vLLM version ({baseline_run.vllm_version}); validation used runtime version."
        )
    if missing_rt_fields:
        warnings.append(
            "Incomplete runtime_context; missing fields: "
            f"{', '.join(missing_rt_fields)}. Compatibility remains UNVERIFIED."
        )
    for w in baseline_validation.warnings:
        warnings.append(f"[baseline] {w}")
    for w in candidate_validation.warnings:
        if w not in baseline_validation.warnings:
            warnings.append(f"[candidate] {w}")
    if launch_command_withheld_reason:
        warnings.append(launch_command_withheld_reason)
    if not flag_diff["single_dimension_change"]:
        warnings.append(
            f"Candidate changes {flag_diff['changed_dimensions_count']} configuration dimensions "
            "simultaneously. Prefer changing one dimension at a time during initial validation."
        )
    if not baseline_run.full_vllm_launch_command:
        warnings.append(baseline_definition_note)

    reproduction_instructions = [
        "1. Do NOT restart or modify the running baseline production server.",
        (
            f"2. Start a separate candidate vLLM process on port {candidate_port} using the "
            "reviewed launch command below (after confirming GPU headroom)."
        ),
        (
            f"3. Verify server readiness (GET http://{host}:{candidate_port}/health), exact "
            f"version (GET http://{host}:{candidate_port}/version), and actual launch arguments."
        ),
        (
            "4. Run at least 3 independent benchmark repetitions with identical workload, seed, "
            "cache-control policy, warm-up count, and measured request count."
        ),
        (
            "5. Run the versioned quality evaluation dataset against both baseline and candidate "
            "servers with identical prompt templates and sampling parameters."
        ),
        (
            "6. Attach the resulting candidate BenchmarkRun and quality evaluations to this "
            "experiment for configuration verification, statistical comparison, and quality gating."
        ),
    ]

    return {
        "mode": "EXPORT_ONLY",
        "applied_status": "NOT_APPLIED_EXPORT_ONLY",
        "requires_restart": (
            baseline_validation.requires_restart or candidate_validation.requires_restart
        ),
        "external_server_restarted": False,
        "baseline_run_id": baseline_run.id,
        "vllm_version": val_vllm_version,
        "historical_benchmark_context": historical_context,
        "runtime_context": rt_payload,
        "runtime_context_provided": rt is not None,
        "runtime_validation_status": runtime_validation_status,
        "baseline_definition_status": baseline_definition_status,
        "baseline_definition_note": baseline_definition_note,
        "baseline_compatibility": baseline_validation.model_dump(),
        "candidate_compatibility": candidate_validation.model_dump(),
        "candidate_launch_command": launch_command,
        "launch_command_withheld_reason": launch_command_withheld_reason,
        "rollback_command": rollback_command,
        "rollback_note": rollback_note,
        "baseline_config": merged_baseline,
        "candidate_config": candidate_validation.normalized_config or merged_candidate,
        "flag_diff": flag_diff,
        "compatibility_report": candidate_validation.model_dump(),
        "warnings": warnings,
        "reproduction_instructions": reproduction_instructions,
    }


def verify_applied_config(
    proposed_config: dict[str, Any],
    *,
    observed_config: dict[str, Any] | None = None,
    observed_launch_command: str | None = None,
) -> dict[str, Any]:
    """Verify whether observed candidate server configuration matches proposed flags."""
    proposed_norm = {normalize_option_key(k): v for k, v in proposed_config.items()}
    observed_norm: dict[str, Any] = {}
    source = "NONE"

    if observed_config is not None:
        observed_norm = {normalize_option_key(k): v for k, v in observed_config.items()}
        source = "OBSERVED_CONFIG_DICT"
    elif observed_launch_command:
        observed_norm = parse_vllm_command_flags(observed_launch_command)
        source = "OBSERVED_LAUNCH_COMMAND"

    if not observed_norm:
        return {
            "verification_status": ConfigVerificationStatus.UNVERIFIED.value,
            "source": source,
            "matched_flags": {},
            "mismatched_flags": {},
            "missing_flags": sorted(proposed_norm.keys()),
            "reason": (
                "Observed candidate configuration was not supplied or contained no parseable "
                "allowlisted flags; cannot claim proposed flags were applied."
            ),
        }

    matched: dict[str, Any] = {}
    mismatched: dict[str, dict[str, Any]] = {}
    missing: list[str] = []

    for key, expected in sorted(proposed_norm.items()):
        if key not in observed_norm:
            missing.append(key)
        else:
            actual = observed_norm[key]
            # Normalize numeric equality (e.g., 1 vs 1.0) and case-insensitive strings.
            if isinstance(expected, str) and isinstance(actual, str):
                is_match = expected.strip().lower() == actual.strip().lower()
            elif isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
                is_match = float(expected) == float(actual)
            else:
                is_match = expected == actual

            if is_match:
                matched[key] = actual
            else:
                mismatched[key] = {"proposed": expected, "observed": actual}

    if mismatched:
        status = ConfigVerificationStatus.MISMATCH.value
        reason = "One or more observed candidate flags do not match the proposed configuration."
    elif missing:
        status = ConfigVerificationStatus.UNVERIFIED.value
        reason = (
            f"Observed configuration is missing verification for proposed flag(s): "
            f"{', '.join(missing)}."
        )
    else:
        status = ConfigVerificationStatus.VERIFIED.value
        reason = "All proposed candidate flags match the observed candidate configuration."

    return {
        "verification_status": status,
        "source": source,
        "matched_flags": matched,
        "mismatched_flags": mismatched,
        "missing_flags": missing,
        "reason": reason,
    }
