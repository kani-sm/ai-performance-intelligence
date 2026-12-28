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

from app.core.enums import ConfigVerificationStatus
from app.core.security import validate_launch_command_no_secrets
from app.data.models import BenchmarkRun, HardwareProfile, ModelSpec
from app.experimentation.capability_registry import (
    VLLM_FLAG_REGISTRY,
    build_vllm_launch_command,
    normalize_option_key,
    validate_vllm_config,
)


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
) -> dict[str, Any]:
    """Generate a reviewable Export Mode launch artifact without restarting any server."""
    merged_baseline = {normalize_option_key(k): v for k, v in baseline_config.items()}
    if not merged_baseline and baseline_run.full_vllm_launch_command:
        merged_baseline = parse_vllm_command_flags(baseline_run.full_vllm_launch_command)

    normalized_delta = {normalize_option_key(k): v for k, v in candidate_config_delta.items()}
    merged_candidate = {**merged_baseline, **normalized_delta}

    validation = validate_vllm_config(
        merged_candidate,
        hardware=hardware,
        model_spec=model_spec,
        vllm_version=baseline_run.vllm_version,
        available_gpu_count=available_gpu_count,
    )
    flag_diff = compute_flag_diff(merged_baseline, merged_candidate)
    model_name = model_spec.model_name if model_spec else "<MODEL_NAME>"

    launch_command: str | None = None
    if validation.compatible and model_spec is not None:
        launch_command = build_vllm_launch_command(
            model_name,
            validation.normalized_config,
            host=host,
            port=candidate_port,
        )

    if baseline_run.full_vllm_launch_command:
        rollback_command = baseline_run.full_vllm_launch_command
        rollback_note = "Exact baseline launch command recorded on baseline BenchmarkRun."
    else:
        rollback_command = None
        rollback_note = (
            "Baseline launch command was not recorded; stop the candidate process and continue "
            "using the original baseline server flags."
        )

    warnings = list(validation.warnings)
    if not flag_diff["single_dimension_change"]:
        warnings.append(
            f"Candidate changes {flag_diff['changed_dimensions_count']} configuration dimensions "
            "simultaneously. Prefer changing one dimension at a time during initial validation."
        )
    if not baseline_run.full_vllm_launch_command:
        warnings.append(
            "Baseline full_vllm_launch_command is unavailable; verify existing server flags "
            "before launching the candidate server."
        )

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
        "requires_restart": validation.requires_restart,
        "external_server_restarted": False,
        "baseline_run_id": baseline_run.id,
        "vllm_version": baseline_run.vllm_version,
        "candidate_launch_command": launch_command,
        "rollback_command": rollback_command,
        "rollback_note": rollback_note,
        "baseline_config": merged_baseline,
        "candidate_config": validation.normalized_config or merged_candidate,
        "flag_diff": flag_diff,
        "compatibility_report": validation.model_dump(),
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
