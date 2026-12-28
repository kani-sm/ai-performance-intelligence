"""Model specification discovery from config/tokenizer metadata and manual overrides.

Strictly distinguishes discovered values from manually supplied values and never
invents missing architecture fields.
"""

import json
from pathlib import Path
from typing import Any

from app.data.schemas import ModelSpecCreate
from app.measurement.contracts import ModelSpecDiscoveryResult

_INT_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "num_layers": ("num_hidden_layers", "num_layers", "n_layer"),
    "hidden_size": ("hidden_size", "n_embd", "d_model"),
    "num_attention_heads": ("num_attention_heads", "n_head"),
    "num_kv_heads": ("num_key_value_heads", "num_kv_heads", "n_head_kv"),
    "head_dim": ("head_dim",),
    "intermediate_size": ("intermediate_size", "n_inner", "d_ff"),
    "vocab_size": ("vocab_size",),
}

_ALL_TRACKED_FIELDS: tuple[str, ...] = (
    "num_layers",
    "hidden_size",
    "num_attention_heads",
    "num_kv_heads",
    "head_dim",
    "intermediate_size",
    "vocab_size",
    "param_count_b",
    "weight_dtype",
    "kv_dtype",
    "model_revision",
    "tokenizer_revision",
)


def _extract_positive_int(config: dict[str, Any], aliases: tuple[str, ...]) -> int | None:
    for key in aliases:
        val = config.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return None


def _extract_str(mapping: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_param_count_b(config: dict[str, Any]) -> float | None:
    for key in ("param_count_b", "num_parameters_b"):
        val = config.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            return float(val)
    raw_params = config.get("num_parameters")
    if isinstance(raw_params, (int, float)) and not isinstance(raw_params, bool) and raw_params > 0:
        return round(float(raw_params) / 1e9, 6)
    return None


def discover_model_spec(
    model_name: str,
    *,
    model_config: dict[str, Any] | None = None,
    tokenizer_metadata: dict[str, Any] | None = None,
    manual_overrides: dict[str, Any] | None = None,
    metadata_extra: dict[str, Any] | None = None,
) -> ModelSpecDiscoveryResult:
    """Build a validated ModelSpecCreate separating discovered and manual fields.

    Missing architecture fields remain ``None`` and are recorded in
    ``unavailable_fields`` — values are never guessed or invented.
    """
    cfg = model_config or {}
    tok = tokenizer_metadata or {}
    overrides = manual_overrides or {}

    values: dict[str, Any] = {"model_name": model_name}
    discovered_fields: list[str] = []
    manual_fields: list[str] = []
    unavailable_fields: list[str] = []
    warnings: list[str] = []

    for field, aliases in _INT_FIELD_ALIASES.items():
        if field in overrides and overrides[field] is not None:
            values[field] = overrides[field]
            manual_fields.append(field)
        else:
            found = _extract_positive_int(cfg, aliases)
            if found is not None:
                values[field] = found
                discovered_fields.append(field)
            else:
                values[field] = None
                unavailable_fields.append(field)

    # Parameter count (never guessed from layer counts).
    if "param_count_b" in overrides and overrides["param_count_b"] is not None:
        values["param_count_b"] = overrides["param_count_b"]
        manual_fields.append("param_count_b")
    else:
        found_params = _extract_param_count_b(cfg)
        if found_params is not None:
            values["param_count_b"] = found_params
            discovered_fields.append("param_count_b")
        else:
            values["param_count_b"] = None
            unavailable_fields.append("param_count_b")

    # Dtypes
    if "weight_dtype" in overrides and overrides["weight_dtype"] is not None:
        values["weight_dtype"] = overrides["weight_dtype"]
        manual_fields.append("weight_dtype")
    else:
        found_dtype = _extract_str(cfg, ("torch_dtype", "dtype", "weight_dtype"))
        if found_dtype is not None:
            values["weight_dtype"] = found_dtype
            discovered_fields.append("weight_dtype")
        else:
            values["weight_dtype"] = None
            unavailable_fields.append("weight_dtype")

    if "kv_dtype" in overrides and overrides["kv_dtype"] is not None:
        values["kv_dtype"] = overrides["kv_dtype"]
        manual_fields.append("kv_dtype")
    else:
        found_kv = _extract_str(cfg, ("kv_cache_dtype", "kv_dtype"))
        if found_kv is not None:
            values["kv_dtype"] = found_kv
            discovered_fields.append("kv_dtype")
        else:
            values["kv_dtype"] = None
            unavailable_fields.append("kv_dtype")

    # Revisions
    if "model_revision" in overrides and overrides["model_revision"] is not None:
        values["model_revision"] = overrides["model_revision"]
        manual_fields.append("model_revision")
    else:
        found_rev = _extract_str(cfg, ("model_revision", "_commit_hash", "revision"))
        if found_rev is not None:
            values["model_revision"] = found_rev
            discovered_fields.append("model_revision")
        else:
            values["model_revision"] = None
            unavailable_fields.append("model_revision")

    if "tokenizer_revision" in overrides and overrides["tokenizer_revision"] is not None:
        values["tokenizer_revision"] = overrides["tokenizer_revision"]
        manual_fields.append("tokenizer_revision")
    else:
        found_tok_rev = _extract_str(tok, ("tokenizer_revision", "_commit_hash", "revision"))
        if found_tok_rev is not None:
            values["tokenizer_revision"] = found_tok_rev
            discovered_fields.append("tokenizer_revision")
        else:
            values["tokenizer_revision"] = None
            unavailable_fields.append("tokenizer_revision")

    if "head_dim" in unavailable_fields:
        warnings.append(
            "head_dim was not explicitly present in model config and was left unavailable "
            "(not inferred)."
        )

    metadata_json: dict[str, Any] = dict(metadata_extra or {})
    metadata_json["field_sources"] = {
        "discovered": sorted(discovered_fields),
        "manual": sorted(manual_fields),
        "unavailable": sorted(unavailable_fields),
    }
    values["metadata_json"] = metadata_json

    model_spec = ModelSpecCreate.model_validate(values)
    return ModelSpecDiscoveryResult(
        model_spec=model_spec,
        discovered_fields=sorted(discovered_fields),
        manual_fields=sorted(manual_fields),
        unavailable_fields=sorted(unavailable_fields),
        warnings=warnings,
    )


def discover_model_spec_from_files(
    model_name: str,
    *,
    config_path: Path | None = None,
    tokenizer_config_path: Path | None = None,
    manual_overrides: dict[str, Any] | None = None,
) -> ModelSpecDiscoveryResult:
    """Load local JSON config/tokenizer files and run ``discover_model_spec``."""
    model_config = json.loads(config_path.read_text(encoding="utf-8")) if config_path else None
    tokenizer_metadata = (
        json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
        if tokenizer_config_path
        else None
    )
    return discover_model_spec(
        model_name,
        model_config=model_config,
        tokenizer_metadata=tokenizer_metadata,
        manual_overrides=manual_overrides,
    )
