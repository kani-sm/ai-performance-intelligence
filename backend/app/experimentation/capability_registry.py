"""Allowlisted vLLM configuration capability registry and compatibility checks.

Safety and honesty rules (AGENTS.md Sections 5, 7, 8, 11):
- Only explicitly allowlisted flags may appear in validated configs or launch commands.
- Never assume a flag works because it exists in docs for another vLLM version.
- Never recommend native FP8 W8A8 on GPUs lacking hardware FP8 support (e.g., SM < 8.9,
  such as Turing T4 7.5, Ampere A10 8.6, or A100 8.0); surface compatible alternatives.
- Never recommend BF16 on GPUs with compute capability < 8.0 (e.g., Turing T4 7.5).
- Never suggest enabling automatic prefix caching when it is already enabled by default
  in the detected vLLM version (vLLM >= 0.8.0 V1 engine defaults prefix caching on).
- Missing GPU compute capability, VRAM, or vLLM version produces explicit warnings/unverified
  compatibility rather than silently passing.
- Launch commands are constructed via ``shlex.join`` and scanned for credentials.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.security import validate_launch_command_no_secrets
from app.data.models import HardwareProfile, ModelSpec

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)(?:\.(\d+))?")
_CC_RE = re.compile(r"^(\d+)\.(\d+)$")

ValueKind = Literal["bool", "int", "float", "str"]


@dataclass(frozen=True)
class VLLMFlagSpec:
    """Metadata and version/hardware constraints for one allowlisted vLLM server flag."""

    flag: str
    value_kind: ValueKind
    category: str
    requires_restart: bool = True
    min_vllm_version: tuple[int, int, int] = (0, 4, 0)
    max_vllm_version: tuple[int, int, int] | None = None
    allowed_values: frozenset[str] | None = None
    min_numeric: float | None = None
    max_numeric: float | None = None
    description: str = ""
    default_note: str = ""


# Explicitly allowlisted vLLM CLI flags (never accept arbitrary user shell flags).
VLLM_FLAG_REGISTRY: dict[str, VLLMFlagSpec] = {
    "dtype": VLLMFlagSpec(
        flag="--dtype",
        value_kind="str",
        category="precision",
        allowed_values=frozenset({"auto", "float16", "half", "bfloat16", "float32"}),
        description="Model weight and activation dtype.",
    ),
    "kv-cache-dtype": VLLMFlagSpec(
        flag="--kv-cache-dtype",
        value_kind="str",
        category="kv_cache",
        min_vllm_version=(0, 4, 0),
        allowed_values=frozenset({"auto", "fp8", "fp8_e4m3", "fp8_e5m2"}),
        description="KV-cache storage dtype.",
    ),
    "quantization": VLLMFlagSpec(
        flag="--quantization",
        value_kind="str",
        category="quantization",
        min_vllm_version=(0, 4, 0),
        allowed_values=frozenset(
            {"awq", "gptq", "marlin", "awq_marlin", "gptq_marlin", "fp8", "bitsandbytes"}
        ),
        description="Weight/activation quantization method.",
    ),
    "gpu-memory-utilization": VLLMFlagSpec(
        flag="--gpu-memory-utilization",
        value_kind="float",
        category="memory",
        min_numeric=0.1,
        max_numeric=0.98,
        description="Fraction of GPU VRAM reserved for model weights and KV cache.",
    ),
    "max-model-len": VLLMFlagSpec(
        flag="--max-model-len",
        value_kind="int",
        category="memory",
        min_numeric=64,
        max_numeric=1_048_576,
        description="Maximum sequence context length (prompt + output tokens).",
    ),
    "max-num-seqs": VLLMFlagSpec(
        flag="--max-num-seqs",
        value_kind="int",
        category="scheduler",
        min_numeric=1,
        max_numeric=4096,
        description="Maximum number of concurrent sequences processed in one scheduler step.",
    ),
    "max-num-batched-tokens": VLLMFlagSpec(
        flag="--max-num-batched-tokens",
        value_kind="int",
        category="scheduler",
        min_numeric=64,
        max_numeric=1_048_576,
        description="Maximum number of tokens processed per iteration.",
    ),
    "tensor-parallel-size": VLLMFlagSpec(
        flag="--tensor-parallel-size",
        value_kind="int",
        category="parallelism",
        min_numeric=1,
        max_numeric=16,
        description="Number of GPUs used for tensor parallelism.",
    ),
    "enable-prefix-caching": VLLMFlagSpec(
        flag="--enable-prefix-caching",
        value_kind="bool",
        category="caching",
        min_vllm_version=(0, 4, 0),
        description="Enable automatic prefix caching (enabled by default in vLLM >= 0.8.0).",
        default_note="Enabled by default in modern vLLM (>= 0.8.0).",
    ),
    "no-enable-prefix-caching": VLLMFlagSpec(
        flag="--no-enable-prefix-caching",
        value_kind="bool",
        category="caching",
        min_vllm_version=(0, 8, 0),
        description="Explicitly disable automatic prefix caching.",
    ),
    "enable-chunked-prefill": VLLMFlagSpec(
        flag="--enable-chunked-prefill",
        value_kind="bool",
        category="scheduler",
        min_vllm_version=(0, 4, 1),
        description="Enable chunked prefill scheduling.",
    ),
    "no-enable-chunked-prefill": VLLMFlagSpec(
        flag="--no-enable-chunked-prefill",
        value_kind="bool",
        category="scheduler",
        min_vllm_version=(0, 8, 0),
        description="Disable chunked prefill scheduling.",
    ),
    "enforce-eager": VLLMFlagSpec(
        flag="--enforce-eager",
        value_kind="bool",
        category="runtime",
        min_vllm_version=(0, 4, 0),
        description="Disable CUDA graphs and run eagerly (reduces startup memory/time).",
    ),
    "swap-space": VLLMFlagSpec(
        flag="--swap-space",
        value_kind="float",
        category="memory",
        min_numeric=0.0,
        max_numeric=256.0,
        description="CPU swap space size (GiB) per GPU for preempted sequences.",
    ),
    "block-size": VLLMFlagSpec(
        flag="--block-size",
        value_kind="int",
        category="kv_cache",
        allowed_values=frozenset({"8", "16", "32"}),
        description="KV-cache block size in tokens.",
    ),
    "speculative-model": VLLMFlagSpec(
        flag="--speculative-model",
        value_kind="str",
        category="speculative_decoding",
        min_vllm_version=(0, 4, 0),
        max_vllm_version=(0, 8, 99),
        description="Draft model name for speculative decoding (legacy flag pre-0.9).",
    ),
    "num-speculative-tokens": VLLMFlagSpec(
        flag="--num-speculative-tokens",
        value_kind="int",
        category="speculative_decoding",
        min_vllm_version=(0, 4, 0),
        min_numeric=1,
        max_numeric=16,
        description="Number of speculative tokens drafted per step.",
    ),
}

# Known GPU compute capabilities when explicitly absent (NEVER fabricated as MEASURED).
KNOWN_GPU_COMPUTE_CAPABILITY_REFERENCE: dict[str, tuple[int, int]] = {
    "tesla t4": (7, 5),
    "t4": (7, 5),
    "a10": (8, 6),
    "a10g": (8, 6),
    "a100": (8, 0),
    "rtx 3090": (8, 6),
    "l4": (8, 9),
    "l40": (8, 9),
    "l40s": (8, 9),
    "rtx 4090": (8, 9),
    "h100": (9, 0),
    "h200": (9, 0),
}

PREFIX_CACHING_DEFAULT_ON_MIN_VERSION = (0, 8, 0)
NATIVE_FP8_MIN_CC = (8, 9)
BF16_MIN_CC = (8, 0)


class CompatibilityIssue(BaseModel):
    """Single validation issue, warning, or informational check."""

    model_config = ConfigDict(extra="forbid")

    code: str
    severity: Literal["BLOCKING", "WARNING", "INFO"]
    option: str | None = None
    message: str


class ConfigValidationResult(BaseModel):
    """Structured compatibility validation outcome for a proposed vLLM configuration."""

    model_config = ConfigDict(extra="forbid")

    compatible: bool
    compatibility_status: Literal["COMPATIBLE", "BLOCKED", "UNVERIFIED"]
    vllm_version_checked: str | None = None
    vllm_version_verified: bool = False
    compute_capability_checked: str | None = None
    compute_capability_source: str = "UNAVAILABLE"
    requires_restart: bool = True
    issues: list[CompatibilityIssue] = Field(default_factory=list)
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    compatible_alternatives: list[str] = Field(default_factory=list)
    normalized_config: dict[str, Any] = Field(default_factory=dict)


def parse_semver(version_str: str | None) -> tuple[int, int, int] | None:
    """Parse major.minor.patch from a vLLM version string, or return None."""
    if not version_str:
        return None
    match = _SEMVER_RE.match(version_str.strip())
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))


def parse_compute_capability(cc_str: str | None) -> tuple[int, int] | None:
    """Parse CUDA compute capability string like '8.9' into (major, minor)."""
    if not cc_str:
        return None
    match = _CC_RE.match(cc_str.strip())
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)))


def normalize_option_key(key: str) -> str:
    """Normalize '--gpu-memory-utilization' or 'gpu_memory_utilization' to canonical flag key."""
    return key.strip().lstrip("-").replace("_", "-").lower()


def is_prefix_caching_default_on(vllm_version: str | None) -> bool | None:
    """Return True if prefix caching defaults on for ``vllm_version``, False if off, else None."""
    parsed = parse_semver(vllm_version)
    if parsed is None:
        return None
    return parsed >= PREFIX_CACHING_DEFAULT_ON_MIN_VERSION


def _resolve_compute_capability(
    hardware: HardwareProfile | None,
) -> tuple[tuple[int, int] | None, str]:
    """Return (compute_capability_tuple, source_label) without fabricating measured hardware."""
    if hardware is None:
        return None, "UNAVAILABLE"
    if hardware.compute_capability:
        parsed = parse_compute_capability(hardware.compute_capability)
        if parsed is not None:
            return parsed, "HARDWARE_PROFILE"
    # Theoretical architecture hint only when explicitly matching a well-known NVIDIA GPU model.
    model_lower = hardware.gpu_model.strip().lower()
    for token, cc in KNOWN_GPU_COMPUTE_CAPABILITY_REFERENCE.items():
        if re.search(rf"\b{re.escape(token)}\b", model_lower):
            return cc, "THEORETICAL_GPU_MODEL_REFERENCE"
    return None, "UNAVAILABLE"


def _check_value_type(key: str, value: Any, spec: VLLMFlagSpec) -> str | None:
    if spec.value_kind == "bool":
        if not isinstance(value, bool):
            return f"Option '{key}' requires a boolean value."
        return None
    if spec.value_kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return f"Option '{key}' requires an integer value."
    elif spec.value_kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"Option '{key}' requires a numeric value."
    elif spec.value_kind == "str" and (not isinstance(value, str) or not value.strip()):
        return f"Option '{key}' requires a non-empty string value."

    if spec.allowed_values is not None and str(value).lower() not in spec.allowed_values:
        allowed = ", ".join(sorted(spec.allowed_values))
        return f"Option '{key}' value {value!r} is not allowlisted (allowed: {allowed})."

    if spec.value_kind in {"int", "float"}:
        fval = float(value)
        if spec.min_numeric is not None and fval < spec.min_numeric:
            return f"Option '{key}' value {value} is below minimum {spec.min_numeric}."
        if spec.max_numeric is not None and fval > spec.max_numeric:
            return f"Option '{key}' value {value} exceeds maximum {spec.max_numeric}."
    return None


@dataclass
class _ValidationAccumulator:
    issues: list[CompatibilityIssue] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    normalized: dict[str, Any] = field(default_factory=dict)

    def block(self, code: str, message: str, option: str | None = None) -> None:
        self.issues.append(
            CompatibilityIssue(code=code, severity="BLOCKING", option=option, message=message)
        )

    def warn(self, code: str, message: str, option: str | None = None) -> None:
        self.issues.append(
            CompatibilityIssue(code=code, severity="WARNING", option=option, message=message)
        )

    def info(self, code: str, message: str, option: str | None = None) -> None:
        self.issues.append(
            CompatibilityIssue(code=code, severity="INFO", option=option, message=message)
        )


def validate_vllm_config(
    config: dict[str, Any],
    *,
    hardware: HardwareProfile | None = None,
    model_spec: ModelSpec | None = None,
    vllm_version: str | None = None,
    available_gpu_count: int = 1,
) -> ConfigValidationResult:
    """Validate a candidate vLLM option dict against registry, version, hardware, and model."""
    acc = _ValidationAccumulator()
    parsed_version = parse_semver(vllm_version)
    cc, cc_source = _resolve_compute_capability(hardware)
    requires_restart = False

    if parsed_version is None:
        acc.warn(
            "VLLM_VERSION_UNKNOWN",
            "Installed vLLM version is missing or unparseable; flag version compatibility "
            "cannot be fully verified.",
        )
    if cc is None:
        acc.warn(
            "GPU_COMPUTE_CAPABILITY_UNKNOWN",
            "GPU compute capability is unavailable; precision and FP8 compatibility "
            "cannot be fully verified.",
        )
    elif cc_source == "THEORETICAL_GPU_MODEL_REFERENCE":
        acc.warn(
            "COMPUTE_CAPABILITY_FROM_MODEL_REFERENCE",
            f"compute_capability {cc[0]}.{cc[1]} was resolved from a theoretical GPU model "
            f"reference ({hardware.gpu_model if hardware else 'unknown'}), "
            "not discovered via NVML.",
        )

    for raw_key, value in config.items():
        key = normalize_option_key(raw_key)
        spec = VLLM_FLAG_REGISTRY.get(key)
        if spec is None:
            acc.block(
                "UNSUPPORTED_OR_UNKNOWN_FLAG",
                f"Option '{raw_key}' is not in the allowlisted vLLM configuration registry.",
                option=raw_key,
            )
            continue

        type_error = _check_value_type(key, value, spec)
        if type_error is not None:
            acc.block("INVALID_OPTION_VALUE", type_error, option=key)
            continue

        # Secret hygiene check on string values (e.g., model names / custom strings).
        if isinstance(value, str):
            try:
                validate_launch_command_no_secrets(f"{spec.flag} {value}")
            except ValueError as exc:
                acc.block("SECRET_DETECTED_IN_OPTION", str(exc), option=key)
                continue

        if parsed_version is not None:
            if parsed_version < spec.min_vllm_version:
                min_v = ".".join(str(x) for x in spec.min_vllm_version)
                acc.block(
                    "VLLM_VERSION_TOO_OLD",
                    f"Option '{spec.flag}' requires vLLM >= {min_v} (detected: {vllm_version}).",
                    option=key,
                )
                continue
            if spec.max_vllm_version is not None and parsed_version > spec.max_vllm_version:
                max_v = ".".join(str(x) for x in spec.max_vllm_version)
                acc.block(
                    "VLLM_VERSION_UNSUPPORTED_OR_REMOVED",
                    f"Option '{spec.flag}' is not supported after vLLM {max_v} "
                    f"(detected: {vllm_version}).",
                    option=key,
                )
                continue

        requires_restart = requires_restart or spec.requires_restart
        acc.normalized[key] = value.lower() if isinstance(value, str) else value

    # Prefix caching default-on rule for modern vLLM.
    if acc.normalized.get("enable-prefix-caching") is True:
        default_on = is_prefix_caching_default_on(vllm_version)
        if default_on is True:
            acc.block(
                "PREFIX_CACHING_ALREADY_DEFAULT",
                f"Automatic prefix caching is enabled by default in vLLM {vllm_version}; "
                "do not recommend passing --enable-prefix-caching as an optimization change.",
                option="enable-prefix-caching",
            )
            acc.alternatives.append(
                "Keep default prefix caching active and measure cache-hit rate directly via "
                "vllm:prefix_cache_hits_total / prefix_cache_queries_total."
            )

    # Conflicting mutually exclusive flags.
    if acc.normalized.get("enable-prefix-caching") and acc.normalized.get(
        "no-enable-prefix-caching"
    ):
        acc.block(
            "CONFLICTING_FLAGS",
            "Cannot set both --enable-prefix-caching and --no-enable-prefix-caching.",
        )
    if acc.normalized.get("enable-chunked-prefill") and acc.normalized.get(
        "no-enable-chunked-prefill"
    ):
        acc.block(
            "CONFLICTING_FLAGS",
            "Cannot set both --enable-chunked-prefill and --no-enable-chunked-prefill.",
        )

    # Hardware precision compatibility: native FP8 W8A8 and FP8 KV cache.
    quant = acc.normalized.get("quantization")
    kv_dtype = acc.normalized.get("kv-cache-dtype")
    dtype = acc.normalized.get("dtype")

    if quant == "fp8":
        if cc is None:
            acc.warn(
                "FP8_COMPATIBILITY_UNVERIFIED",
                "Cannot confirm native FP8 W8A8 support without GPU compute capability.",
                option="quantization",
            )
        elif cc < NATIVE_FP8_MIN_CC:
            gpu_label = hardware.gpu_model if hardware else f"SM {cc[0]}.{cc[1]}"
            acc.block(
                "NATIVE_FP8_UNSUPPORTED",
                f"Native FP8 W8A8 quantization (--quantization fp8) is blocked on {gpu_label} "
                f"(compute capability {cc[0]}.{cc[1]} < 8.9). Ada/Hopper (SM >= 8.9) or newer is "
                "required for native FP8 tensor core execution.",
                option="quantization",
            )
            acc.alternatives.extend(
                [
                    "Evaluate weight-only quantization (e.g., --quantization awq or gptq, "
                    "or awq_marlin/gptq_marlin on SM >= 8.0) using a verified quantized artifact.",
                    "Retain --dtype float16"
                    + (" or --dtype bfloat16" if cc >= BF16_MIN_CC else "")
                    + " and optimize KV-cache/scheduler parameters instead.",
                ]
            )

    if kv_dtype in {"fp8", "fp8_e4m3", "fp8_e5m2"}:
        if cc is None:
            acc.warn(
                "FP8_KV_CACHE_UNVERIFIED",
                "Cannot confirm native FP8 KV-cache support without GPU compute capability.",
                option="kv-cache-dtype",
            )
        elif cc < NATIVE_FP8_MIN_CC:
            gpu_label = hardware.gpu_model if hardware else f"SM {cc[0]}.{cc[1]}"
            acc.block(
                "NATIVE_FP8_KV_CACHE_UNSUPPORTED",
                f"FP8 KV-cache dtype (--kv-cache-dtype {kv_dtype}) is blocked on {gpu_label} "
                f"(compute capability {cc[0]}.{cc[1]} < 8.9).",
                option="kv-cache-dtype",
            )
            acc.alternatives.append(
                "Tune --gpu-memory-utilization, --max-model-len, or --max-num-seqs instead "
                "of FP8 KV cache on pre-Ada GPUs."
            )

    if dtype == "bfloat16" and cc is not None and cc < BF16_MIN_CC:
        gpu_label = hardware.gpu_model if hardware else f"SM {cc[0]}.{cc[1]}"
        acc.block(
            "BF16_UNSUPPORTED",
            f"--dtype bfloat16 is not natively supported on {gpu_label} "
            f"(compute capability {cc[0]}.{cc[1]} < 8.0).",
            option="dtype",
        )
        acc.alternatives.append("Use --dtype float16 on Turing (SM 7.5) or earlier GPUs.")

    # Tensor parallelism checks.
    tp = acc.normalized.get("tensor-parallel-size")
    if isinstance(tp, int):
        if tp > available_gpu_count:
            acc.block(
                "INSUFFICIENT_GPUS_FOR_TP",
                f"--tensor-parallel-size {tp} exceeds available GPU count ({available_gpu_count}).",
                option="tensor-parallel-size",
            )
        if (
            model_spec is not None
            and model_spec.num_attention_heads is not None
            and model_spec.num_attention_heads % tp != 0
        ):
            acc.block(
                "TP_ATTENTION_HEADS_INDIVISIBLE",
                f"model num_attention_heads ({model_spec.num_attention_heads}) is not "
                f"divisible by --tensor-parallel-size {tp}.",
                option="tensor-parallel-size",
            )
        if (
            model_spec is not None
            and model_spec.num_kv_heads is not None
            and model_spec.num_kv_heads % tp != 0
            and tp % model_spec.num_kv_heads != 0
        ):
            acc.warn(
                "TP_KV_HEADS_CHECK",
                f"model num_kv_heads ({model_spec.num_kv_heads}) does not evenly divide "
                f"--tensor-parallel-size {tp}; KV heads may be replicated.",
                option="tensor-parallel-size",
            )

    # Approximate memory sanity check when both VRAM and model parameter count are known.
    gpu_mem_util = acc.normalized.get("gpu-memory-utilization")
    if gpu_mem_util is not None and float(gpu_mem_util) > 0.95:
        acc.warn(
            "HIGH_GPU_MEMORY_UTILIZATION_RISK",
            f"--gpu-memory-utilization {gpu_mem_util} leaves < 5% VRAM headroom and risks OOM "
            "during CUDA graph capture or activation spikes.",
            option="gpu-memory-utilization",
        )
    if (
        hardware is not None
        and hardware.memory_capacity_gb is not None
        and model_spec is not None
        and model_spec.param_count_b is not None
        and gpu_mem_util is not None
    ):
        weight_gb_approx = model_spec.param_count_b * (
            0.55 if quant in {"awq", "gptq", "awq_marlin", "gptq_marlin"} else 2.0
        )
        usable_gb = hardware.memory_capacity_gb * float(gpu_mem_util)
        if weight_gb_approx > usable_gb:
            acc.block(
                "INSUFFICIENT_VRAM_ESTIMATE",
                f"Approximate model weights (~{weight_gb_approx:.2f} GB) exceed usable VRAM "
                f"budget ({usable_gb:.2f} GB at utilization {gpu_mem_util}).",
                option="gpu-memory-utilization",
            )

    blocking = [i.message for i in acc.issues if i.severity == "BLOCKING"]
    warnings = [i.message for i in acc.issues if i.severity == "WARNING"]

    if blocking:
        status: Literal["COMPATIBLE", "BLOCKED", "UNVERIFIED"] = "BLOCKED"
        compatible = False
    elif parsed_version is None or cc is None:
        status = "UNVERIFIED"
        compatible = True
    else:
        status = "COMPATIBLE"
        compatible = True

    return ConfigValidationResult(
        compatible=compatible,
        compatibility_status=status,
        vllm_version_checked=vllm_version,
        vllm_version_verified=parsed_version is not None,
        compute_capability_checked=f"{cc[0]}.{cc[1]}" if cc is not None else None,
        compute_capability_source=cc_source,
        requires_restart=requires_restart,
        issues=acc.issues,
        blocking_reasons=blocking,
        warnings=warnings,
        compatible_alternatives=acc.alternatives,
        normalized_config=acc.normalized,
    )


def build_vllm_launch_command(
    model_name: str,
    config: dict[str, Any],
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> str:
    """Build a safe, allowlisted, secret-free ``vllm serve`` command string.

    Uses ``shlex.join`` over an explicit argument list — never executes a shell command.
    """
    if not model_name or not model_name.strip():
        raise ValueError("model_name is required to build a vLLM launch command")
    if not (1 <= port <= 65535):
        raise ValueError(f"Invalid port: {port}")

    args: list[str] = [
        "vllm",
        "serve",
        model_name.strip(),
        "--host",
        host.strip(),
        "--port",
        str(port),
    ]
    for raw_key in sorted(config.keys(), key=normalize_option_key):
        key = normalize_option_key(raw_key)
        spec = VLLM_FLAG_REGISTRY.get(key)
        if spec is None:
            raise ValueError(f"Cannot build launch command with unallowlisted flag: {raw_key}")
        value = config[raw_key]
        err = _check_value_type(key, value, spec)
        if err is not None:
            raise ValueError(err)
        if spec.value_kind == "bool":
            if value:
                args.append(spec.flag)
        else:
            args.extend([spec.flag, str(value)])

    command = shlex.join(args)
    validated = validate_launch_command_no_secrets(command)
    assert validated is not None
    return validated
