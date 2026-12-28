"""Analytical roofline model and LLM prefill/decode arithmetic intensity estimation.

HARD RULES:
- Consumes ONLY HardwareProfile, ModelSpec, workload dimensions, and validated profiler
  MetricSample inputs. Never imports ``app.measurement`` or collectors.
- Uses ``peak_memory_bandwidth_gbps`` (never ``peak_hbm_bandwidth_gbps``).
- Model-derived FLOPs, bytes moved, and arithmetic intensity are tagged ``ESTIMATED``.
- Theoretical peak specs are tagged ``THEORETICAL``.
- Never derives achieved DRAM bandwidth from NVML memory-controller % or DCGM DRAM_ACTIVE.
- Never compares ``tokens/sec`` directly against theoretical ``FLOP/s``.
- Returns ``UNAVAILABLE`` when essential ModelSpec or HardwareProfile fields are missing.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import ProvenanceTag
from app.data.models import HardwareProfile, ModelSpec

_DTYPE_BYTES: dict[str, float] = {
    "float32": 4.0,
    "fp32": 4.0,
    "float16": 2.0,
    "fp16": 2.0,
    "bfloat16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "fp8_e4m3": 1.0,
    "fp8_e5m2": 1.0,
    "int8": 1.0,
    "int4": 0.5,
    "awq": 0.5,
    "gptq": 0.5,
}

_FORBIDDEN_BANDWIDTH_SOURCES = frozenset(
    {
        "gpu_nvml_memory_controller_utilization_pct",
        "nvml_memory_utilization",
        "memory_util_percent",
        "gpu_dcgm_dram_active_ratio",
        "dcgm_dram_active",
        "gpu_vram_utilization_pct",
    }
)


def dtype_bytes(dtype: str | None) -> float | None:
    if not dtype:
        return None
    key = dtype.strip().lower()
    return _DTYPE_BYTES.get(key)


def validate_achieved_bandwidth_source(metric_name: str) -> None:
    """Reject NVML activity % or DCGM DRAM_ACTIVE misused as achieved DRAM GB/s."""
    normalized = metric_name.strip().lower()
    if normalized in _FORBIDDEN_BANDWIDTH_SOURCES:
        raise ValueError(
            f"{metric_name!r} is an activity/capacity signal and MUST NOT be reported as "
            "achieved DRAM bandwidth in GB/s."
        )
    if normalized != "dram_bandwidth_achieved_gbps":
        raise ValueError(
            f"Unsupported achieved bandwidth metric {metric_name!r}; expected "
            "'dram_bandwidth_achieved_gbps' backed by validated profiler counters."
        )


def compute_roofline_bounds(
    *,
    peak_compute_tflops: float,
    peak_memory_bandwidth_gbps: float,
    arithmetic_intensity_flops_per_byte: float,
) -> dict[str, float]:
    """Core roofline equation (decimal SI: 1 TFLOP/s = 1e12 FLOP/s, 1 GB/s = 1e9 B/s).

    ``attainable_flops_per_s = min(peak_compute_flops_per_s, peak_bw_bytes_per_s * I)``
    """
    if peak_compute_tflops <= 0 or peak_memory_bandwidth_gbps <= 0:
        raise ValueError("peak_compute_tflops and peak_memory_bandwidth_gbps must be positive")
    if arithmetic_intensity_flops_per_byte < 0 or not math.isfinite(
        arithmetic_intensity_flops_per_byte
    ):
        raise ValueError("arithmetic_intensity_flops_per_byte must be finite and non-negative")

    peak_compute_flops = peak_compute_tflops * 1e12
    peak_bw_bytes = peak_memory_bandwidth_gbps * 1e9
    ridge_point = peak_compute_flops / peak_bw_bytes
    mem_bound_flops = peak_bw_bytes * arithmetic_intensity_flops_per_byte
    attainable_flops = min(peak_compute_flops, mem_bound_flops)
    return {
        "compute_roof_tflops": peak_compute_tflops,
        "memory_bandwidth_roof_gbps": peak_memory_bandwidth_gbps,
        "ridge_point_flops_per_byte": ridge_point,
        "memory_roof_at_intensity_tflops": mem_bound_flops / 1e12,
        "attainable_tflops": attainable_flops / 1e12,
    }


def _check_precision_support(hw: HardwareProfile, precision: str | None) -> bool | None:
    """Return True/False when precision_support is populated, or None when unknown."""
    if not precision or not hw.precision_support:
        return None
    norm = precision.strip().lower()
    aliases = {norm}
    if norm in {"bfloat16", "bf16"}:
        aliases.update({"bfloat16", "bf16"})
    elif norm in {"float16", "fp16"}:
        aliases.update({"float16", "fp16"})
    elif norm in {"float32", "fp32"}:
        aliases.update({"float32", "fp32"})
    elif norm.startswith("fp8"):
        aliases.update({"fp8", "fp8_e4m3", "fp8_e5m2"})

    if isinstance(hw.precision_support, list):
        supported = {str(p).strip().lower() for p in hw.precision_support}
        return bool(supported & aliases)
    if isinstance(hw.precision_support, dict):
        for k, v in hw.precision_support.items():
            if k.strip().lower() in aliases:
                return bool(v)
        return False
    return None


class ArithmeticIntensityEstimate(BaseModel):
    """Formula-derived LLM arithmetic intensity for prefill or decode phase."""

    model_config = ConfigDict(extra="forbid")

    phase: Literal["prefill", "decode"]
    flops_per_step: float | None = None
    bytes_moved_per_step: float | None = None
    weight_bytes: float | None = None
    kv_read_bytes: float | None = None
    kv_write_bytes: float | None = None
    arithmetic_intensity_flops_per_byte: float | None = None
    provenance: ProvenanceTag
    missing_inputs: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


def estimate_llm_arithmetic_intensity(
    model_spec: ModelSpec,
    *,
    phase: Literal["prefill", "decode"],
    batch_size: int,
    prompt_length: int,
    output_length: int = 1,
    mlp_matrices: int = 3,
) -> ArithmeticIntensityEstimate:
    """Estimate prefill or decode arithmetic intensity from ModelSpec and workload dimensions.

    Never invents missing architecture fields — returns ``UNAVAILABLE`` listing all
    missing inputs if any essential parameter is absent.
    """
    required_fields: dict[str, Any] = {
        "num_layers": model_spec.num_layers,
        "hidden_size": model_spec.hidden_size,
        "num_attention_heads": model_spec.num_attention_heads,
        "num_kv_heads": model_spec.num_kv_heads,
        "head_dim": model_spec.head_dim,
        "intermediate_size": model_spec.intermediate_size,
        "weight_dtype": model_spec.weight_dtype,
        "kv_dtype": model_spec.kv_dtype,
    }
    missing = [name for name, val in required_fields.items() if val is None]
    w_bpe = dtype_bytes(model_spec.weight_dtype)
    kv_bpe = dtype_bytes(model_spec.kv_dtype)
    if model_spec.weight_dtype is not None and w_bpe is None:
        missing.append(f"supported_weight_dtype({model_spec.weight_dtype})")
    if model_spec.kv_dtype is not None and kv_bpe is None:
        missing.append(f"supported_kv_dtype({model_spec.kv_dtype})")
    if batch_size <= 0:
        missing.append("positive_batch_size")
    if prompt_length <= 0:
        missing.append("positive_prompt_length")
    if phase == "decode" and output_length <= 0:
        missing.append("positive_output_length")

    if missing:
        return ArithmeticIntensityEstimate(
            phase=phase,
            provenance=ProvenanceTag.UNAVAILABLE,
            missing_inputs=missing,
            assumptions=["Essential ModelSpec or workload inputs are missing; no values invented."],
        )

    assert model_spec.num_layers is not None
    assert model_spec.hidden_size is not None
    assert model_spec.num_attention_heads is not None
    assert model_spec.num_kv_heads is not None
    assert model_spec.head_dim is not None
    assert model_spec.intermediate_size is not None
    assert w_bpe is not None and kv_bpe is not None

    layers = model_spec.num_layers
    h = model_spec.hidden_size
    n_q = model_spec.num_attention_heads
    n_kv = model_spec.num_kv_heads
    d = model_spec.head_dim
    ff = model_spec.intermediate_size
    q_dim = n_q * d
    kv_dim = n_kv * d

    # Decoder-layer parameters: Q/K/V/O projections + gated MLP (3 matrices for SwiGLU default).
    params_per_layer = (2 * h * (q_dim + kv_dim)) + (mlp_matrices * h * ff)
    total_layer_params = layers * params_per_layer
    weight_bytes = float(total_layer_params) * w_bpe

    assumptions = [
        f"Assumes {mlp_matrices}-matrix MLP per layer (3 = gated SwiGLU e.g. Llama/Qwen).",
        "Excludes small RMSNorm, bias, rotary embedding, and lm_head/embedding lookup bytes.",
        "Assumes ideal weight reuse across the batch with zero kernel launch or TP/PP overhead.",
    ]

    if phase == "prefill":
        tokens = batch_size * prompt_length
        linear_flops = 2.0 * float(total_layer_params) * float(tokens)
        # Causal self-attention: 2 * L * B * n_q * d * S_p^2 FLOPs across QK^T and PV.
        attn_flops = 2.0 * layers * batch_size * n_q * d * (prompt_length**2)
        total_flops = linear_flops + attn_flops
        kv_read_bytes = 0.0
        kv_write_bytes = 2.0 * layers * batch_size * prompt_length * kv_dim * kv_bpe
        total_bytes = weight_bytes + kv_write_bytes
        assumptions.append(
            "Prefill models parallel prompt processing with causal attention factor 2 * S_p^2."
        )
    else:
        mean_ctx = prompt_length + (output_length / 2.0)
        linear_flops = 2.0 * float(total_layer_params) * float(batch_size)
        # Decode attention per generated step: 4 * L * B * n_q * d * S_ctx (QK^T + PV).
        attn_flops = 4.0 * layers * batch_size * n_q * d * mean_ctx
        total_flops = linear_flops + attn_flops
        kv_read_bytes = 2.0 * layers * batch_size * mean_ctx * kv_dim * kv_bpe
        kv_write_bytes = 2.0 * layers * batch_size * kv_dim * kv_bpe
        total_bytes = weight_bytes + kv_read_bytes + kv_write_bytes
        assumptions.append(
            f"Decode models steady-state single token step at mean KV context={mean_ctx:.1f}."
        )

    intensity = total_flops / total_bytes
    return ArithmeticIntensityEstimate(
        phase=phase,
        flops_per_step=total_flops,
        bytes_moved_per_step=total_bytes,
        weight_bytes=weight_bytes,
        kv_read_bytes=kv_read_bytes,
        kv_write_bytes=kv_write_bytes,
        arithmetic_intensity_flops_per_byte=intensity,
        provenance=ProvenanceTag.ESTIMATED,
        assumptions=assumptions,
    )


class RooflineResult(BaseModel):
    """Complete analytical roofline output preserving provenance and missing inputs."""

    model_config = ConfigDict(extra="forbid")

    hardware_profile_id: str | None = None
    gpu_model: str | None = None
    model_spec_id: str | None = None
    model_name: str | None = None
    precision: str | None = None
    phase: Literal["prefill", "decode"]
    compute_roof_tflops: float | None = None
    compute_roof_provenance: ProvenanceTag = ProvenanceTag.UNAVAILABLE
    memory_bandwidth_roof_gbps: float | None = None
    memory_bandwidth_roof_provenance: ProvenanceTag = ProvenanceTag.UNAVAILABLE
    ridge_point_flops_per_byte: float | None = None
    arithmetic_intensity_flops_per_byte: float | None = None
    arithmetic_intensity_provenance: ProvenanceTag = ProvenanceTag.UNAVAILABLE
    attainable_tflops: float | None = None
    observed_tflops: float | None = None
    observed_tflops_provenance: ProvenanceTag = ProvenanceTag.UNAVAILABLE
    observed_tflops_method: str | None = None
    achieved_dram_bandwidth_gbps: float | None = None
    achieved_dram_bandwidth_provenance: ProvenanceTag = ProvenanceTag.UNAVAILABLE
    bound_classification: Literal["COMPUTE_BOUND", "MEMORY_BANDWIDTH_BOUND", "UNAVAILABLE"] = (
        "UNAVAILABLE"
    )
    uncertainty_notes: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    missing_inputs: list[str] = Field(default_factory=list)
    provenance: ProvenanceTag = ProvenanceTag.UNAVAILABLE


def evaluate_roofline(
    hardware_profile: HardwareProfile,
    model_spec: ModelSpec,
    *,
    phase: Literal["prefill", "decode"],
    batch_size: int,
    prompt_length: int,
    output_length: int = 1,
    precision: str | None = None,
    achieved_dram_bandwidth_gbps: float | None = None,
    achieved_dram_bandwidth_metric_name: str | None = None,
    observed_flops_per_s: float | None = None,
    observed_tokens_per_s: float | None = None,
    mlp_matrices: int = 3,
) -> RooflineResult:
    """Compute theoretical roofline bounds, estimated intensity, and valid observed points.

    Never compares ``tokens/sec`` directly against theoretical ``FLOP/s``.
    """
    eff_precision = precision or model_spec.weight_dtype
    missing: list[str] = []
    assumptions: list[str] = []
    uncertainty: list[str] = [
        "Theoretical roofline ignores kernel launch latency, fragmentation, scheduling, "
        "CPU tokenization, PCIe transfers, collective comms, and thermal throttling."
    ]

    # Validate optional profiler-derived achieved bandwidth source strictly.
    valid_achieved_bw: float | None = None
    achieved_bw_prov = ProvenanceTag.UNAVAILABLE
    if achieved_dram_bandwidth_gbps is not None:
        if achieved_dram_bandwidth_metric_name is None:
            raise ValueError(
                "achieved_dram_bandwidth_metric_name is required when supplying achieved bandwidth."
            )
        validate_achieved_bandwidth_source(achieved_dram_bandwidth_metric_name)
        if not math.isfinite(achieved_dram_bandwidth_gbps) or achieved_dram_bandwidth_gbps < 0:
            raise ValueError("achieved_dram_bandwidth_gbps must be finite and non-negative")
        valid_achieved_bw = achieved_dram_bandwidth_gbps
        achieved_bw_prov = ProvenanceTag.MEASURED

    precision_ok = _check_precision_support(hardware_profile, eff_precision)
    if precision_ok is False:
        missing.append(f"verified_precision_support({eff_precision})")
        uncertainty.append(
            f"HardwareProfile.precision_support does not confirm support for {eff_precision!r}."
        )
    elif precision_ok is None and eff_precision is not None:
        uncertainty.append(
            f"HardwareProfile.precision_support not populated; support for {eff_precision!r} "
            "is unverified."
        )

    peak_compute = hardware_profile.peak_compute_tflops
    peak_bw = hardware_profile.peak_memory_bandwidth_gbps
    if peak_compute is None or peak_compute <= 0:
        missing.append("hardware_profile.peak_compute_tflops")
    if peak_bw is None or peak_bw <= 0:
        missing.append("hardware_profile.peak_memory_bandwidth_gbps")

    ai = estimate_llm_arithmetic_intensity(
        model_spec,
        phase=phase,
        batch_size=batch_size,
        prompt_length=prompt_length,
        output_length=output_length,
        mlp_matrices=mlp_matrices,
    )
    assumptions.extend(ai.assumptions)
    missing.extend(ai.missing_inputs)

    # Observed FLOP/s: profiler-measured OR explicitly documented FLOP-per-token estimate.
    obs_tflops: float | None = None
    obs_tflops_prov = ProvenanceTag.UNAVAILABLE
    obs_tflops_method: str | None = None
    if observed_flops_per_s is not None:
        if not math.isfinite(observed_flops_per_s) or observed_flops_per_s < 0:
            raise ValueError("observed_flops_per_s must be finite and non-negative")
        obs_tflops = observed_flops_per_s / 1e12
        obs_tflops_prov = ProvenanceTag.MEASURED
        obs_tflops_method = "direct_profiler_flops_per_s"
    elif (
        observed_tokens_per_s is not None
        and ai.flops_per_step is not None
        and phase == "decode"
        and batch_size > 0
    ):
        flops_per_token = ai.flops_per_step / float(batch_size)
        obs_tflops = (flops_per_token * observed_tokens_per_s) / 1e12
        obs_tflops_prov = ProvenanceTag.ESTIMATED
        obs_tflops_method = "estimated_decode_flops_per_token_times_measured_output_tps"
        uncertainty.append(
            "observed_tflops is ESTIMATED from decode FLOPs/token * measured output tok/s, "
            "not directly measured with hardware counters."
        )

    if (
        peak_compute is None
        or peak_bw is None
        or precision_ok is False
        or ai.arithmetic_intensity_flops_per_byte is None
    ):
        return RooflineResult(
            hardware_profile_id=hardware_profile.id,
            gpu_model=hardware_profile.gpu_model,
            model_spec_id=model_spec.id,
            model_name=model_spec.model_name,
            precision=eff_precision,
            phase=phase,
            compute_roof_tflops=peak_compute if precision_ok is not False else None,
            compute_roof_provenance=(
                ProvenanceTag.THEORETICAL
                if (peak_compute is not None and precision_ok is not False)
                else ProvenanceTag.UNAVAILABLE
            ),
            memory_bandwidth_roof_gbps=peak_bw,
            memory_bandwidth_roof_provenance=(
                ProvenanceTag.THEORETICAL if peak_bw is not None else ProvenanceTag.UNAVAILABLE
            ),
            arithmetic_intensity_flops_per_byte=ai.arithmetic_intensity_flops_per_byte,
            arithmetic_intensity_provenance=ai.provenance,
            observed_tflops=obs_tflops,
            observed_tflops_provenance=obs_tflops_prov,
            observed_tflops_method=obs_tflops_method,
            achieved_dram_bandwidth_gbps=valid_achieved_bw,
            achieved_dram_bandwidth_provenance=achieved_bw_prov,
            bound_classification="UNAVAILABLE",
            uncertainty_notes=uncertainty,
            assumptions=assumptions,
            missing_inputs=sorted(set(missing)),
            provenance=ProvenanceTag.UNAVAILABLE,
        )

    bounds = compute_roofline_bounds(
        peak_compute_tflops=peak_compute,
        peak_memory_bandwidth_gbps=peak_bw,
        arithmetic_intensity_flops_per_byte=ai.arithmetic_intensity_flops_per_byte,
    )
    bound_cls: Literal["COMPUTE_BOUND", "MEMORY_BANDWIDTH_BOUND"] = (
        "COMPUTE_BOUND"
        if ai.arithmetic_intensity_flops_per_byte >= bounds["ridge_point_flops_per_byte"]
        else "MEMORY_BANDWIDTH_BOUND"
    )

    return RooflineResult(
        hardware_profile_id=hardware_profile.id,
        gpu_model=hardware_profile.gpu_model,
        model_spec_id=model_spec.id,
        model_name=model_spec.model_name,
        precision=eff_precision,
        phase=phase,
        compute_roof_tflops=round(bounds["compute_roof_tflops"], 6),
        compute_roof_provenance=ProvenanceTag.THEORETICAL,
        memory_bandwidth_roof_gbps=round(bounds["memory_bandwidth_roof_gbps"], 6),
        memory_bandwidth_roof_provenance=ProvenanceTag.THEORETICAL,
        ridge_point_flops_per_byte=round(bounds["ridge_point_flops_per_byte"], 6),
        arithmetic_intensity_flops_per_byte=round(ai.arithmetic_intensity_flops_per_byte, 6),
        arithmetic_intensity_provenance=ProvenanceTag.ESTIMATED,
        attainable_tflops=round(bounds["attainable_tflops"], 6),
        observed_tflops=round(obs_tflops, 6) if obs_tflops is not None else None,
        observed_tflops_provenance=obs_tflops_prov,
        observed_tflops_method=obs_tflops_method,
        achieved_dram_bandwidth_gbps=valid_achieved_bw,
        achieved_dram_bandwidth_provenance=achieved_bw_prov,
        bound_classification=bound_cls,
        uncertainty_notes=uncertainty,
        assumptions=assumptions,
        missing_inputs=sorted(set(missing)),
        provenance=ProvenanceTag.ESTIMATED,
    )
