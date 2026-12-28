"""Hand-verified tests for the analytical roofline model and arithmetic intensity."""

import pytest

from app.core.enums import ProvenanceTag
from app.data.models import HardwareProfile, ModelSpec
from app.intelligence import (
    compute_roofline_bounds,
    estimate_llm_arithmetic_intensity,
    evaluate_roofline,
    validate_achieved_bandwidth_source,
)


def _complete_model() -> ModelSpec:
    return ModelSpec(
        id="ms-1",
        model_name="example/qwen-like",
        num_layers=28,
        hidden_size=1536,
        num_attention_heads=12,
        num_kv_heads=2,
        head_dim=128,
        intermediate_size=8960,
        weight_dtype="float16",
        kv_dtype="float16",
    )


def _complete_hw(*, precision_support: list[str] | None = None) -> HardwareProfile:
    return HardwareProfile(
        id="hw-1",
        gpu_model="Example GPU",
        peak_compute_tflops=65.0,
        peak_memory_bandwidth_gbps=320.0,
        precision_support=precision_support
        if precision_support is not None
        else ["float16", "fp16"],
        hardware_spec_provenance=ProvenanceTag.THEORETICAL.value,
    )


def test_hand_calculated_roofline_bounds() -> None:
    # peak compute = 65 TFLOP/s = 65e12 FLOP/s
    # peak bw = 320 GB/s = 320e9 B/s
    # ridge point = 65e12 / 320e9 = 203.125 FLOP/byte
    below = compute_roofline_bounds(
        peak_compute_tflops=65.0,
        peak_memory_bandwidth_gbps=320.0,
        arithmetic_intensity_flops_per_byte=100.0,
    )
    assert below["ridge_point_flops_per_byte"] == pytest.approx(203.125)
    assert below["attainable_tflops"] == pytest.approx(32.0)  # 320e9 * 100 / 1e12

    above = compute_roofline_bounds(
        peak_compute_tflops=65.0,
        peak_memory_bandwidth_gbps=320.0,
        arithmetic_intensity_flops_per_byte=400.0,
    )
    assert above["attainable_tflops"] == pytest.approx(65.0)  # Capped by compute roof


def test_prefill_vs_decode_and_batch_reuse() -> None:
    ms = _complete_model()
    prefill = estimate_llm_arithmetic_intensity(
        ms, phase="prefill", batch_size=1, prompt_length=512, output_length=128
    )
    decode_b1 = estimate_llm_arithmetic_intensity(
        ms, phase="decode", batch_size=1, prompt_length=512, output_length=128
    )
    decode_b32 = estimate_llm_arithmetic_intensity(
        ms, phase="decode", batch_size=32, prompt_length=512, output_length=128
    )

    assert prefill.provenance == ProvenanceTag.ESTIMATED
    assert decode_b1.provenance == ProvenanceTag.ESTIMATED
    assert prefill.arithmetic_intensity_flops_per_byte is not None
    assert decode_b1.arithmetic_intensity_flops_per_byte is not None
    assert decode_b32.arithmetic_intensity_flops_per_byte is not None
    # Prefill has far higher arithmetic intensity than single-sequence decode.
    assert (
        prefill.arithmetic_intensity_flops_per_byte > decode_b1.arithmetic_intensity_flops_per_byte
    )
    # Larger decode batch improves weight reuse, raising arithmetic intensity.
    assert (
        decode_b32.arithmetic_intensity_flops_per_byte
        > decode_b1.arithmetic_intensity_flops_per_byte
    )


def test_missing_specs_and_unverified_precision_return_unavailable() -> None:
    incomplete_ms = ModelSpec(id="ms-inc", model_name="incomplete/model")
    incomplete_hw = HardwareProfile(
        id="hw-inc",
        gpu_model="Tesla T4",
        hardware_spec_provenance=ProvenanceTag.UNAVAILABLE.value,
    )
    res = evaluate_roofline(
        incomplete_hw,
        incomplete_ms,
        phase="decode",
        batch_size=8,
        prompt_length=512,
        output_length=128,
    )
    assert res.provenance == ProvenanceTag.UNAVAILABLE
    assert res.bound_classification == "UNAVAILABLE"
    assert "hardware_profile.peak_memory_bandwidth_gbps" in res.missing_inputs
    assert "hardware_profile.peak_compute_tflops" in res.missing_inputs
    assert "num_layers" in res.missing_inputs

    # Unsupported precision blocks compute roof.
    bad_prec = evaluate_roofline(
        _complete_hw(precision_support=["float16"]),
        _complete_model(),
        phase="decode",
        batch_size=8,
        prompt_length=512,
        output_length=128,
        precision="fp8",
    )
    assert bad_prec.provenance == ProvenanceTag.UNAVAILABLE
    assert bad_prec.compute_roof_tflops is None
    assert any("verified_precision_support" in m for m in bad_prec.missing_inputs)


def test_rejects_nvml_and_dcgm_as_achieved_bandwidth() -> None:
    for forbidden in (
        "gpu_nvml_memory_controller_utilization_pct",
        "gpu_dcgm_dram_active_ratio",
        "gpu_vram_utilization_pct",
    ):
        with pytest.raises(ValueError, match="MUST NOT be reported as achieved DRAM bandwidth"):
            validate_achieved_bandwidth_source(forbidden)

        with pytest.raises(ValueError, match="MUST NOT be reported as achieved DRAM bandwidth"):
            evaluate_roofline(
                _complete_hw(),
                _complete_model(),
                phase="decode",
                batch_size=4,
                prompt_length=128,
                output_length=64,
                achieved_dram_bandwidth_gbps=200.0,
                achieved_dram_bandwidth_metric_name=forbidden,
            )

    valid = evaluate_roofline(
        _complete_hw(),
        _complete_model(),
        phase="decode",
        batch_size=1,
        prompt_length=256,
        output_length=64,
        achieved_dram_bandwidth_gbps=250.0,
        achieved_dram_bandwidth_metric_name="dram_bandwidth_achieved_gbps",
        observed_tokens_per_s=50.0,
    )
    assert valid.provenance == ProvenanceTag.ESTIMATED
    assert valid.compute_roof_provenance == ProvenanceTag.THEORETICAL
    assert valid.memory_bandwidth_roof_provenance == ProvenanceTag.THEORETICAL
    assert valid.achieved_dram_bandwidth_provenance == ProvenanceTag.MEASURED
    # tokens/s converted ONLY via documented FLOP/token estimate, tagged ESTIMATED.
    assert valid.observed_tflops_provenance == ProvenanceTag.ESTIMATED
    assert valid.bound_classification == "MEMORY_BANDWIDTH_BOUND"
