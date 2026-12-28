#!/usr/bin/env python3
"""Preflight VRAM, KV-cache, context, license, and vLLM-support check before launching vLLM.

All memory calculations are analytically derived and tagged ``ESTIMATED`` —
never presented as measured GPU memory usage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

_DTYPE_BYTES: dict[str, float] = {
    "float32": 4.0,
    "fp32": 4.0,
    "float16": 2.0,
    "fp16": 2.0,
    "bfloat16": 2.0,
    "bf16": 2.0,
    "auto": 2.0,
    "fp8": 1.0,
    "fp8_e4m3": 1.0,
    "fp8_e5m2": 1.0,
    "int8": 1.0,
    "int4": 0.5,
    "awq": 0.5,
    "gptq": 0.5,
}


def bytes_per_element(dtype: str) -> float:
    key = dtype.strip().lower()
    if key not in _DTYPE_BYTES:
        raise ValueError(f"Unsupported or unknown dtype: {dtype!r}")
    return _DTYPE_BYTES[key]


def evaluate_model_fit(
    *,
    model_name: str,
    vram_total_gb: float,
    params_b: float,
    weight_dtype: str,
    kv_cache_dtype: str,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    max_model_len: int,
    max_num_seqs: int = 16,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.88,
    profiling_overhead_gb: float = 2.5,
    runtime_overhead_ratio: float = 0.15,
    vllm_supported: bool = True,
    model_license: str | None = None,
) -> dict[str, Any]:
    """Estimate per-GPU VRAM requirements and return structured pass/fail result."""
    if vram_total_gb <= 0:
        raise ValueError("vram_total_gb must be positive")
    if params_b <= 0:
        raise ValueError("params_b must be positive")
    if num_layers <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("num_layers, num_kv_heads, and head_dim must be positive")
    if max_model_len <= 0 or max_num_seqs <= 0 or tensor_parallel_size <= 0:
        raise ValueError("max_model_len, max_num_seqs, and tensor_parallel_size must be positive")
    if not (0.1 <= gpu_memory_utilization <= 0.98):
        raise ValueError("gpu_memory_utilization must be within [0.1, 0.98]")
    if profiling_overhead_gb < 0 or runtime_overhead_ratio < 0:
        raise ValueError("overhead parameters must be non-negative")

    weight_bpe = bytes_per_element(weight_dtype)
    kv_bpe = bytes_per_element(kv_cache_dtype)
    if kv_cache_dtype.strip().lower() == "auto":
        kv_bpe = weight_bpe if weight_bpe >= 1.0 else 2.0

    gb = 1024**3
    weights_gb_total = (params_b * 1e9 * weight_bpe) / gb
    weights_gb_per_gpu = weights_gb_total / tensor_parallel_size

    # Full KV cache capacity estimate for worst-case concurrent sequences at max_model_len:
    # 2 (K and V) * layers * kv_heads * head_dim * bytes * max_model_len * max_num_seqs
    kv_bytes_total = (
        2 * num_layers * num_kv_heads * head_dim * kv_bpe * max_model_len * max_num_seqs
    )
    kv_gb_per_gpu = (kv_bytes_total / gb) / tensor_parallel_size

    activation_and_runtime_gb = (weights_gb_per_gpu + kv_gb_per_gpu) * runtime_overhead_ratio
    estimated_total_per_gpu_gb = (
        weights_gb_per_gpu + kv_gb_per_gpu + activation_and_runtime_gb + profiling_overhead_gb
    )
    usable_vram_gb = vram_total_gb * gpu_memory_utilization
    headroom_gb = usable_vram_gb - estimated_total_per_gpu_gb

    reasons: list[str] = []
    if not vllm_supported:
        reasons.append("model_not_marked_vllm_supported")
    if not model_license or not model_license.strip():
        reasons.append("model_license_unspecified")
    if weights_gb_per_gpu >= usable_vram_gb:
        reasons.append("weights_exceed_usable_vram")
    if estimated_total_per_gpu_gb > usable_vram_gb:
        reasons.append("estimated_total_exceeds_usable_vram")

    return {
        "model_name": model_name,
        "provenance": "ESTIMATED",
        "fits": len(reasons) == 0,
        "blocking_reasons": reasons,
        "model_license": model_license,
        "vllm_supported": vllm_supported,
        "inputs": {
            "vram_total_gb": round(vram_total_gb, 3),
            "params_b": params_b,
            "weight_dtype": weight_dtype,
            "kv_cache_dtype": kv_cache_dtype,
            "num_layers": num_layers,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "max_model_len": max_model_len,
            "max_num_seqs": max_num_seqs,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "profiling_overhead_gb": profiling_overhead_gb,
            "runtime_overhead_ratio": runtime_overhead_ratio,
        },
        "estimates_per_gpu_gb": {
            "weights_gb": round(weights_gb_per_gpu, 3),
            "kv_cache_worst_case_gb": round(kv_gb_per_gpu, 3),
            "runtime_and_activation_overhead_gb": round(activation_and_runtime_gb, 3),
            "profiling_overhead_gb": round(profiling_overhead_gb, 3),
            "estimated_total_gb": round(estimated_total_per_gpu_gb, 3),
            "usable_vram_gb": round(usable_vram_gb, 3),
            "headroom_gb": round(headroom_gb, 3),
        },
        "notes": [
            "Analytical estimate only (ESTIMATED); not a measured GPU memory footprint.",
            (
                "Accounts for model weights, worst-case KV cache, CUDA/runtime overhead, "
                "and profiling headroom."
            ),
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate model VRAM fit before launching vLLM.")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--vram-total-gb", type=float, required=True)
    parser.add_argument("--params-b", type=float, required=True)
    parser.add_argument("--weight-dtype", default="bfloat16")
    parser.add_argument("--kv-cache-dtype", default="auto")
    parser.add_argument("--num-layers", type=int, required=True)
    parser.add_argument("--num-kv-heads", type=int, required=True)
    parser.add_argument("--head-dim", type=int, required=True)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--profiling-overhead-gb", type=float, default=2.5)
    parser.add_argument("--runtime-overhead-ratio", type=float, default=0.15)
    parser.add_argument("--vllm-supported", choices=["true", "false"], default="true")
    parser.add_argument("--model-license", default="")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    result = evaluate_model_fit(
        model_name=args.model_name,
        vram_total_gb=args.vram_total_gb,
        params_b=args.params_b,
        weight_dtype=args.weight_dtype,
        kv_cache_dtype=args.kv_cache_dtype,
        num_layers=args.num_layers,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        profiling_overhead_gb=args.profiling_overhead_gb,
        runtime_overhead_ratio=args.runtime_overhead_ratio,
        vllm_supported=(args.vllm_supported == "true"),
        model_license=args.model_license.strip() or None,
    )

    encoded = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0 if result["fits"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
