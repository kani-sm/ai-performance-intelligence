"""Unit tests for deployment/gpu pure-Python helper scripts (CPU-only safe)."""

import importlib.util
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import httpx
import pytest

GPU_DIR = Path(__file__).resolve().parents[2] / "deployment" / "gpu"


def _load_script(name: str) -> ModuleType:
    path = GPU_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_check_model_fit_accounts_for_kv_cache_and_overhead() -> None:
    mod = _load_script("check_model_fit")

    # 7.61B BF16 weights ≈ 14.18 GiB. Fits on 24 GiB with moderate KV cache.
    fits = mod.evaluate_model_fit(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        vram_total_gb=24.0,
        params_b=7.61,
        weight_dtype="bfloat16",
        kv_cache_dtype="auto",
        num_layers=28,
        num_kv_heads=4,
        head_dim=128,
        max_model_len=4096,
        max_num_seqs=8,
        gpu_memory_utilization=0.88,
        profiling_overhead_gb=2.0,
        runtime_overhead_ratio=0.10,
        vllm_supported=True,
        model_license="Apache-2.0",
    )
    assert fits["provenance"] == "ESTIMATED"
    assert fits["fits"] is True
    assert fits["estimates_per_gpu_gb"]["headroom_gb"] > 0

    # Same weights fit on 24 GiB by themselves, but huge context + concurrency exceeds usable VRAM.
    too_big = mod.evaluate_model_fit(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        vram_total_gb=24.0,
        params_b=7.61,
        weight_dtype="bfloat16",
        kv_cache_dtype="auto",
        num_layers=28,
        num_kv_heads=4,
        head_dim=128,
        max_model_len=32768,
        max_num_seqs=32,
        gpu_memory_utilization=0.88,
        profiling_overhead_gb=2.5,
        runtime_overhead_ratio=0.15,
        vllm_supported=True,
        model_license="Apache-2.0",
    )
    assert too_big["fits"] is False
    assert "estimated_total_exceeds_usable_vram" in too_big["blocking_reasons"]
    assert "weights_exceed_usable_vram" not in too_big["blocking_reasons"]

    blocked = mod.evaluate_model_fit(
        model_name="unsupported/model",
        vram_total_gb=80.0,
        params_b=1.0,
        weight_dtype="bfloat16",
        kv_cache_dtype="auto",
        num_layers=12,
        num_kv_heads=4,
        head_dim=64,
        max_model_len=1024,
        vllm_supported=False,
        model_license=None,
    )
    assert blocked["fits"] is False
    assert "model_not_marked_vllm_supported" in blocked["blocking_reasons"]
    assert "model_license_unspecified" in blocked["blocking_reasons"]


def test_capture_env_snapshot_returns_portable_json() -> None:
    mod = _load_script("capture_env_snapshot")
    snap = mod.build_snapshot(
        provider="ExampleCloud",
        gpu_instance_type="1x A100-80GB",
        hourly_price_usd=None,
    )
    assert "captured_at" in snap
    assert snap["host"]["hostname"]
    assert snap["software"]["python_version"]
    assert snap["cost_context"]["provenance"] == "UNAVAILABLE"
    assert snap["storage"]["total_gb"] is not None
    # Verify JSON-serializable without custom encoders.
    json.dumps(snap)


class _SSEStream(httpx.SyncByteStream):
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    def __iter__(self) -> Iterator[bytes]:
        for ln in self._lines:
            yield ln.encode("utf-8")


def test_verify_vllm_server_with_mock_transport() -> None:
    mod = _load_script("verify_vllm_server")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": "0.7.3"})
        if request.url.path == "/metrics":
            return httpx.Response(200, text="vllm:num_requests_running 0\n")
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen2.5-7B-Instruct"}]})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                return httpx.Response(
                    200,
                    stream=_SSEStream(
                        [
                            'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n',
                            'data: {"choices":[],'
                            '"usage":{"prompt_tokens":10,"completion_tokens":1}}\n\n',
                            "data: [DONE]\n\n",
                        ]
                    ),
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "OK"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1},
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        res = mod.verify_vllm_server(
            base_url="http://127.0.0.1:8000",
            model_name="Qwen/Qwen2.5-7B-Instruct",
            client=client,
        )
    finally:
        client.close()

    assert res["all_passed"] is True
    assert res["checks"]["version"]["version"] == "0.7.3"
    assert res["checks"]["metrics"]["sample_line_count"] == 1
    assert res["checks"]["completion"]["usage_provenance"] == "MEASURED"
    assert res["checks"]["streaming"]["usage_provenance"] == "MEASURED"
    assert res["checks"]["streaming"]["ttft_ms"] is not None


def test_cost_tracker_estimates_and_handles_missing_price() -> None:
    mod = _load_script("cost_tracker")

    with_price = mod.estimate_cost(
        provider="ExampleCloud",
        gpu_instance_type="1x L4",
        hourly_price_usd=0.80,
        start_time_iso="2026-12-28T10:00:00+00:00",
        end_time_iso="2026-12-28T12:30:00+00:00",
    )
    assert with_price["duration_hours"] == pytest.approx(2.5)
    assert with_price["estimated_cost_usd"] == pytest.approx(2.0)
    assert with_price["provenance"] == "ESTIMATED"

    no_price = mod.estimate_cost(
        provider="ExampleCloud",
        gpu_instance_type="1x L4",
        hourly_price_usd=None,
        start_time_iso="2026-12-28T10:00:00+00:00",
        end_time_iso="2026-12-28T11:00:00+00:00",
    )
    assert no_price["estimated_cost_usd"] is None
    assert no_price["provenance"] == "UNAVAILABLE"

    with pytest.raises(ValueError, match="cannot precede"):
        mod.estimate_cost(
            provider="ExampleCloud",
            gpu_instance_type="1x L4",
            hourly_price_usd=0.80,
            start_time_iso="2026-12-28T12:00:00+00:00",
            end_time_iso="2026-12-28T11:00:00+00:00",
        )
