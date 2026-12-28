"""Tests for Prometheus parsing, TelemetrySampler, and MetricAvailabilityReport."""

import time
from datetime import UTC, datetime

import httpx

from app.core.enums import ProvenanceTag
from app.measurement import (
    HardwareDiscoveryCollector,
    TelemetrySampler,
    VLLMAdapter,
    build_metric_availability_report,
    map_vllm_metrics,
    parse_prometheus_text,
)


def test_prometheus_parsing_handles_labels_unknown_and_nonfinite() -> None:
    now = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    payload = (
        "# HELP vllm:kv_cache_usage_perc KV cache usage ratio.\n"
        "# TYPE vllm:kv_cache_usage_perc gauge\n"
        'vllm:kv_cache_usage_perc{engine="0",model_name="org/a\\"b"} 0.75\n'
        'vllm:time_to_first_token_seconds_sum{engine="0"} 12.5\n'
        'vllm:unknown_vllm_v2_metric{foo="bar"} 7\n'
        "vllm:bad_nan_metric NaN\n"
        "vllm:bad_inf_metric +Inf\n"
    )

    raw = parse_prometheus_text(payload, timestamp=now)
    names = [m.raw_metric_name for m in raw]
    assert "vllm:kv_cache_usage_perc" in names
    assert "vllm:time_to_first_token_seconds_sum" in names
    assert "vllm:unknown_vllm_v2_metric" in names
    assert "vllm:bad_nan_metric" not in names
    assert "vllm:bad_inf_metric" not in names

    samples, mapping = map_vllm_metrics(
        benchmark_id="bench-prom-1",
        raw_metrics=raw,
        vllm_version="0.9.0",
    )
    sample_by_raw = {s.raw_metric_name: s for s in samples}
    assert sample_by_raw["vllm:kv_cache_usage_perc"].metric_name == "vllm_kv_cache_usage_ratio"
    assert sample_by_raw["vllm:kv_cache_usage_perc"].labels_json["model_name"] == 'org/a"b'
    assert (
        sample_by_raw["vllm:time_to_first_token_seconds_sum"].metric_name == "vllm_ttft_seconds_sum"
    )
    assert (
        sample_by_raw["vllm:unknown_vllm_v2_metric"].metric_name
        == "vllm_raw.vllm:unknown_vllm_v2_metric"
    )
    assert mapping["vllm:unknown_vllm_v2_metric"] == "vllm_raw.vllm:unknown_vllm_v2_metric"
    assert all(s.provenance == ProvenanceTag.MEASURED for s in samples)


def test_telemetry_sampler_and_availability_report() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(
                200,
                text=(
                    'vllm:num_requests_running{model="m"} 2\n'
                    'vllm:num_requests_waiting{model="m"} 0\n'
                    'vllm:num_preemptions_total{model="m"} 1\n'
                ),
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    vllm = VLLMAdapter("http://remote-gpu.internal:8000", client=client)
    hw = HardwareDiscoveryCollector(load_system_modules=False)

    sampler = TelemetrySampler(
        benchmark_id="bench-sampler-1",
        sampling_interval_s=0.05,
        hardware_collector=hw,
        vllm_adapter=vllm,
        attach_gpu_telemetry=False,
        vllm_version="0.8.5",
    )
    try:
        with sampler:
            time.sleep(0.14)
    finally:
        client.close()

    assert sampler.sample_ticks >= 2
    assert all(s.benchmark_id == "bench-sampler-1" for s in sampler.samples)
    assert any(s.metric_name == "vllm_requests_running" for s in sampler.samples)
    assert any(s.metric_name == "vllm_preemptions_total" for s in sampler.samples)
    assert any(
        s.metric_name == "dram_bandwidth_achieved_gbps"
        and s.provenance == ProvenanceTag.UNAVAILABLE
        for s in sampler.samples
    )

    report = build_metric_availability_report(
        benchmark_id="bench-sampler-1",
        samples=sampler.samples,
        sampling_interval_ms=50,
        collection_errors=sampler.errors,
        warnings=sampler.warnings,
    )
    by_name = {entry.metric_name: entry for entry in report.metrics}
    assert by_name["vllm_requests_running"].available is True
    assert by_name["vllm_requests_running"].provenance == ProvenanceTag.MEASURED
    assert by_name["dram_bandwidth_achieved_gbps"].available is False
    assert by_name["dram_bandwidth_achieved_gbps"].provenance == ProvenanceTag.UNAVAILABLE
    assert any(
        "profiler counters" in lim for lim in by_name["dram_bandwidth_achieved_gbps"].limitations
    )
