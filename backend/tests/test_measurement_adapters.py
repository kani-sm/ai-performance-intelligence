"""Tests for SyntheticAdapter, OpenAICompatibleAdapter, and VLLMAdapter."""

import json
import time
from collections.abc import Iterator

import httpx
from sqlalchemy.orm import Session

from app.core.enums import BenchmarkStatus, ProvenanceTag
from app.data.models import BenchmarkRun, HardwareProfile, MetricSample, ModelSpec, Workload
from app.measurement import (
    OpenAICompatibleAdapter,
    SyntheticAdapter,
    VLLMAdapter,
    WorkloadConfig,
    persist_metric_samples,
)


class _SlowSSEStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[str], delay_s: float = 0.005) -> None:
        self._chunks = chunks
        self._delay_s = delay_s

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self._chunks:
            time.sleep(self._delay_s)
            yield chunk.encode("utf-8")


def _sse_event(payload: dict[str, object]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def test_synthetic_adapter_is_deterministic_and_simulated() -> None:
    adapter = SyntheticAdapter()
    cfg = WorkloadConfig(
        benchmark_id="bench-syn-1",
        model_name="example/test-model",
        prompt_length=256,
        output_length=64,
        request_count=4,
        warmup_request_count=1,
        arrival_rate_rps=2.0,
        concurrency=2,
        seed=123,
    )
    run_a = adapter.execute(cfg)
    run_b = adapter.execute(cfg)

    assert adapter.health_check() is True
    assert adapter.readiness_check() is True
    assert run_a.provenance == ProvenanceTag.SIMULATED
    assert len(run_a.requests) == 5
    assert run_a.succeeded_count == 4
    assert all(s.provenance == ProvenanceTag.SIMULATED for s in run_a.samples)
    assert all(s.benchmark_id == "bench-syn-1" for s in run_a.samples)
    assert [(s.metric_name, s.value) for s in run_a.samples] == [
        (s.metric_name, s.value) for s in run_b.samples
    ]


def test_openai_adapter_extracts_usage_tokens_and_streaming_latency() -> None:
    observed_auth_headers: list[str | None] = []
    observed_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed_auth_headers.append(request.headers.get("authorization"))
        body = json.loads(request.content.decode("utf-8"))
        observed_prompts.append(body["messages"][0]["content"])
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}

        # Emit 2 content chunks but report completion_tokens=10 via API usage payload
        # to prove TPOT and token throughput use usage counts, NOT chunk counts.
        chunks = [
            _sse_event({"choices": [{"delta": {"role": "assistant"}}]}),
            _sse_event({"choices": [{"delta": {"content": "Hello "}}]}),
            _sse_event({"choices": [{"delta": {"content": "world"}}]}),
            _sse_event({"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 10}}),
            "data: [DONE]\n\n",
        ]
        return httpx.Response(200, stream=_SlowSSEStream(chunks, delay_s=0.004))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    secret = "test-secret-token-value-12345"
    adapter = OpenAICompatibleAdapter("http://example.internal:8000", api_key=secret, client=client)
    try:
        result = adapter.execute(
            WorkloadConfig(
                benchmark_id="bench-oai-1",
                model_name="example/model",
                prompt_length=16,
                output_length=10,
                request_count=2,
                warmup_request_count=1,
                concurrency=1,
                seed=7,
                cache_control="unique_prefixes",
            )
        )
    finally:
        client.close()

    # Auth header used for requests, never leaked into result objects.
    assert all(h == f"Bearer {secret}" for h in observed_auth_headers)
    assert secret not in result.model_dump_json()

    # Unique prefix randomization enabled for cache control.
    assert len(set(observed_prompts)) == 3

    assert result.succeeded_count == 2
    assert result.warmup_request_count == 1
    measured = [r for r in result.requests if not r.is_warmup]
    assert all(r.input_tokens == 20 and r.output_tokens == 10 for r in measured)
    assert all(r.token_count_provenance == ProvenanceTag.MEASURED for r in measured)
    assert all(r.ttft_ms is not None and r.end_to_end_latency_ms is not None for r in measured)
    assert all(r.tpot_ms is not None and r.end_to_end_latency_ms >= r.ttft_ms for r in measured)

    sample_map = {s.metric_name: s for s in result.samples}
    assert sample_map["total_input_tokens"].value == 40.0
    assert sample_map["total_output_tokens"].value == 20.0
    assert sample_map["client_output_token_throughput_tps"].provenance == ProvenanceTag.MEASURED
    assert sample_map["client_tpot_mean_ms"].provenance == ProvenanceTag.MEASURED


def test_openai_adapter_marks_missing_usage_tokens_unavailable() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        chunks = [
            _sse_event({"choices": [{"delta": {"content": "chunk1 "}}]}),
            _sse_event({"choices": [{"delta": {"content": "chunk2"}}]}),
            "data: [DONE]\n\n",
        ]
        return httpx.Response(200, stream=_SlowSSEStream(chunks, delay_s=0.002))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatibleAdapter("http://example.internal:8000", client=client)
    try:
        result = adapter.execute(
            WorkloadConfig(
                benchmark_id="bench-oai-nousage",
                model_name="example/model",
                prompt_length=8,
                output_length=4,
                request_count=1,
                concurrency=1,
            )
        )
    finally:
        client.close()

    req = result.requests[0]
    assert req.input_tokens is None
    assert req.output_tokens is None
    assert req.tpot_ms is None
    assert req.token_count_provenance == ProvenanceTag.UNAVAILABLE

    sample_map = {s.metric_name: s for s in result.samples}
    for key in (
        "total_input_tokens",
        "total_output_tokens",
        "client_input_token_throughput_tps",
        "client_output_token_throughput_tps",
        "client_tpot_mean_ms",
    ):
        assert sample_map[key].provenance == ProvenanceTag.UNAVAILABLE
        assert sample_map[key].value is None
    # Latency from client monotonic clock is still MEASURED.
    assert sample_map["client_ttft_mean_ms"].provenance == ProvenanceTag.MEASURED
    assert sample_map["client_e2e_latency_mean_ms"].provenance == ProvenanceTag.MEASURED


def test_vllm_adapter_captures_version_and_raw_metrics() -> None:
    prom_text = (
        "# HELP vllm:gpu_cache_usage_perc GPU KV-cache usage.\n"
        "# TYPE vllm:gpu_cache_usage_perc gauge\n"
        'vllm:gpu_cache_usage_perc{model_name="example/model"} 0.42\n'
        "# TYPE vllm:num_requests_running gauge\n"
        'vllm:num_requests_running{model_name="example/model"} 3\n'
        'vllm:num_requests_waiting{model_name="example/model"} 1\n'
        'vllm:custom_experimental_metric{lane="fast"} 99\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "example/model"}]})
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": "0.8.5-test"})
        if request.url.path == "/metrics":
            return httpx.Response(200, text=prom_text)
        if request.url.path == "/v1/chat/completions":
            chunks = [
                _sse_event({"choices": [{"delta": {"content": "ok"}}]}),
                _sse_event({"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}),
                "data: [DONE]\n\n",
            ]
            return httpx.Response(200, stream=_SlowSSEStream(chunks, delay_s=0.001))
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = VLLMAdapter("http://gpu-node.internal:8000", client=client)
    try:
        assert adapter.health_check() is True
        assert adapter.readiness_check() is True
        version = adapter.fetch_version()
        assert version.version == "0.8.5-test"
        assert version.provenance == ProvenanceTag.MEASURED

        result = adapter.execute(
            WorkloadConfig(
                benchmark_id="bench-vllm-1",
                model_name="example/model",
                prompt_length=8,
                output_length=4,
                request_count=1,
                concurrency=1,
            )
        )
    finally:
        client.close()

    assert result.adapter_name == "vllm"
    vllm_samples = [s for s in result.samples if s.source == "vllm_metrics"]
    assert any(s.raw_metric_name == "vllm:gpu_cache_usage_perc" for s in vllm_samples)
    assert any(s.metric_name == "vllm_kv_cache_usage_ratio" for s in vllm_samples)
    assert any(s.metric_name == "vllm_requests_running" for s in vllm_samples)
    assert any(s.metric_name == "vllm_requests_waiting" for s in vllm_samples)
    assert any(
        s.raw_metric_name == "vllm:custom_experimental_metric"
        and s.metric_name == "vllm_raw.vllm:custom_experimental_metric"
        for s in vllm_samples
    )


def test_persist_synthetic_samples_round_trip(db_session: Session) -> None:
    model_spec = ModelSpec(model_name="example/model")
    hardware = HardwareProfile(
        gpu_model="UNAVAILABLE (CPU-only host)",
        hardware_spec_provenance=ProvenanceTag.UNAVAILABLE.value,
    )
    workload = Workload(workload_name="syn", workload_type="text_generation")
    db_session.add_all([model_spec, hardware, workload])
    db_session.commit()

    run = BenchmarkRun(
        workload_id=workload.id,
        model_spec_id=model_spec.id,
        hardware_profile_id=hardware.id,
        status=BenchmarkStatus.COMPLETED.value,
    )
    db_session.add(run)
    db_session.commit()

    result = SyntheticAdapter().execute(
        WorkloadConfig(
            benchmark_id=run.id,
            model_name="example/model",
            prompt_length=64,
            output_length=32,
            request_count=2,
            concurrency=1,
            seed=99,
        )
    )
    persisted = persist_metric_samples(db_session, result.samples)
    assert len(persisted) == len(result.samples)
    fetched = db_session.query(MetricSample).filter_by(benchmark_id=run.id).all()
    assert len(fetched) == len(result.samples)
    assert all(s.provenance == ProvenanceTag.SIMULATED.value for s in fetched)
