"""Streaming OpenAI-compatible HTTP adapter with strict usage-based token accounting."""

import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import Any

import httpx

from app.core.enums import ProvenanceTag
from app.data.schemas import MetricSampleCreate
from app.measurement.adapters.base import WorkloadAdapter
from app.measurement.contracts import RequestTiming, WorkloadConfig, WorkloadExecutionResult


def _build_prompt(rng: random.Random, prompt_length: int, cache_control: str, index: int) -> str:
    """Build deterministic prompt text with unique prefix when prefix caching is controlled."""
    prefix = ""
    if cache_control == "unique_prefixes":
        prefix = f"[run-nonce-{index}-{rng.getrandbits(64):016x}] "
    filler_unit = "benchmark "
    target_chars = max(prompt_length * 4, len(prefix) + 1)
    remaining = max(target_chars - len(prefix), 0)
    repeats = (remaining // len(filler_unit)) + 1
    return (prefix + (filler_unit * repeats))[:target_chars]


def _extract_delta_text(event_payload: dict[str, Any]) -> str:
    choices = event_payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    delta = first.get("delta")
    if isinstance(delta, dict) and isinstance(delta.get("content"), str):
        return delta["content"]
    if isinstance(first.get("text"), str):
        return first["text"]
    return ""


def _extract_usage_tokens(event_payload: dict[str, Any]) -> tuple[int | None, int | None]:
    usage = event_payload.get("usage")
    if not isinstance(usage, dict):
        return None, None
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    valid_prompt = (
        prompt_tokens
        if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool)
        else None
    )
    valid_completion = (
        completion_tokens
        if isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool)
        else None
    )
    return valid_prompt, valid_completion


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


class OpenAICompatibleAdapter(WorkloadAdapter):
    """Streaming client for generic OpenAI-compatible ``/v1/chat/completions`` endpoints.

    Uses monotonic ``time.perf_counter()`` timestamps for latency measurements.
    Token counts are extracted exclusively from the API ``usage`` payload — streaming
    chunks are never assumed to equal tokens. Missing token counts are recorded as
    ``UNAVAILABLE`` with ``value=None``.
    """

    adapter_name = "openai_compatible"

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        # Keep secret header private; never log or persist in MetricSample labels or warnings.
        self._api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout_s)

    def _auth_headers(self) -> dict[str, str]:
        headers = {"Accept": "text/event-stream", "Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def health_check(self) -> bool:
        try:
            response = self._client.get(
                f"{self.base_url}/v1/models",
                headers={"Authorization": f"Bearer {self._api_key}"} if self._api_key else {},
            )
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    def readiness_check(self) -> bool:
        return self.health_check()

    def _execute_single_request(
        self,
        config: WorkloadConfig,
        request_index: int,
        prompt: str,
        is_warmup: bool,
    ) -> RequestTiming:
        payload: dict[str, Any] = {
            "model": config.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": config.output_length,
            "temperature": config.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        start_mono = time.perf_counter()
        first_token_mono: float | None = None
        input_tokens: int | None = None
        output_tokens: int | None = None

        try:
            with self._client.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                headers=self._auth_headers(),
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    return RequestTiming(
                        request_index=request_index,
                        is_warmup=is_warmup,
                        succeeded=False,
                        error=f"HTTP {response.status_code}",
                    )

                for raw_line in response.iter_lines():
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue

                    if first_token_mono is None and _extract_delta_text(event):
                        first_token_mono = time.perf_counter()

                    p_tok, c_tok = _extract_usage_tokens(event)
                    if p_tok is not None:
                        input_tokens = p_tok
                    if c_tok is not None:
                        output_tokens = c_tok

            end_mono = time.perf_counter()
        except httpx.HTTPError as exc:
            return RequestTiming(
                request_index=request_index,
                is_warmup=is_warmup,
                succeeded=False,
                error=type(exc).__name__,
            )

        e2e_ms = (end_mono - start_mono) * 1000.0
        ttft_ms = (first_token_mono - start_mono) * 1000.0 if first_token_mono is not None else None
        # Only compute TPOT from API usage token counts, never from streaming chunk counts.
        tpot_ms: float | None = None
        if first_token_mono is not None and output_tokens is not None and output_tokens > 1:
            tpot_ms = ((end_mono - first_token_mono) * 1000.0) / (output_tokens - 1)

        if input_tokens is not None and output_tokens is not None:
            token_provenance = ProvenanceTag.MEASURED
        else:
            token_provenance = ProvenanceTag.UNAVAILABLE

        return RequestTiming(
            request_index=request_index,
            is_warmup=is_warmup,
            succeeded=True,
            ttft_ms=round(ttft_ms, 4) if ttft_ms is not None else None,
            tpot_ms=round(tpot_ms, 4) if tpot_ms is not None else None,
            end_to_end_latency_ms=round(e2e_ms, 4),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            token_count_provenance=token_provenance,
        )

    def execute(self, config: WorkloadConfig) -> WorkloadExecutionResult:
        rng = random.Random(config.seed)
        total_requests = config.warmup_request_count + config.request_count
        prompts = [
            _build_prompt(rng, config.prompt_length, config.cache_control, idx)
            for idx in range(total_requests)
        ]

        # Run warmup sequentially first so steady-state timing excludes cold start.
        timings: list[RequestTiming] = []
        for idx in range(config.warmup_request_count):
            timings.append(self._execute_single_request(config, idx, prompts[idx], is_warmup=True))

        started_at = datetime.now(UTC)
        run_start_mono = time.perf_counter()
        measured_results: list[RequestTiming] = []
        spacing_s = (1.0 / config.arrival_rate_rps) if config.arrival_rate_rps else 0.0

        with ThreadPoolExecutor(max_workers=config.concurrency) as pool:
            futures = []
            for offset in range(config.request_count):
                idx = config.warmup_request_count + offset
                if spacing_s > 0.0 and offset > 0:
                    target_time = run_start_mono + (offset * spacing_s)
                    remaining = target_time - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
                futures.append(
                    pool.submit(self._execute_single_request, config, idx, prompts[idx], False)
                )
            for future in as_completed(futures):
                measured_results.append(future.result())

        run_end_mono = time.perf_counter()
        completed_at = datetime.now(UTC)
        duration_s = max(run_end_mono - run_start_mono, 1e-6)
        measured_results.sort(key=lambda r: r.request_index)
        timings.extend(measured_results)

        succeeded = [r for r in measured_results if r.succeeded]
        failed = [r for r in measured_results if not r.succeeded]
        actual_dispatch_rate = config.request_count / duration_s

        ttfts = [r.ttft_ms for r in succeeded if r.ttft_ms is not None]
        tpots = [r.tpot_ms for r in succeeded if r.tpot_ms is not None]
        e2es = [r.end_to_end_latency_ms for r in succeeded if r.end_to_end_latency_ms is not None]
        input_counts = [r.input_tokens for r in succeeded if r.input_tokens is not None]
        output_counts = [r.output_tokens for r in succeeded if r.output_tokens is not None]

        warnings: list[str] = []
        errors: list[str] = [r.error for r in failed if r.error]
        labels = {
            "adapter": self.adapter_name,
            "model_name": config.model_name,
            "cache_control": config.cache_control,
        }

        def _measured_or_unavailable(
            name: str,
            value: float | None,
            unit: str,
        ) -> MetricSampleCreate:
            if value is None:
                return MetricSampleCreate(
                    benchmark_id=config.benchmark_id,
                    metric_name=name,
                    value=None,
                    unit=unit,
                    timestamp=completed_at,
                    source=self.adapter_name,
                    provenance=ProvenanceTag.UNAVAILABLE,
                    labels_json=labels,
                )
            return MetricSampleCreate(
                benchmark_id=config.benchmark_id,
                metric_name=name,
                value=round(value, 4),
                unit=unit,
                timestamp=completed_at,
                source=self.adapter_name,
                provenance=ProvenanceTag.MEASURED,
                labels_json=labels,
            )

        all_have_input = bool(succeeded) and len(input_counts) == len(succeeded)
        all_have_output = bool(succeeded) and len(output_counts) == len(succeeded)

        if succeeded and not all_have_input:
            warnings.append(
                "One or more responses omitted usage.prompt_tokens; "
                "input token counts/throughput recorded as UNAVAILABLE."
            )
        if succeeded and not all_have_output:
            warnings.append(
                "One or more responses omitted usage.completion_tokens; "
                "output token counts/throughput and TPOT recorded as UNAVAILABLE."
            )

        samples = [
            _measured_or_unavailable(
                "client_ttft_mean_ms", (sum(ttfts) / len(ttfts)) if ttfts else None, "ms"
            ),
            _measured_or_unavailable(
                "client_ttft_p50_ms", _percentile(ttfts, 0.50) if ttfts else None, "ms"
            ),
            _measured_or_unavailable(
                "client_ttft_p95_ms", _percentile(ttfts, 0.95) if ttfts else None, "ms"
            ),
            _measured_or_unavailable(
                "client_tpot_mean_ms", (sum(tpots) / len(tpots)) if tpots else None, "ms"
            ),
            _measured_or_unavailable(
                "client_e2e_latency_mean_ms", (sum(e2es) / len(e2es)) if e2es else None, "ms"
            ),
            _measured_or_unavailable(
                "client_request_throughput_rps",
                (len(succeeded) / duration_s) if succeeded else None,
                "req/s",
            ),
            _measured_or_unavailable(
                "client_output_token_throughput_tps",
                (sum(output_counts) / duration_s) if all_have_output else None,
                "tokens/s",
            ),
            _measured_or_unavailable(
                "client_input_token_throughput_tps",
                (sum(input_counts) / duration_s) if all_have_input else None,
                "tokens/s",
            ),
            _measured_or_unavailable(
                "total_input_tokens",
                float(sum(input_counts)) if all_have_input else None,
                "tokens",
            ),
            _measured_or_unavailable(
                "total_output_tokens",
                float(sum(output_counts)) if all_have_output else None,
                "tokens",
            ),
        ]

        return WorkloadExecutionResult(
            benchmark_id=config.benchmark_id,
            adapter_name=self.adapter_name,
            provenance=ProvenanceTag.MEASURED if succeeded else ProvenanceTag.UNAVAILABLE,
            started_at=started_at,
            completed_at=completed_at,
            duration_s=round(duration_s, 6),
            target_arrival_rate_rps=config.arrival_rate_rps,
            actual_dispatch_rate_rps=round(actual_dispatch_rate, 4),
            request_count=config.request_count,
            warmup_request_count=config.warmup_request_count,
            succeeded_count=len(succeeded),
            failed_count=len(failed),
            requests=timings,
            samples=samples,
            warnings=warnings,
            errors=errors,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
