"""Deterministic synthetic adapter emitting strictly SIMULATED observations."""

import math
import random
from datetime import UTC, datetime, timedelta

from app.core.enums import ProvenanceTag
from app.data.schemas import MetricSampleCreate
from app.measurement.adapters.base import WorkloadAdapter
from app.measurement.contracts import RequestTiming, WorkloadConfig, WorkloadExecutionResult


class SyntheticAdapter(WorkloadAdapter):
    """Deterministic workload simulator for dev, testing, and showcase runs.

    Every metric and request observation emitted by this adapter is tagged ``SIMULATED``
    and must never be presented as real hardware measurement.
    """

    adapter_name = "synthetic"

    def health_check(self) -> bool:
        return True

    def readiness_check(self) -> bool:
        return True

    def execute(self, config: WorkloadConfig) -> WorkloadExecutionResult:
        rng = random.Random(config.seed)
        started_at = datetime.now(UTC)

        total_requests = config.warmup_request_count + config.request_count
        requests: list[RequestTiming] = []
        measured_ttfts: list[float] = []
        measured_tpots: list[float] = []
        measured_e2es: list[float] = []
        total_input_tokens = 0
        total_output_tokens = 0

        # Deterministic synthetic formulas driven strictly by config + seed (SIMULATED only).
        base_ttft_ms = 18.0 + (config.prompt_length * 0.04) + (config.concurrency * 2.5)
        base_tpot_ms = 8.0 + (config.concurrency * 0.9)

        for idx in range(total_requests):
            is_warmup = idx < config.warmup_request_count
            ttft_ms = round(base_ttft_ms * rng.uniform(0.92, 1.08), 3)
            tpot_ms = round(base_tpot_ms * rng.uniform(0.92, 1.08), 3)
            e2e_ms = round(ttft_ms + max(config.output_length - 1, 0) * tpot_ms, 3)

            requests.append(
                RequestTiming(
                    request_index=idx,
                    is_warmup=is_warmup,
                    succeeded=True,
                    ttft_ms=ttft_ms,
                    tpot_ms=tpot_ms,
                    end_to_end_latency_ms=e2e_ms,
                    input_tokens=config.prompt_length,
                    output_tokens=config.output_length,
                    token_count_provenance=ProvenanceTag.SIMULATED,
                )
            )
            if not is_warmup:
                measured_ttfts.append(ttft_ms)
                measured_tpots.append(tpot_ms)
                measured_e2es.append(e2e_ms)
                total_input_tokens += config.prompt_length
                total_output_tokens += config.output_length

        if config.arrival_rate_rps is not None:
            spacing_s = 1.0 / config.arrival_rate_rps
            sim_duration_s = max(spacing_s * config.request_count, 0.001)
            actual_dispatch_rate = config.request_count / sim_duration_s
        else:
            mean_e2e_s = (sum(measured_e2es) / len(measured_e2es)) / 1000.0
            sim_duration_s = max((mean_e2e_s * config.request_count) / config.concurrency, 0.001)
            actual_dispatch_rate = config.request_count / sim_duration_s

        completed_at = started_at + timedelta(seconds=sim_duration_s)
        req_throughput = config.request_count / sim_duration_s
        out_tps = total_output_tokens / sim_duration_s
        in_tps = total_input_tokens / sim_duration_s

        def _percentile(values: list[float], pct: float) -> float:
            ordered = sorted(values)
            pos = max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered)) - 1))
            return ordered[pos]

        labels = {
            "adapter": self.adapter_name,
            "model_name": config.model_name,
            "seed": config.seed,
            "cache_control": config.cache_control,
            "synthetic": True,
        }

        def _sample(name: str, value: float, unit: str) -> MetricSampleCreate:
            return MetricSampleCreate(
                benchmark_id=config.benchmark_id,
                metric_name=name,
                value=round(value, 4),
                unit=unit,
                timestamp=completed_at,
                source="synthetic_adapter",
                provenance=ProvenanceTag.SIMULATED,
                labels_json=labels,
                raw_metric_name=None,
            )

        samples = [
            _sample("client_ttft_mean_ms", sum(measured_ttfts) / len(measured_ttfts), "ms"),
            _sample("client_ttft_p50_ms", _percentile(measured_ttfts, 0.50), "ms"),
            _sample("client_ttft_p95_ms", _percentile(measured_ttfts, 0.95), "ms"),
            _sample("client_tpot_mean_ms", sum(measured_tpots) / len(measured_tpots), "ms"),
            _sample("client_e2e_latency_mean_ms", sum(measured_e2es) / len(measured_e2es), "ms"),
            _sample("client_request_throughput_rps", req_throughput, "req/s"),
            _sample("client_output_token_throughput_tps", out_tps, "tokens/s"),
            _sample("client_input_token_throughput_tps", in_tps, "tokens/s"),
            _sample("total_input_tokens", float(total_input_tokens), "tokens"),
            _sample("total_output_tokens", float(total_output_tokens), "tokens"),
        ]

        return WorkloadExecutionResult(
            benchmark_id=config.benchmark_id,
            adapter_name=self.adapter_name,
            provenance=ProvenanceTag.SIMULATED,
            started_at=started_at,
            completed_at=completed_at,
            duration_s=round(sim_duration_s, 6),
            target_arrival_rate_rps=config.arrival_rate_rps,
            actual_dispatch_rate_rps=round(actual_dispatch_rate, 4),
            request_count=config.request_count,
            warmup_request_count=config.warmup_request_count,
            succeeded_count=config.request_count,
            failed_count=0,
            requests=requests,
            samples=samples,
            warnings=[
                "All metrics produced by SyntheticAdapter are SIMULATED and must not be "
                "reported as real hardware measurements."
            ],
        )
