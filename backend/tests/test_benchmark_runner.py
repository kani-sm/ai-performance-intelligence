"""Tests for BenchmarkRunner modes, overload policies, pacing, lifecycle, and persistence."""

import random
import threading
import time

import pytest
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.enums import (
    ArrivalProcess,
    BenchmarkStatus,
    CacheControlPolicy,
    ExecutionMode,
    OverloadPolicy,
    ProvenanceTag,
)
from app.data.models import BenchmarkRun, HardwareProfile, MetricSample, ModelSpec, Workload
from app.measurement import (
    BenchmarkRunConfig,
    BenchmarkRunner,
    HardwareDiscoveryCollector,
    RequestInvocation,
    RequestObservation,
    TelemetrySampler,
    build_prompt_with_cache_control,
    summarize_repetition_group,
)
from app.measurement.runner import _generate_inter_arrival_delays


def _seed_entities(db_session: Session) -> tuple[str, str, str]:
    ms = ModelSpec(model_name="example/test-model")
    hw = HardwareProfile(
        gpu_model="UNAVAILABLE (CPU-only test)",
        hardware_spec_provenance=ProvenanceTag.UNAVAILABLE.value,
    )
    wl = Workload(workload_name="bench-wl", workload_type="text_generation")
    db_session.add_all([ms, hw, wl])
    db_session.commit()
    return wl.id, ms.id, hw.id


def test_unique_prefix_and_cache_hit_policies() -> None:
    rng_a = random.Random(10)
    unique = [
        build_prompt_with_cache_control(
            rng=rng_a,
            prompt_length=16,
            cache_control=CacheControlPolicy.UNIQUE_PREFIXES,
            request_index=i,
        )
        for i in range(5)
    ]
    assert len(set(unique)) == 5

    rng_b = random.Random(10)
    shared = [
        build_prompt_with_cache_control(
            rng=rng_b,
            prompt_length=16,
            cache_control=CacheControlPolicy.PREFIX_CACHE_HIT,
            request_index=i,
        )
        for i in range(5)
    ]
    assert len(set(shared)) == 1
    assert shared[0].startswith("[shared-cache-prefix-v1]")


def test_fixed_and_poisson_arrival_pacing_generation() -> None:
    fixed = _generate_inter_arrival_delays(
        count=5,
        rate_rps=10.0,
        process=ArrivalProcess.FIXED,
        rng=random.Random(1),
    )
    assert fixed == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])

    poisson_a = _generate_inter_arrival_delays(
        count=50,
        rate_rps=20.0,
        process=ArrivalProcess.POISSON,
        rng=random.Random(42),
    )
    poisson_b = _generate_inter_arrival_delays(
        count=50,
        rate_rps=20.0,
        process=ArrivalProcess.POISSON,
        rng=random.Random(42),
    )
    assert poisson_a == poisson_b
    assert all(poisson_a[i] > poisson_a[i - 1] for i in range(1, len(poisson_a)))
    gaps = [poisson_a[i] - poisson_a[i - 1] for i in range(1, len(poisson_a))]
    assert len({round(g, 6) for g in gaps}) > 10  # Exponentially varied inter-arrivals


def test_closed_loop_concurrency_and_warmup_exclusion() -> None:
    lock = threading.Lock()
    active = 0
    max_seen = 0

    def executor(inv: RequestInvocation) -> RequestObservation:
        nonlocal active, max_seen
        with lock:
            active += 1
            max_seen = max(max_seen, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        # Give warmup huge latency so we prove warmup is strictly excluded from stats.
        ttft = 9999.0 if inv.is_warmup else 10.0
        return RequestObservation(
            succeeded=True,
            ttft_ms=ttft,
            tpot_ms=2.0,
            end_to_end_latency_ms=20.0 if not inv.is_warmup else 9999.0,
            input_tokens=16,
            output_tokens=8,
        )

    runner = BenchmarkRunner(executor)
    cfg = BenchmarkRunConfig(
        workload_id="w-1",
        model_spec_id="m-1",
        hardware_profile_id="h-1",
        execution_mode=ExecutionMode.CLOSED_LOOP,
        prompt_length=16,
        output_length=8,
        concurrency=3,
        max_in_flight_requests=2,
        warmup_request_count=2,
        request_count=6,
        provenance=ProvenanceTag.SIMULATED,
    )
    result = runner.run(cfg)

    assert result.status == BenchmarkStatus.COMPLETED
    assert max_seen <= 2
    assert result.peak_in_flight_requests <= 2
    assert result.completed_request_count == 6
    assert result.warmup_request_count == 2
    assert result.statistics.ttft_ms.mean == pytest.approx(10.0)
    assert result.statistics.output_tokens_per_sec is not None


def test_open_loop_block_policy_records_local_delay_and_dispatch_rate() -> None:
    def slow_executor(_inv: RequestInvocation) -> RequestObservation:
        time.sleep(0.08)
        return RequestObservation(
            succeeded=True,
            ttft_ms=10.0,
            tpot_ms=2.0,
            end_to_end_latency_ms=80.0,
            input_tokens=10,
            output_tokens=10,
        )

    runner = BenchmarkRunner(slow_executor)
    cfg = BenchmarkRunConfig(
        workload_id="w-1",
        model_spec_id="m-1",
        hardware_profile_id="h-1",
        execution_mode=ExecutionMode.OPEN_LOOP,
        arrival_process=ArrivalProcess.FIXED,
        overload_policy=OverloadPolicy.BLOCK,
        prompt_length=10,
        output_length=10,
        target_arrival_rate_rps=100.0,  # arrival every 10 ms vs 80 ms execution
        max_in_flight_requests=1,
        concurrency=1,
        request_count=4,
        provenance=ProvenanceTag.SIMULATED,
    )
    result = runner.run(cfg)

    assert result.status == BenchmarkStatus.COMPLETED
    assert result.dropped_request_count == 0
    assert result.completed_request_count == 4
    assert result.peak_in_flight_requests == 1
    assert result.statistics.client_queue_delay_ms.max is not None
    assert result.statistics.client_queue_delay_ms.max > 20.0
    assert result.target_arrival_rate_rps == 100.0
    assert result.actual_dispatch_rate_rps is not None
    assert result.actual_dispatch_rate_rps < result.target_arrival_rate_rps


def test_open_loop_drop_policy_rejects_excess_arrivals() -> None:
    def slow_executor(_inv: RequestInvocation) -> RequestObservation:
        time.sleep(0.12)
        return RequestObservation(
            succeeded=True,
            ttft_ms=10.0,
            tpot_ms=2.0,
            end_to_end_latency_ms=120.0,
            input_tokens=10,
            output_tokens=10,
        )

    runner = BenchmarkRunner(slow_executor)
    cfg = BenchmarkRunConfig(
        workload_id="w-1",
        model_spec_id="m-1",
        hardware_profile_id="h-1",
        execution_mode=ExecutionMode.OPEN_LOOP,
        arrival_process=ArrivalProcess.FIXED,
        overload_policy=OverloadPolicy.DROP,
        prompt_length=10,
        output_length=10,
        target_arrival_rate_rps=100.0,
        max_in_flight_requests=1,
        concurrency=1,
        request_count=5,
        provenance=ProvenanceTag.SIMULATED,
    )
    result = runner.run(cfg)

    assert result.status == BenchmarkStatus.COMPLETED
    assert result.dropped_request_count >= 2
    assert result.accepted_request_count + result.dropped_request_count == 5
    assert result.completed_request_count == result.accepted_request_count
    assert result.statistics.dropped_rate is not None
    assert result.statistics.dropped_rate > 0.0
    assert any("DROP overload policy rejected" in w for w in result.warnings)


def test_cancellation_and_timeout_record_partial_runs() -> None:
    cancel_event = threading.Event()
    calls = 0

    def cancelling_executor(inv: RequestInvocation) -> RequestObservation:
        nonlocal calls
        calls += 1
        if calls == 2:
            cancel_event.set()
        return RequestObservation(
            succeeded=True,
            ttft_ms=5.0,
            tpot_ms=1.0,
            end_to_end_latency_ms=10.0,
            input_tokens=4,
            output_tokens=4,
        )

    cfg = BenchmarkRunConfig(
        workload_id="w-1",
        model_spec_id="m-1",
        hardware_profile_id="h-1",
        execution_mode=ExecutionMode.CLOSED_LOOP,
        prompt_length=8,
        output_length=8,
        concurrency=1,
        request_count=10,
        provenance=ProvenanceTag.SIMULATED,
    )
    cancelled = BenchmarkRunner(cancelling_executor).run(cfg, cancel_event=cancel_event)
    assert cancelled.status == BenchmarkStatus.CANCELLED
    assert cancelled.partial_run is True
    assert 1 <= cancelled.completed_request_count < 10

    def timeout_executor(_inv: RequestInvocation) -> RequestObservation:
        raise TimeoutError("exceeded per-request timeout")

    timed_out = BenchmarkRunner(timeout_executor).run(
        cfg.model_copy(update={"request_count": 2, "request_timeout_s": 0.1})
    )
    assert timed_out.status == BenchmarkStatus.FAILED
    assert timed_out.timed_out_request_count == 2


def test_sqlite_persistence_metadata_and_repetition_grouping(db_session: Session) -> None:
    wl_id, ms_id, hw_id = _seed_entities(db_session)

    with pytest.raises(ValidationError, match="credentials"):
        BenchmarkRunConfig(
            workload_id=wl_id,
            model_spec_id=ms_id,
            hardware_profile_id=hw_id,
            prompt_length=8,
            output_length=8,
            full_vllm_launch_command="vllm serve model --api-key supersecret",
        )

    def fast_executor(_inv: RequestInvocation) -> RequestObservation:
        time.sleep(0.01)
        return RequestObservation(
            succeeded=True,
            ttft_ms=12.0,
            tpot_ms=3.0,
            end_to_end_latency_ms=36.0,
            input_tokens=32,
            output_tokens=16,
        )

    run_throughputs: list[float | None] = []
    group_id = "exp-group-001"

    for rep_idx in range(3):
        sampler = TelemetrySampler(
            benchmark_id="placeholder",
            sampling_interval_s=0.05,
            hardware_collector=HardwareDiscoveryCollector(load_system_modules=False),
            attach_gpu_telemetry=False,
        )
        runner = BenchmarkRunner(
            fast_executor,
            db_session=db_session,
            sampler=sampler,
            source_name="unit_test_runner",
        )
        cfg = BenchmarkRunConfig(
            workload_id=wl_id,
            model_spec_id=ms_id,
            hardware_profile_id=hw_id,
            execution_mode=ExecutionMode.CLOSED_LOOP,
            prompt_length=32,
            output_length=16,
            concurrency=1,
            warmup_request_count=1,
            request_count=3,
            seed=100 + rep_idx,
            full_vllm_launch_command="vllm serve example/test-model --dtype bfloat16",
            vllm_version="0.8.5-test",
            model_revision="rev-model-1",
            tokenizer_revision="rev-tok-1",
            repetition_group_id=group_id,
            repetition_index=rep_idx,
            collector_host_id="host-a:deadbeef",
            gpu_uuid=None,
            provenance=ProvenanceTag.SIMULATED,
        )
        res = runner.run(cfg)
        assert res.status == BenchmarkStatus.COMPLETED
        run_throughputs.append(res.statistics.output_tokens_per_sec)

        row = db_session.get(BenchmarkRun, res.benchmark_id)
        assert row is not None
        assert row.repetition_group_id == group_id
        assert row.repetition_index == rep_idx
        assert row.vllm_version == "0.8.5-test"
        assert row.model_revision == "rev-model-1"
        assert row.tokenizer_revision == "rev-tok-1"
        assert row.collector_host_id == "host-a:deadbeef"
        assert row.full_vllm_launch_command == "vllm serve example/test-model --dtype bfloat16"

        persisted_samples = db_session.query(MetricSample).filter_by(benchmark_id=row.id).all()
        assert any(s.metric_name == "output_tokens_per_sec" for s in persisted_samples)
        assert any(
            s.metric_name == "dram_bandwidth_achieved_gbps"
            and s.provenance == ProvenanceTag.UNAVAILABLE.value
            for s in persisted_samples
        )

    rep_summary = summarize_repetition_group(
        repetition_group_id=group_id,
        metric_name="output_tokens_per_sec",
        unit="tokens/s",
        run_values=run_throughputs,
        provenance=ProvenanceTag.SIMULATED,
    )
    assert rep_summary.repetition_count == 3
    assert rep_summary.meets_minimum is True


def test_metric_conversion_failure_marks_benchmark_failed(db_session, monkeypatch):
    from app.measurement import runner as runner_module

    workload_id, model_spec_id, hardware_profile_id = _seed_entities(db_session)

    def executor(_inv):
        return RequestObservation(
            succeeded=True,
            ttft_ms=10.0,
            tpot_ms=2.0,
            end_to_end_latency_ms=20.0,
            input_tokens=8,
            output_tokens=8,
        )

    def fail_conversion(*args, **kwargs):
        raise RuntimeError("simulated metric conversion failure")

    monkeypatch.setattr(
        runner_module,
        "statistics_to_metric_samples",
        fail_conversion,
    )

    config = BenchmarkRunConfig(
        workload_id=workload_id,
        model_spec_id=model_spec_id,
        hardware_profile_id=hardware_profile_id,
        prompt_length=8,
        output_length=8,
        request_count=1,
        warmup_request_count=0,
        provenance=ProvenanceTag.SIMULATED,
    )

    with pytest.raises(RuntimeError, match="simulated metric conversion failure"):
        BenchmarkRunner(executor, db_session=db_session).run(config)

    benchmark = db_session.query(BenchmarkRun).one()
    assert benchmark.status == BenchmarkStatus.FAILED
    assert benchmark.completed_at is not None
