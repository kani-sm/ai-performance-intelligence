"""Benchmark runner supporting closed-loop concurrency and open-loop arrival rates.

Implements:
- Closed-loop concurrency execution (dispatch next on completion up to cap).
- Open-loop arrival-rate execution (FIXED and POISSON arrival processes).
- Explicit ``max_in_flight_requests`` overload policies: ``BLOCK`` and ``DROP``.
- Lifecycle transitions: ``QUEUED -> RUNNING -> COMPLETED / FAILED / CANCELLED``.
- Warm-up exclusion, timeout, cancellation, partial-run recording, and progress hooks.
- Concurrent ``TelemetrySampler`` integration tied to ``benchmark_id``.
- Safe SQLite persistence (rejects credentials in ``full_vllm_launch_command``).
"""

import platform
import random
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy.orm import Session

from app.core.enums import (
    ArrivalProcess,
    BenchmarkStatus,
    CacheControlPolicy,
    ExecutionMode,
    OverloadPolicy,
    ProvenanceTag,
)
from app.core.security import validate_launch_command_no_secrets
from app.data.models import BenchmarkRun
from app.data.schemas import MetricSampleCreate
from app.measurement.persistence import persist_metric_samples
from app.measurement.sampler import TelemetrySampler
from app.measurement.statistics import (
    BenchmarkStatisticsSummary,
    statistics_to_metric_samples,
    summarize_distribution,
)


def build_prompt_with_cache_control(
    *,
    rng: random.Random,
    prompt_length: int,
    cache_control: CacheControlPolicy | str,
    request_index: int,
) -> str:
    """Build deterministic prompt honoring cache-control policy.

    Defaults to unique/randomized prefixes to prevent unintended vLLM prefix-cache hits.
    """
    policy = str(cache_control)
    if policy == CacheControlPolicy.UNIQUE_PREFIXES.value:
        prefix = f"[run-prefix-{request_index}-{rng.getrandbits(64):016x}] "
    elif policy == CacheControlPolicy.PREFIX_CACHE_HIT.value:
        prefix = "[shared-cache-prefix-v1] "
    else:
        prefix = ""

    filler = "token "
    target_chars = max(prompt_length * 4, len(prefix) + 1)
    needed = max(target_chars - len(prefix), 0)
    repeats = (needed // len(filler)) + 1
    return (prefix + (filler * repeats))[:target_chars]


class RequestInvocation(BaseModel):
    """Input passed to a single request executor invocation."""

    model_config = ConfigDict(extra="forbid")

    request_index: int = Field(ge=0)
    is_warmup: bool = False
    prompt: str
    prompt_length: int = Field(gt=0)
    output_length: int = Field(gt=0)
    timeout_s: float | None = Field(default=None, gt=0)
    scheduled_arrival_mono: float | None = None
    dispatch_mono: float


class RequestObservation(BaseModel):
    """Raw factual result returned by a request executor."""

    model_config = ConfigDict(extra="forbid")

    succeeded: bool
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    end_to_end_latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    server_queue_delay_ms: float | None = None
    error: str | None = None


RequestExecutor = Callable[[RequestInvocation], RequestObservation]


class RequestRecord(BaseModel):
    """Complete per-request timeline and outcome record emitted by BenchmarkRunner."""

    model_config = ConfigDict(extra="forbid")

    request_index: int = Field(ge=0)
    is_warmup: bool = False
    status: str  # "COMPLETED" | "FAILED" | "DROPPED" | "TIMEOUT" | "CANCELLED"
    scheduled_arrival_offset_ms: float | None = None
    dispatch_offset_ms: float | None = None
    completion_offset_ms: float | None = None
    client_queue_delay_ms: float | None = None
    server_queue_delay_ms: float | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    end_to_end_latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None


class BenchmarkRunConfig(BaseModel):
    """Full configuration for a single independent benchmark trial."""

    model_config = ConfigDict(extra="forbid")

    workload_id: str = Field(min_length=1, max_length=36)
    model_spec_id: str = Field(min_length=1, max_length=36)
    hardware_profile_id: str = Field(min_length=1, max_length=36)

    execution_mode: ExecutionMode = ExecutionMode.CLOSED_LOOP
    arrival_process: ArrivalProcess = ArrivalProcess.FIXED
    overload_policy: OverloadPolicy = OverloadPolicy.BLOCK

    prompt_length: int = Field(gt=0)
    output_length: int = Field(gt=0)
    concurrency: int = Field(gt=0, default=1)
    max_in_flight_requests: int | None = Field(default=None, gt=0)
    target_arrival_rate_rps: float | None = Field(default=None, gt=0)
    request_count: int = Field(gt=0, default=1)
    warmup_request_count: int = Field(ge=0, default=0)
    max_duration_s: float | None = Field(default=None, gt=0)
    request_timeout_s: float | None = Field(default=None, gt=0)
    seed: int = 42
    cache_control: CacheControlPolicy = CacheControlPolicy.UNIQUE_PREFIXES

    # Metadata & repetition tracking
    full_vllm_launch_command: str | None = None
    vllm_version: str | None = Field(default=None, max_length=64)
    model_revision: str | None = Field(default=None, max_length=128)
    tokenizer_revision: str | None = Field(default=None, max_length=128)
    repetition_group_id: str | None = Field(default=None, max_length=64)
    repetition_index: int | None = Field(default=None, ge=0)
    collector_host_id: str | None = Field(default=None, max_length=255)
    gpu_uuid: str | None = Field(default=None, max_length=128)
    environment_snapshot_json: dict[str, Any] | None = None
    provenance: ProvenanceTag = ProvenanceTag.MEASURED

    @field_validator("full_vllm_launch_command")
    @classmethod
    def _validate_command(cls, value: str | None) -> str | None:
        return validate_launch_command_no_secrets(value)

    @model_validator(mode="after")
    def _validate_mode_requirements(self) -> "BenchmarkRunConfig":
        if self.execution_mode == ExecutionMode.OPEN_LOOP and self.target_arrival_rate_rps is None:
            raise ValueError("OPEN_LOOP mode requires target_arrival_rate_rps")
        return self


class BenchmarkRunResult(BaseModel):
    """Complete execution record, timing facts, and statistical summary."""

    model_config = ConfigDict(extra="forbid")

    benchmark_id: str
    status: BenchmarkStatus
    execution_mode: ExecutionMode
    arrival_process: ArrivalProcess | None = None
    overload_policy: OverloadPolicy
    cache_control: CacheControlPolicy
    provenance: ProvenanceTag
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_s: float = Field(ge=0.0, default=0.0)
    target_arrival_rate_rps: float | None = None
    actual_dispatch_rate_rps: float | None = None
    accepted_request_rate_rps: float | None = None
    completed_request_rate_rps: float | None = None
    configured_concurrency: int
    max_in_flight_requests: int
    peak_in_flight_requests: int = Field(ge=0, default=0)
    warmup_request_count: int = Field(ge=0)
    scheduled_request_count: int = Field(ge=0, default=0)
    accepted_request_count: int = Field(ge=0, default=0)
    completed_request_count: int = Field(ge=0, default=0)
    failed_request_count: int = Field(ge=0, default=0)
    dropped_request_count: int = Field(ge=0, default=0)
    timed_out_request_count: int = Field(ge=0, default=0)
    cancelled_request_count: int = Field(ge=0, default=0)
    partial_run: bool = False
    requests: list[RequestRecord] = Field(default_factory=list)
    statistics: BenchmarkStatisticsSummary
    samples: list[MetricSampleCreate] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def default_environment_snapshot() -> dict[str, Any]:
    """Capture non-secret software environment metadata for reproducibility."""
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def _generate_inter_arrival_delays(
    *,
    count: int,
    rate_rps: float,
    process: ArrivalProcess,
    rng: random.Random,
) -> list[float]:
    """Generate monotonic arrival offsets (seconds from t=0) for open-loop execution."""
    offsets: list[float] = []
    elapsed = 0.0
    for idx in range(count):
        if idx > 0:
            if process == ArrivalProcess.FIXED:
                elapsed += 1.0 / rate_rps
            else:
                elapsed += rng.expovariate(rate_rps)
        offsets.append(elapsed)
    return offsets


def _effective_cap(config: BenchmarkRunConfig) -> int:
    if config.max_in_flight_requests is not None:
        return config.max_in_flight_requests
    return config.concurrency


def _compute_statistics(
    *,
    benchmark_id: str,
    provenance: ProvenanceTag,
    duration_s: float,
    measured_records: list[RequestRecord],
) -> BenchmarkStatisticsSummary:
    completed = [r for r in measured_records if r.status == "COMPLETED"]
    failed = [r for r in measured_records if r.status in {"FAILED", "TIMEOUT"}]
    dropped = [r for r in measured_records if r.status == "DROPPED"]
    accepted = [r for r in measured_records if r.status != "DROPPED"]
    scheduled_total = len(measured_records)

    safe_dur = max(duration_s, 1e-6)
    req_per_sec = (len(completed) / safe_dur) if completed else None
    accepted_per_sec = (len(accepted) / safe_dur) if accepted else None

    all_in_present = bool(completed) and all(r.input_tokens is not None for r in completed)
    all_out_present = bool(completed) and all(r.output_tokens is not None for r in completed)
    in_tps = (
        (sum(r.input_tokens for r in completed if r.input_tokens is not None) / safe_dur)
        if all_in_present
        else None
    )
    out_tps = (
        (sum(r.output_tokens for r in completed if r.output_tokens is not None) / safe_dur)
        if all_out_present
        else None
    )

    error_rate = (len(failed) / len(accepted)) if accepted else None
    dropped_rate = (len(dropped) / scheduled_total) if scheduled_total else None

    warnings: list[str] = []
    ttft_dist = summarize_distribution([r.ttft_ms for r in completed], provenance=provenance)
    tpot_dist = summarize_distribution([r.tpot_ms for r in completed], provenance=provenance)
    e2e_dist = summarize_distribution(
        [r.end_to_end_latency_ms for r in completed], provenance=provenance
    )
    client_q_dist = summarize_distribution(
        [r.client_queue_delay_ms for r in accepted if r.client_queue_delay_ms is not None],
        provenance=provenance,
    )
    server_q_dist = summarize_distribution(
        [r.server_queue_delay_ms for r in completed if r.server_queue_delay_ms is not None],
        provenance=provenance,
    )

    for label, dist in (
        ("ttft_ms", ttft_dist),
        ("tpot_ms", tpot_dist),
        ("e2e_latency_ms", e2e_dist),
        ("client_queue_delay_ms", client_q_dist),
        ("server_queue_delay_ms", server_q_dist),
    ):
        if dist.invalid_count > 0:
            warnings.append(f"Filtered {dist.invalid_count} invalid (NaN/Inf) values in {label}.")

    return BenchmarkStatisticsSummary(
        benchmark_id=benchmark_id,
        provenance=provenance,
        duration_s=round(duration_s, 6),
        total_scheduled_requests=scheduled_total,
        accepted_requests=len(accepted),
        completed_requests=len(completed),
        failed_requests=len(failed),
        dropped_requests=len(dropped),
        requests_per_sec=round(req_per_sec, 6) if req_per_sec is not None else None,
        accepted_requests_per_sec=(
            round(accepted_per_sec, 6) if accepted_per_sec is not None else None
        ),
        input_tokens_per_sec=round(in_tps, 6) if in_tps is not None else None,
        output_tokens_per_sec=round(out_tps, 6) if out_tps is not None else None,
        error_rate=round(error_rate, 6) if error_rate is not None else None,
        dropped_rate=round(dropped_rate, 6) if dropped_rate is not None else None,
        ttft_ms=ttft_dist,
        tpot_ms=tpot_dist,
        e2e_latency_ms=e2e_dist,
        client_queue_delay_ms=client_q_dist,
        server_queue_delay_ms=server_q_dist,
        warnings=warnings,
    )


class BenchmarkRunner:
    """Executes closed-loop and open-loop benchmarks with full lifecycle & persistence."""

    def __init__(
        self,
        executor: RequestExecutor,
        *,
        db_session: Session | None = None,
        sampler: TelemetrySampler | None = None,
        source_name: str = "benchmark_runner",
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> None:
        self._executor = executor
        self._db = db_session
        self._sampler = sampler
        self._source_name = source_name
        self._progress_callback = progress_callback

    def _create_queued_run(self, config: BenchmarkRunConfig, explicit_id: str | None) -> str:
        env_snapshot = config.environment_snapshot_json or default_environment_snapshot()
        env_snapshot = {
            **env_snapshot,
            "execution_mode": config.execution_mode.value,
            "arrival_process": (
                config.arrival_process.value
                if config.execution_mode == ExecutionMode.OPEN_LOOP
                else None
            ),
            "cache_control": config.cache_control.value,
            "seed": config.seed,
            "provenance": config.provenance.value,
        }

        if self._db is None:
            return explicit_id or f"run-{random.getrandbits(64):016x}"

        kwargs: dict[str, Any] = {
            "workload_id": config.workload_id,
            "model_spec_id": config.model_spec_id,
            "hardware_profile_id": config.hardware_profile_id,
            "status": BenchmarkStatus.QUEUED.value,
            "full_vllm_launch_command": config.full_vllm_launch_command,
            "vllm_version": config.vllm_version,
            "repetition_group_id": config.repetition_group_id,
            "repetition_index": config.repetition_index,
            "target_arrival_rate_rps": config.target_arrival_rate_rps,
            "concurrency": config.concurrency,
            "max_in_flight_requests": _effective_cap(config),
            "overload_policy": config.overload_policy.value,
            "warmup_request_count": config.warmup_request_count,
            "measured_request_count": config.request_count,
            "model_revision": config.model_revision,
            "tokenizer_revision": config.tokenizer_revision,
            "collector_host_id": config.collector_host_id,
            "gpu_uuid": config.gpu_uuid,
            "environment_snapshot_json": env_snapshot,
        }
        if explicit_id:
            kwargs["id"] = explicit_id
        run = BenchmarkRun(**kwargs)
        self._db.add(run)
        self._db.commit()
        self._db.refresh(run)
        return run.id

    def _update_run_status(
        self,
        benchmark_id: str,
        status: BenchmarkStatus,
        *,
        started_at: datetime | None = None,
        completed_at: datetime | None = None,
        actual_dispatch_rate_rps: float | None = None,
        measured_request_count: int | None = None,
    ) -> None:
        if self._db is None:
            return
        run = self._db.get(BenchmarkRun, benchmark_id)
        if run is None:
            return
        run.status = status.value
        if started_at is not None:
            run.started_at = started_at
        if completed_at is not None:
            run.completed_at = completed_at
        if actual_dispatch_rate_rps is not None:
            run.actual_dispatch_rate_rps = actual_dispatch_rate_rps
        if measured_request_count is not None:
            run.measured_request_count = measured_request_count
        self._db.commit()

    def _report_progress(self, completed: int, total: int, phase: str) -> None:
        if self._progress_callback is not None:
            self._progress_callback(completed, total, phase)

    def run(
        self,
        config: BenchmarkRunConfig,
        *,
        benchmark_id: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> BenchmarkRunResult:
        """Execute a benchmark trial through QUEUED -> RUNNING -> terminal status."""
        cancel = cancel_event or threading.Event()
        run_id = self._create_queued_run(config, benchmark_id)
        cap = _effective_cap(config)
        rng = random.Random(config.seed)
        total_prompts = config.warmup_request_count + config.request_count
        prompts = [
            build_prompt_with_cache_control(
                rng=rng,
                prompt_length=config.prompt_length,
                cache_control=config.cache_control,
                request_index=idx,
            )
            for idx in range(total_prompts)
        ]

        all_records: list[RequestRecord] = []
        measured_records: list[RequestRecord] = []
        errors: list[str] = []
        warnings: list[str] = []
        sampler_samples: list[MetricSampleCreate] = []

        in_flight_lock = threading.Lock()
        active_in_flight = 0
        peak_in_flight = 0

        def _enter_in_flight() -> int:
            nonlocal active_in_flight, peak_in_flight
            with in_flight_lock:
                active_in_flight += 1
                if active_in_flight > peak_in_flight:
                    peak_in_flight = active_in_flight
                return active_in_flight

        def _exit_in_flight() -> None:
            nonlocal active_in_flight
            with in_flight_lock:
                active_in_flight = max(0, active_in_flight - 1)

        def _invoke_request(
            idx: int,
            is_warmup: bool,
            run_origin_mono: float,
            scheduled_arrival_mono: float | None,
            dispatch_mono: float,
            release_cb: Callable[[], None] | None = None,
        ) -> RequestRecord:
            queue_delay_ms = (
                round(max(dispatch_mono - scheduled_arrival_mono, 0.0) * 1000.0, 4)
                if scheduled_arrival_mono is not None
                else None
            )
            invocation = RequestInvocation(
                request_index=idx,
                is_warmup=is_warmup,
                prompt=prompts[idx],
                prompt_length=config.prompt_length,
                output_length=config.output_length,
                timeout_s=config.request_timeout_s,
                scheduled_arrival_mono=scheduled_arrival_mono,
                dispatch_mono=dispatch_mono,
            )
            _enter_in_flight()
            try:
                obs = self._executor(invocation)
                end_mono = time.perf_counter()
                e2e_ms = (
                    obs.end_to_end_latency_ms
                    if obs.end_to_end_latency_ms is not None
                    else round((end_mono - dispatch_mono) * 1000.0, 4)
                )
                status = "COMPLETED" if obs.succeeded else "FAILED"
                if (
                    config.request_timeout_s is not None
                    and not obs.succeeded
                    and obs.error
                    and "timeout" in obs.error.lower()
                ):
                    status = "TIMEOUT"
                return RequestRecord(
                    request_index=idx,
                    is_warmup=is_warmup,
                    status=status,
                    scheduled_arrival_offset_ms=(
                        round((scheduled_arrival_mono - run_origin_mono) * 1000.0, 4)
                        if scheduled_arrival_mono is not None
                        else None
                    ),
                    dispatch_offset_ms=round((dispatch_mono - run_origin_mono) * 1000.0, 4),
                    completion_offset_ms=round((end_mono - run_origin_mono) * 1000.0, 4),
                    client_queue_delay_ms=queue_delay_ms,
                    server_queue_delay_ms=obs.server_queue_delay_ms,
                    ttft_ms=obs.ttft_ms,
                    tpot_ms=obs.tpot_ms,
                    end_to_end_latency_ms=e2e_ms,
                    input_tokens=obs.input_tokens,
                    output_tokens=obs.output_tokens,
                    error=obs.error,
                )
            except TimeoutError as exc:
                end_mono = time.perf_counter()
                return RequestRecord(
                    request_index=idx,
                    is_warmup=is_warmup,
                    status="TIMEOUT",
                    scheduled_arrival_offset_ms=(
                        round((scheduled_arrival_mono - run_origin_mono) * 1000.0, 4)
                        if scheduled_arrival_mono is not None
                        else None
                    ),
                    dispatch_offset_ms=round((dispatch_mono - run_origin_mono) * 1000.0, 4),
                    completion_offset_ms=round((end_mono - run_origin_mono) * 1000.0, 4),
                    client_queue_delay_ms=queue_delay_ms,
                    error=str(exc) or "request_timeout",
                )
            except Exception as exc:
                end_mono = time.perf_counter()
                return RequestRecord(
                    request_index=idx,
                    is_warmup=is_warmup,
                    status="FAILED",
                    scheduled_arrival_offset_ms=(
                        round((scheduled_arrival_mono - run_origin_mono) * 1000.0, 4)
                        if scheduled_arrival_mono is not None
                        else None
                    ),
                    dispatch_offset_ms=round((dispatch_mono - run_origin_mono) * 1000.0, 4),
                    completion_offset_ms=round((end_mono - run_origin_mono) * 1000.0, 4),
                    client_queue_delay_ms=queue_delay_ms,
                    error=f"{type(exc).__name__}: {exc}",
                )
            finally:
                _exit_in_flight()
                if release_cb is not None:
                    release_cb()

        started_at = datetime.now(UTC)
        self._update_run_status(run_id, BenchmarkStatus.RUNNING, started_at=started_at)

        if self._sampler is not None:
            self._sampler.benchmark_id = run_id
            self._sampler.start()

        timed_out_run = False
        cancelled_run = False
        fatal_error: str | None = None
        run_start_mono = time.perf_counter()
        dispatch_times_mono: list[float] = []
        dispatch_lock = threading.Lock()

        try:
            # 1) Warm-up phase (sequential, always excluded from measured stats).
            for w_idx in range(config.warmup_request_count):
                if cancel.is_set():
                    cancelled_run = True
                    break
                dispatch_mono = time.perf_counter()
                rec = _invoke_request(w_idx, True, run_start_mono, None, dispatch_mono)
                all_records.append(rec)
                self._report_progress(w_idx + 1, config.warmup_request_count, "warmup")

            # Reset measured phase clock after warmup completes.
            run_start_mono = time.perf_counter()
            deadline_mono = (
                run_start_mono + config.max_duration_s if config.max_duration_s else None
            )

            if not cancelled_run:
                if config.execution_mode == ExecutionMode.CLOSED_LOOP:
                    worker_count = min(config.concurrency, cap)
                    next_idx = config.warmup_request_count
                    last_idx = config.warmup_request_count + config.request_count
                    idx_lock = threading.Lock()
                    completed_counter = 0
                    counter_lock = threading.Lock()

                    def _closed_loop_worker() -> None:
                        nonlocal next_idx, timed_out_run, cancelled_run, completed_counter
                        while True:
                            if cancel.is_set():
                                cancelled_run = True
                                return
                            if deadline_mono is not None and time.perf_counter() >= deadline_mono:
                                timed_out_run = True
                                return
                            with idx_lock:
                                if next_idx >= last_idx:
                                    return
                                current_idx = next_idx
                                next_idx += 1
                            dispatch_mono = time.perf_counter()
                            with dispatch_lock:
                                dispatch_times_mono.append(dispatch_mono)
                            rec = _invoke_request(
                                current_idx, False, run_start_mono, None, dispatch_mono
                            )
                            with counter_lock:
                                measured_records.append(rec)
                                completed_counter += 1
                                c = completed_counter
                            self._report_progress(c, config.request_count, "measured")

                    with ThreadPoolExecutor(max_workers=worker_count) as pool:
                        futures = [pool.submit(_closed_loop_worker) for _ in range(worker_count)]
                        for fut in as_completed(futures):
                            fut.result()

                else:
                    # OPEN_LOOP arrival-rate mode (never silently slows arrival generator).
                    assert config.target_arrival_rate_rps is not None
                    arrival_offsets = _generate_inter_arrival_delays(
                        count=config.request_count,
                        rate_rps=config.target_arrival_rate_rps,
                        process=config.arrival_process,
                        rng=rng,
                    )
                    semaphore = threading.Semaphore(cap)
                    records_lock = threading.Lock()
                    futures_list: list[Future[RequestRecord]] = []
                    active_count_lock = threading.Lock()
                    open_active = 0

                    def _release_slot() -> None:
                        nonlocal open_active
                        with active_count_lock:
                            open_active = max(0, open_active - 1)
                        semaphore.release()

                    with ThreadPoolExecutor(max_workers=cap) as pool:
                        for offset_idx, rel_arrival in enumerate(arrival_offsets):
                            req_idx = config.warmup_request_count + offset_idx
                            scheduled_mono = run_start_mono + rel_arrival

                            # Wait until scheduled arrival time, staying responsive to cancel.
                            while True:
                                if cancel.is_set():
                                    cancelled_run = True
                                    break
                                if (
                                    deadline_mono is not None
                                    and time.perf_counter() >= deadline_mono
                                ):
                                    timed_out_run = True
                                    break
                                remaining = scheduled_mono - time.perf_counter()
                                if remaining <= 0:
                                    break
                                cancel.wait(timeout=min(remaining, 0.05))

                            if cancelled_run or timed_out_run:
                                break

                            if config.overload_policy == OverloadPolicy.DROP:
                                acquired = semaphore.acquire(blocking=False)
                                if not acquired:
                                    drop_mono = time.perf_counter()
                                    with records_lock:
                                        measured_records.append(
                                            RequestRecord(
                                                request_index=req_idx,
                                                is_warmup=False,
                                                status="DROPPED",
                                                scheduled_arrival_offset_ms=round(
                                                    (scheduled_mono - run_start_mono) * 1000.0, 4
                                                ),
                                                client_queue_delay_ms=None,
                                                error="dropped_max_in_flight_reached",
                                                completion_offset_ms=round(
                                                    (drop_mono - run_start_mono) * 1000.0, 4
                                                ),
                                            )
                                        )
                                    continue
                            else:
                                # BLOCK policy: wait until slot available, recording local delay.
                                while not semaphore.acquire(blocking=True, timeout=0.05):
                                    if cancel.is_set():
                                        cancelled_run = True
                                        break
                                    if (
                                        deadline_mono is not None
                                        and time.perf_counter() >= deadline_mono
                                    ):
                                        timed_out_run = True
                                        break
                                if cancelled_run or timed_out_run:
                                    break

                            with active_count_lock:
                                open_active += 1
                            dispatch_mono = time.perf_counter()
                            with dispatch_lock:
                                dispatch_times_mono.append(dispatch_mono)
                            futures_list.append(
                                pool.submit(
                                    _invoke_request,
                                    req_idx,
                                    False,
                                    run_start_mono,
                                    scheduled_mono,
                                    dispatch_mono,
                                    _release_slot,
                                )
                            )

                        for done_count, fut in enumerate(as_completed(futures_list), start=1):
                            rec = fut.result()
                            with records_lock:
                                measured_records.append(rec)
                            self._report_progress(done_count, config.request_count, "measured")

        except Exception as exc:
            fatal_error = f"{type(exc).__name__}: {exc}"
            errors.append(fatal_error)
        finally:
            if self._sampler is not None:
                self._sampler.stop()
                sampler_samples = self._sampler.samples
                errors.extend(self._sampler.errors)
                warnings.extend(self._sampler.warnings)

        run_end_mono = time.perf_counter()
        completed_at = datetime.now(UTC)
        duration_s = max(run_end_mono - run_start_mono, 1e-6)

        measured_records.sort(key=lambda r: r.request_index)
        all_records.extend(measured_records)

        completed_count = sum(1 for r in measured_records if r.status == "COMPLETED")
        failed_count = sum(1 for r in measured_records if r.status == "FAILED")
        dropped_count = sum(1 for r in measured_records if r.status == "DROPPED")
        timed_out_count = sum(1 for r in measured_records if r.status == "TIMEOUT")
        cancelled_count = sum(1 for r in measured_records if r.status == "CANCELLED")
        accepted_count = len(measured_records) - dropped_count

        partial_run = cancelled_run or timed_out_run or fatal_error is not None
        if cancelled_run:
            final_status = BenchmarkStatus.CANCELLED
            warnings.append("Benchmark was cancelled; partial measured results recorded.")
        elif fatal_error is not None:
            final_status = BenchmarkStatus.FAILED
        elif timed_out_run:
            final_status = BenchmarkStatus.FAILED
            warnings.append("Benchmark hit max_duration_s timeout; partial results recorded.")
        elif completed_count == 0 and (failed_count > 0 or timed_out_count > 0):
            final_status = BenchmarkStatus.FAILED
        else:
            final_status = BenchmarkStatus.COMPLETED

        # Compute actual dispatch rate separately from target arrival rate.
        actual_dispatch_rate: float | None = None
        if dispatch_times_mono:
            actual_dispatch_rate = round(len(dispatch_times_mono) / duration_s, 6)

        stats = _compute_statistics(
            benchmark_id=run_id,
            provenance=config.provenance,
            duration_s=duration_s,
            measured_records=measured_records,
        )
        warnings.extend(stats.warnings)

        if (
            config.execution_mode == ExecutionMode.OPEN_LOOP
            and config.overload_policy == OverloadPolicy.BLOCK
            and stats.client_queue_delay_ms.max is not None
            and stats.client_queue_delay_ms.max > 5.0
        ):
            warnings.append(
                "BLOCK overload policy introduced local scheduling delay; inspect "
                "actual_dispatch_rate_rps separately from target_arrival_rate_rps."
            )

        if dropped_count > 0:
            warnings.append(
                f"DROP overload policy rejected {dropped_count} arrivals that exceeded "
                "max_in_flight_requests."
            )

        try:
            metric_samples = statistics_to_metric_samples(
                stats,
                source=self._source_name,
                timestamp=completed_at,
                labels={
                    "execution_mode": config.execution_mode.value,
                    "overload_policy": config.overload_policy.value,
                    "cache_control": config.cache_control.value,
                },
            )
            metric_samples.extend(sampler_samples)

            self._update_run_status(
                run_id,
                final_status,
                completed_at=completed_at,
                actual_dispatch_rate_rps=actual_dispatch_rate,
                measured_request_count=len(measured_records),
            )
            if self._db is not None and metric_samples:
                persist_metric_samples(self._db, metric_samples)

        except Exception:
            if self._db is not None:
                self._db.rollback()
                try:
                    self._update_run_status(
                        run_id,
                        BenchmarkStatus.FAILED,
                        completed_at=datetime.now(UTC),
                        actual_dispatch_rate_rps=actual_dispatch_rate,
                        measured_request_count=len(measured_records),
                    )
                except Exception:
                    self._db.rollback()
            raise

        return BenchmarkRunResult(
            benchmark_id=run_id,
            status=final_status,
            execution_mode=config.execution_mode,
            arrival_process=(
                config.arrival_process if config.execution_mode == ExecutionMode.OPEN_LOOP else None
            ),
            overload_policy=config.overload_policy,
            cache_control=config.cache_control,
            provenance=config.provenance,
            started_at=started_at,
            completed_at=completed_at,
            duration_s=round(duration_s, 6),
            target_arrival_rate_rps=config.target_arrival_rate_rps,
            actual_dispatch_rate_rps=actual_dispatch_rate,
            accepted_request_rate_rps=stats.accepted_requests_per_sec,
            completed_request_rate_rps=stats.requests_per_sec,
            configured_concurrency=config.concurrency,
            max_in_flight_requests=cap,
            peak_in_flight_requests=peak_in_flight,
            warmup_request_count=config.warmup_request_count,
            scheduled_request_count=len(measured_records),
            accepted_request_count=accepted_count,
            completed_request_count=completed_count,
            failed_request_count=failed_count,
            dropped_request_count=dropped_count,
            timed_out_request_count=timed_out_count,
            cancelled_request_count=cancelled_count,
            partial_run=partial_run,
            requests=all_records,
            statistics=stats,
            samples=metric_samples,
            errors=errors,
            warnings=warnings,
        )
