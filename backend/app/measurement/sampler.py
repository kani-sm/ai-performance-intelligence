"""Background telemetry sampler polling GPU, CPU, RAM, and vLLM /metrics."""

import threading
from datetime import UTC, datetime

from app.core.enums import ProvenanceTag
from app.data.schemas import MetricSampleCreate
from app.measurement.adapters.vllm import VLLMAdapter
from app.measurement.hardware_discovery import HardwareDiscoveryCollector


class TelemetrySampler:
    """Concurrent background sampler tying all observations to a single ``benchmark_id``."""

    def __init__(
        self,
        *,
        benchmark_id: str,
        sampling_interval_s: float = 0.5,
        hardware_collector: HardwareDiscoveryCollector | None = None,
        vllm_adapter: VLLMAdapter | None = None,
        attach_gpu_telemetry: bool = False,
        vllm_version: str | None = None,
    ) -> None:
        if sampling_interval_s <= 0:
            raise ValueError("sampling_interval_s must be positive")
        self.benchmark_id = benchmark_id
        self.sampling_interval_s = sampling_interval_s
        self._hardware_collector = hardware_collector
        self._vllm_adapter = vllm_adapter
        self._attach_gpu_telemetry = attach_gpu_telemetry
        self._vllm_version = vllm_version

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._samples: list[MetricSampleCreate] = []
        self._errors: list[str] = []
        self._warnings: list[str] = []
        self._sample_ticks = 0

    @property
    def samples(self) -> list[MetricSampleCreate]:
        with self._lock:
            return list(self._samples)

    @property
    def errors(self) -> list[str]:
        with self._lock:
            return list(self._errors)

    @property
    def warnings(self) -> list[str]:
        with self._lock:
            return list(self._warnings)

    @property
    def sample_ticks(self) -> int:
        with self._lock:
            return self._sample_ticks

    def sample_once(self) -> list[MetricSampleCreate]:
        """Collect one snapshot across configured hardware and vLLM sources."""
        tick_samples: list[MetricSampleCreate] = []
        tick_errors: list[str] = []
        tick_warnings: list[str] = []

        if self._hardware_collector is not None:
            try:
                hw_result = self._hardware_collector.discover(
                    benchmark_id=self.benchmark_id,
                    attach_gpu_telemetry=self._attach_gpu_telemetry,
                )
                tick_samples.extend(hw_result.samples)
                tick_errors.extend(hw_result.errors)
                tick_warnings.extend(hw_result.warnings)
            except Exception as exc:
                msg = f"hardware_sampler_error: {type(exc).__name__}"
                tick_errors.append(msg)
                tick_samples.append(
                    MetricSampleCreate(
                        benchmark_id=self.benchmark_id,
                        metric_name="gpu_sm_utilization_pct",
                        value=None,
                        unit="%",
                        timestamp=datetime.now(UTC),
                        source="hardware_sampler",
                        provenance=ProvenanceTag.UNAVAILABLE,
                        labels_json={"error": type(exc).__name__},
                    )
                )

        if self._vllm_adapter is not None:
            try:
                vllm_samples, _, vllm_errors = self._vllm_adapter.scrape_metrics(
                    self.benchmark_id, vllm_version=self._vllm_version
                )
                tick_samples.extend(vllm_samples)
                tick_errors.extend(vllm_errors)
            except Exception as exc:
                tick_errors.append(f"vllm_metrics_sampler_error: {type(exc).__name__}")

        with self._lock:
            self._samples.extend(tick_samples)
            self._errors.extend(tick_errors)
            # Deduplicate warnings while preserving order.
            for warning in tick_warnings:
                if warning not in self._warnings:
                    self._warnings.append(warning)
            self._sample_ticks += 1

        return tick_samples

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self.sample_once()
            self._stop_event.wait(self.sampling_interval_s)

    def start(self) -> None:
        """Start background sampling thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"telemetry-sampler-{self.benchmark_id[:8]}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        """Signal background thread to stop and wait for clean exit."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None

    def __enter__(self) -> "TelemetrySampler":
        self.start()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.stop()
