"""Abstract WorkloadAdapter interface."""

from abc import ABC, abstractmethod

from app.measurement.contracts import WorkloadConfig, WorkloadExecutionResult


class WorkloadAdapter(ABC):
    """Contract implemented by all supported MVP adapters."""

    adapter_name: str

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if the adapter target is reachable and healthy."""

    @abstractmethod
    def readiness_check(self) -> bool:
        """Return True if the adapter target is ready to serve requests."""

    @abstractmethod
    def execute(self, config: WorkloadConfig) -> WorkloadExecutionResult:
        """Execute a workload and return factual timing and metric observations."""

    def close(self) -> None:  # noqa: B027
        """Release any held client resources (optional override for network adapters)."""
