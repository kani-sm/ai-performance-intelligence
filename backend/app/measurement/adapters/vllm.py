"""Native vLLM adapter extending OpenAICompatibleAdapter with /version and /metrics."""

from datetime import UTC, datetime
from typing import Any

import httpx

from app.core.enums import ProvenanceTag
from app.data.schemas import MetricSampleCreate
from app.measurement.adapters.openai_compatible import OpenAICompatibleAdapter
from app.measurement.contracts import ServerVersionInfo, WorkloadConfig, WorkloadExecutionResult
from app.measurement.prometheus import map_vllm_metrics, parse_prometheus_text


class VLLMAdapter(OpenAICompatibleAdapter):
    """Native vLLM adapter capturing exact version and raw Prometheus ``/metrics``."""

    adapter_name = "vllm"

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(base_url=base_url, api_key=api_key, timeout_s=timeout_s, client=client)
        self.discovered_metric_map: dict[str, str] = {}
        self.last_version_info: ServerVersionInfo | None = None

    def _simple_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    def health_check(self) -> bool:
        try:
            response = self._client.get(f"{self.base_url}/health", headers=self._simple_headers())
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    def readiness_check(self) -> bool:
        if not self.health_check():
            return False
        try:
            response = self._client.get(
                f"{self.base_url}/v1/models", headers=self._simple_headers()
            )
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    def fetch_version(self) -> ServerVersionInfo:
        """Query vLLM ``/version`` and record exact server version."""
        try:
            response = self._client.get(f"{self.base_url}/version", headers=self._simple_headers())
            if response.status_code != 200:
                info = ServerVersionInfo(
                    provenance=ProvenanceTag.UNAVAILABLE,
                    error=f"HTTP {response.status_code}",
                )
                self.last_version_info = info
                return info
            payload: Any = response.json()
            version = payload.get("version") if isinstance(payload, dict) else None
            info = ServerVersionInfo(
                version=str(version) if version is not None else None,
                raw_payload=payload if isinstance(payload, dict) else None,
                provenance=ProvenanceTag.MEASURED if version else ProvenanceTag.UNAVAILABLE,
            )
            self.last_version_info = info
            return info
        except (httpx.HTTPError, ValueError) as exc:
            info = ServerVersionInfo(
                provenance=ProvenanceTag.UNAVAILABLE,
                error=type(exc).__name__,
            )
            self.last_version_info = info
            return info

    def scrape_metrics(
        self,
        benchmark_id: str,
        *,
        vllm_version: str | None = None,
    ) -> tuple[list[MetricSampleCreate], dict[str, str], list[str]]:
        """Scrape vLLM ``/metrics`` preserving raw metric names, labels, and timestamps.

        Returns ``(samples, discovered_mapping, errors)``.
        """
        scraped_at = datetime.now(UTC)
        try:
            response = self._client.get(f"{self.base_url}/metrics", headers=self._simple_headers())
            if response.status_code != 200:
                return [], {}, [f"vLLM /metrics returned HTTP {response.status_code}"]
            raw_metrics = parse_prometheus_text(response.text, timestamp=scraped_at)
        except httpx.HTTPError as exc:
            return [], {}, [f"vLLM /metrics scrape failed: {type(exc).__name__}"]

        version = vllm_version or (
            self.last_version_info.version if self.last_version_info else None
        )
        samples, discovered_map = map_vllm_metrics(
            benchmark_id=benchmark_id,
            raw_metrics=raw_metrics,
            source="vllm_metrics",
            provenance=ProvenanceTag.MEASURED,
            vllm_version=version,
        )
        self.discovered_metric_map.update(discovered_map)
        return samples, discovered_map, []

    def execute(self, config: WorkloadConfig) -> WorkloadExecutionResult:
        version_info = self.fetch_version()
        pre_samples, _, pre_errors = self.scrape_metrics(
            config.benchmark_id, vllm_version=version_info.version
        )
        result = super().execute(config)
        post_samples, _, post_errors = self.scrape_metrics(
            config.benchmark_id, vllm_version=version_info.version
        )
        result.adapter_name = self.adapter_name
        result.samples.extend(pre_samples)
        result.samples.extend(post_samples)
        result.errors.extend(pre_errors)
        result.errors.extend(post_errors)
        if version_info.error:
            result.warnings.append(f"vLLM /version unavailable: {version_info.error}")
        return result
