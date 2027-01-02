"""Prometheus text-exposition parser and dynamic vLLM metric mapping.

Never assumes metric names are identical across vLLM versions: raw metric names,
labels, values, and scrape timestamps are always preserved prior to mapping.
"""

import math
import re
from collections.abc import Sequence
from datetime import datetime

from app.core.enums import ProvenanceTag
from app.data.schemas import MetricSampleCreate
from app.measurement.contracts import RawPrometheusMetric

_HELP_RE = re.compile(r"^#\s+HELP\s+([A-Za-z_:][A-Za-z0-9_:]*)\s+(.*)$")
_TYPE_RE = re.compile(r"^#\s+TYPE\s+([A-Za-z_:][A-Za-z0-9_:]*)\s+([A-Za-z_]+)\s*$")
_SAMPLE_RE = re.compile(
    r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{([^}]*)\})?\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?Inf|NaN)"
    r"(?:\s+(\d+))?\s*$"
)
_LABEL_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:\\.|[^"\\])*)"')

# Ordered suffix/pattern rules mapping version-varying vLLM Prometheus names to canonical names.
# Matched dynamically against whatever the server exposes; unknown names are still persisted raw.
_VLLM_CANONICAL_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(r"kv_cache_usage_perc$|gpu_cache_usage_perc$"),
        "vllm_kv_cache_usage_ratio",
        "ratio",
    ),
    (re.compile(r"num_requests_running$"), "vllm_requests_running", "requests"),
    (re.compile(r"num_requests_waiting$"), "vllm_requests_waiting", "requests"),
    (
        re.compile(r"num_requests_waiting_by_reason$"),
        "vllm_requests_waiting_by_reason",
        "requests",
    ),
    (re.compile(r"num_requests_swapped$"), "vllm_requests_swapped", "requests"),
    (re.compile(r"num_preemptions(?:_total)?$"), "vllm_preemptions_total", "count"),
    (re.compile(r"request_success_total$"), "vllm_request_success_total", "requests"),
    (re.compile(r"request_failure_total$"), "vllm_request_failure_total", "requests"),
    (
        re.compile(r"request_queue_time_seconds_(sum|count|bucket)$"),
        "vllm_request_queue_time_seconds",
        "seconds",
    ),
    (
        re.compile(r"request_prefill_time_seconds_(sum|count|bucket)$"),
        "vllm_request_prefill_time_seconds",
        "seconds",
    ),
    (
        re.compile(r"request_decode_time_seconds_(sum|count|bucket)$"),
        "vllm_request_decode_time_seconds",
        "seconds",
    ),
    (
        re.compile(r"time_to_first_token_seconds_(sum|count|bucket)$"),
        "vllm_ttft_seconds",
        "seconds",
    ),
    (
        re.compile(r"(?:request_)?time_per_output_token_seconds_(sum|count|bucket)$"),
        "vllm_tpot_seconds",
        "seconds",
    ),
    (
        re.compile(r"inter_token_latency_seconds_(sum|count|bucket)$"),
        "vllm_itl_seconds",
        "seconds",
    ),
    (re.compile(r"e2e_request_latency_seconds_(sum|count|bucket)$"), "vllm_e2e_seconds", "seconds"),
    (re.compile(r"cache_config_info$"), "vllm_cache_config_info", "info"),
    (re.compile(r"prompt_tokens_total$"), "vllm_prompt_tokens_total", "tokens"),
    (re.compile(r"generation_tokens_total$"), "vllm_generation_tokens_total", "tokens"),
    (
        re.compile(r"prefix_cache_(?:hits|queries)(?:_total)?$"),
        "vllm_prefix_cache_metric",
        "count",
    ),
)


def _unescape_label_value(raw_val: str) -> str:
    return raw_val.replace(r"\\", "\\").replace(r"\"", '"').replace(r"\n", "\n")


def _parse_labels(label_block: str | None) -> dict[str, str]:
    if not label_block:
        return {}
    return {
        match.group(1): _unescape_label_value(match.group(2))
        for match in _LABEL_RE.finditer(label_block)
    }


def parse_prometheus_text(text: str, timestamp: datetime) -> list[RawPrometheusMetric]:
    """Parse Prometheus text exposition format into raw samples without dropping unknown metrics."""
    help_by_name: dict[str, str] = {}
    type_by_name: dict[str, str] = {}
    samples: list[RawPrometheusMetric] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        help_match = _HELP_RE.match(line)
        if help_match:
            help_by_name[help_match.group(1)] = help_match.group(2).strip()
            continue

        type_match = _TYPE_RE.match(line)
        if type_match:
            type_by_name[type_match.group(1)] = type_match.group(2).strip()
            continue

        if line.startswith("#"):
            continue

        sample_match = _SAMPLE_RE.match(line)
        if not sample_match:
            continue

        name = sample_match.group(1)
        labels = _parse_labels(sample_match.group(2))
        value_str = sample_match.group(3)
        try:
            value = float(value_str)
        except ValueError:
            continue

        if not math.isfinite(value):
            continue

        # Base family name for TYPE/HELP lookup (strip histogram/summary suffixes if needed).
        base_name = re.sub(r"_(bucket|sum|count)$", "", name)
        samples.append(
            RawPrometheusMetric(
                raw_metric_name=name,
                value=value,
                labels=labels,
                timestamp=timestamp,
                metric_type=type_by_name.get(name) or type_by_name.get(base_name),
                help_text=help_by_name.get(name) or help_by_name.get(base_name),
            )
        )

    return samples


def _match_canonical_rule(raw_name: str) -> tuple[str, str] | None:
    for pattern, canonical_base, unit in _VLLM_CANONICAL_RULES:
        match = pattern.search(raw_name)
        if match:
            suffix = match.group(1) if match.lastindex else None
            if suffix:
                # Prometheus histogram _sum carries the base measurement unit;
                # _count and cumulative _bucket entries are always observation counts.
                suffix_unit = "count" if suffix in {"count", "bucket"} else unit
                return f"{canonical_base}_{suffix}", suffix_unit
            return canonical_base, unit
    return None


def map_vllm_metrics(
    *,
    benchmark_id: str,
    raw_metrics: Sequence[RawPrometheusMetric],
    source: str = "vllm_metrics",
    provenance: ProvenanceTag = ProvenanceTag.MEASURED,
    vllm_version: str | None = None,
) -> tuple[list[MetricSampleCreate], dict[str, str]]:
    """Build MetricSampleCreate records preserving raw metric names and dynamic mapping.

    Every scraped metric is preserved (including unknown metrics) with ``raw_metric_name``
    set to the exact Prometheus identifier exposed by the server. Known patterns receive
    a canonical ``metric_name``; unknown metrics are stored under ``vllm_raw.<raw_name>``.

    Returns ``(samples, discovered_mapping)`` mapping raw name -> canonical name.
    """
    samples: list[MetricSampleCreate] = []
    discovered_mapping: dict[str, str] = {}

    for raw in raw_metrics:
        labels: dict[str, str | None] = dict(raw.labels)
        if vllm_version:
            labels["_vllm_version"] = vllm_version
        if raw.metric_type:
            labels["_metric_type"] = raw.metric_type

        matched = _match_canonical_rule(raw.raw_metric_name)
        if matched is not None:
            canonical_name, unit = matched
        else:
            canonical_name = f"vllm_raw.{raw.raw_metric_name}"
            unit = "raw"

        discovered_mapping[raw.raw_metric_name] = canonical_name
        samples.append(
            MetricSampleCreate(
                benchmark_id=benchmark_id,
                metric_name=canonical_name,
                value=raw.value,
                unit=unit,
                timestamp=raw.timestamp,
                source=source,
                provenance=provenance,
                labels_json=labels or None,
                raw_metric_name=raw.raw_metric_name,
            )
        )

    return samples, discovered_mapping
