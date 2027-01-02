"""Inference Validator: strictly read-only vLLM service readiness & co-location validator.

Follows AGENTS.md Sections 6, 7, and 8:
- Never starts, restarts, stops, or reconfigures any inference server.
- Never downloads models, allocates GPU memory, or submits completion requests.
- Uses narrowly scoped read-only GET probes (/health, /version, /v1/models, /metrics) with
  strict timeouts and explicit endpoint validation + credential redaction.
- Reuses AIPI co-location semantics: loopback alone NEVER proves GPU/process co-location.
"""

from __future__ import annotations

import shlex
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx

from validation_agent.orchestrator.contracts import (
    EvidenceKind,
    ProvenanceTag,
    StageResult,
    ValidationStageId,
    ValidationStatus,
)
from validation_agent.orchestrator.safety import redact_secrets
from validation_agent.validators.base import ValidatorContext

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_ALLOWED_SCHEMES = frozenset({"http", "https"})
_SAFE_ENV_KEYS = frozenset(
    {
        "VLLM_HOST",
        "VLLM_PORT",
        "MODEL_NAME",
        "WEIGHT_DTYPE",
        "KV_CACHE_DTYPE",
        "MAX_MODEL_LEN",
        "TENSOR_PARALLEL_SIZE",
        "GPU_MEMORY_UTILIZATION",
    }
)


def is_loopback_url(url: str) -> bool:
    """Return True if ``url`` targets a loopback host."""
    host = (urlparse(url).hostname or "").lower()
    return host in _LOOPBACK_HOSTS


def validate_and_sanitize_endpoint_url(url: str) -> tuple[str | None, str | None, bool]:
    """Validate an inference endpoint URL and strip any embedded credentials.

    Returns ``(sanitized_url, error_message, had_embedded_credentials)``.
    """
    raw = url.strip()
    if not raw:
        return None, "Endpoint URL is empty.", False
    if any(ch in raw for ch in ("\r", "\n", "\x00", " ")):
        return (
            None,
            "Endpoint URL contains forbidden whitespace or control characters.",
            False,
        )

    parsed = urlparse(raw)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        return (
            None,
            f"Unsupported endpoint scheme {parsed.scheme!r}; use http or https.",
            False,
        )
    if not parsed.hostname:
        return None, "Endpoint URL is missing a valid hostname.", False
    try:
        port = parsed.port
    except ValueError:
        return None, "Endpoint URL has an invalid port.", False

    had_creds = bool(parsed.username or parsed.password)
    netloc = parsed.hostname if port is None else f"{parsed.hostname}:{port}"
    sanitized = urlunparse(
        (parsed.scheme.lower(), netloc, parsed.path.rstrip("/"), "", "", "")
    ).rstrip("/")
    return sanitized, None, had_creds


def parse_vllm_version_tuple(version_str: str | None) -> tuple[int, int, int] | None:
    """Parse ``major.minor.patch`` prefix from a vLLM version string."""
    if not version_str:
        return None
    clean = version_str.strip().split("+")[0].split("-")[0]
    parts = clean.split(".")
    if len(parts) < 2:
        return None
    try:
        major = int(parts[0])
        minor = int(parts[1])
        patch = int(parts[2]) if len(parts) > 2 else 0
        return major, minor, patch
    except ValueError:
        return None


def discover_project_inference_config(target_project_root: Path) -> dict[str, Any]:
    """Read non-secret vLLM endpoint/runtime config from existing AIPI deployment files."""
    gpu_dir = target_project_root / "deployment" / "gpu"
    config: dict[str, Any] = {
        "detected_endpoint_url": None,
        "configured_model_name": None,
        "runtime_config": {
            "dtype": None,
            "max_model_len": None,
            "tensor_parallel_size": None,
            "kv_cache_dtype": None,
            "gpu_memory_utilization": None,
        },
        "pid_file_pid": None,
        "sources": [],
    }

    env_file = gpu_dir / ".env.gpu"
    if env_file.is_file():
        env_vals: dict[str, str] = {}
        for line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, val = stripped.split("=", 1)
            key = key.strip()
            if key not in _SAFE_ENV_KEYS:
                continue
            env_vals[key] = val.strip().strip('"').strip("'")
        if env_vals:
            config["sources"].append("deployment/gpu/.env.gpu")
            host = env_vals.get("VLLM_HOST")
            port = env_vals.get("VLLM_PORT")
            if host and port:
                config["detected_endpoint_url"] = f"http://{host}:{port}"
            config["configured_model_name"] = env_vals.get("MODEL_NAME")
            rc = config["runtime_config"]
            rc["dtype"] = env_vals.get("WEIGHT_DTYPE")
            rc["kv_cache_dtype"] = env_vals.get("KV_CACHE_DTYPE")
            rc["max_model_len"] = _to_int(env_vals.get("MAX_MODEL_LEN"))
            rc["tensor_parallel_size"] = _to_int(env_vals.get("TENSOR_PARALLEL_SIZE"))
            rc["gpu_memory_utilization"] = _to_float(
                env_vals.get("GPU_MEMORY_UTILIZATION")
            )

    cmd_file = gpu_dir / "artifacts" / "last_vllm_launch_command.txt"
    if cmd_file.is_file():
        raw_cmd, _ = redact_secrets(
            cmd_file.read_text(encoding="utf-8", errors="replace").strip()
        )
        if raw_cmd:
            config["sources"].append(
                "deployment/gpu/artifacts/last_vllm_launch_command.txt"
            )
            flags = _parse_launch_flags(raw_cmd)
            rc = config["runtime_config"]
            if flags.get("dtype"):
                rc["dtype"] = flags["dtype"]
            if flags.get("kv-cache-dtype"):
                rc["kv_cache_dtype"] = flags["kv-cache-dtype"]
            if flags.get("max-model-len") is not None:
                rc["max_model_len"] = _to_int(flags["max-model-len"])
            if flags.get("tensor-parallel-size") is not None:
                rc["tensor_parallel_size"] = _to_int(flags["tensor-parallel-size"])
            if flags.get("gpu-memory-utilization") is not None:
                rc["gpu_memory_utilization"] = _to_float(
                    flags["gpu-memory-utilization"]
                )
            if flags.get("model") and not config["configured_model_name"]:
                config["configured_model_name"] = flags["model"]
            if (
                flags.get("host")
                and flags.get("port")
                and not config["detected_endpoint_url"]
            ):
                config["detected_endpoint_url"] = (
                    f"http://{flags['host']}:{flags['port']}"
                )

    pid_file = gpu_dir / ".vllm.pid"
    if pid_file.is_file():
        pid_val = _to_int(
            pid_file.read_text(encoding="utf-8", errors="replace").strip()
        )
        if pid_val is not None:
            config["pid_file_pid"] = pid_val
            config["sources"].append("deployment/gpu/.vllm.pid")

    return config


def _to_int(val: str | None) -> int | None:
    if val is None:
        return None
    try:
        return int(val)
    except ValueError:
        return None


def _to_float(val: str | None) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _parse_launch_flags(cmd_text: str) -> dict[str, str]:
    try:
        tokens = shlex.split(cmd_text)
    except ValueError:
        return {}
    wanted = {
        "model",
        "host",
        "port",
        "dtype",
        "kv-cache-dtype",
        "max-model-len",
        "tensor-parallel-size",
        "gpu-memory-utilization",
    }
    parsed: dict[str, str] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            body = tok[2:]
            if "=" in body:
                k, v = body.split("=", 1)
                if k in wanted:
                    parsed[k] = v
            elif body in wanted and i + 1 < len(tokens):
                parsed[body] = tokens[i + 1]
                i += 1
        i += 1
    return parsed


def evaluate_colocation_status(
    *,
    endpoint_url: str,
    confirm_colocation: bool,
    gpu_uuid: str | None,
    managed_vllm_pids: list[int] | None,
    gpu_process_pids: list[int] | None,
) -> dict[str, Any]:
    """Fail-closed GPU-to-vLLM co-location check enforcing AGENTS.md Section 6."""
    loopback = is_loopback_url(endpoint_url)
    warnings: list[str] = []
    if loopback:
        warnings.append(
            "Endpoint uses loopback address (localhost/127.0.0.1); loopback does not prove "
            "co-location because SSH tunnels or proxies can mask remote GPU servers."
        )

    managed_set = set(managed_vllm_pids or [])
    gpu_pids = set(gpu_process_pids or [])
    matched_pids = sorted(managed_set & gpu_pids)

    if not confirm_colocation:
        return {
            "association_status": "UNAVAILABLE",
            "attach_gpu_telemetry": False,
            "is_loopback_url": loopback,
            "confirm_colocation": False,
            "gpu_uuid": None,
            "matched_gpu_pids": [],
            "provenance": ProvenanceTag.UNAVAILABLE.value,
            "warnings": [
                *warnings,
                "Explicit co-location confirmation not provided; GPU telemetry attachment blocked.",
            ],
        }

    if not gpu_uuid:
        return {
            "association_status": "UNAVAILABLE",
            "attach_gpu_telemetry": False,
            "is_loopback_url": loopback,
            "confirm_colocation": True,
            "gpu_uuid": None,
            "matched_gpu_pids": [],
            "provenance": ProvenanceTag.UNAVAILABLE.value,
            "warnings": [
                *warnings,
                "No GPU UUID discovered; co-location marked UNAVAILABLE.",
            ],
        }

    if not matched_pids:
        return {
            "association_status": "UNAVAILABLE",
            "attach_gpu_telemetry": False,
            "is_loopback_url": loopback,
            "confirm_colocation": True,
            "gpu_uuid": gpu_uuid,
            "matched_gpu_pids": [],
            "provenance": ProvenanceTag.UNAVAILABLE.value,
            "warnings": [
                *warnings,
                (
                    "No supplied vLLM PID matched NVML GPU compute processes; "
                    "co-location marked UNAVAILABLE."
                ),
            ],
        }

    return {
        "association_status": "VERIFIED",
        "attach_gpu_telemetry": True,
        "is_loopback_url": loopback,
        "confirm_colocation": True,
        "gpu_uuid": gpu_uuid,
        "matched_gpu_pids": matched_pids,
        "provenance": ProvenanceTag.MEASURED.value,
        "warnings": warnings,
    }


def _default_readonly_http_probe(
    endpoint_url: str,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Narrowly scoped, strictly read-only GET probe (no completions, no token generation)."""
    url = endpoint_url.rstrip("/")
    result: dict[str, Any] = {
        "reachable": False,
        "timed_out": False,
        "health": {"ok": False, "http_status": None},
        "version": {
            "ok": False,
            "version": None,
            "provenance": ProvenanceTag.UNAVAILABLE.value,
        },
        "models": {"ok": False, "model_ids": [], "max_model_len": None},
        "metrics": {"ok": False, "sample_line_count": 0},
        "errors": [],
    }
    try:
        with httpx.Client(timeout=timeout_s) as client:
            # 1. GET /health
            try:
                r = client.get(f"{url}/health")
                result["reachable"] = True
                result["health"] = {
                    "ok": r.status_code == 200,
                    "http_status": r.status_code,
                }
                if r.status_code != 200:
                    result["errors"].append(f"health_http_{r.status_code}")
            except httpx.TimeoutException:
                result["timed_out"] = True
                result["errors"].append("health_timeout")
                return result
            except httpx.ConnectError:
                result["errors"].append("service_unreachable")
                return result
            except httpx.HTTPError as exc:
                result["errors"].append(f"health_error:{type(exc).__name__}")
                return result

            # 2. GET /version
            try:
                r = client.get(f"{url}/version")
                if r.status_code == 200:
                    payload = r.json()
                    ver = payload.get("version") if isinstance(payload, dict) else None
                    result["version"] = {
                        "ok": ver is not None,
                        "version": str(ver) if ver is not None else None,
                        "provenance": (
                            ProvenanceTag.MEASURED.value
                            if ver is not None
                            else ProvenanceTag.UNAVAILABLE.value
                        ),
                    }
                else:
                    result["errors"].append(f"version_http_{r.status_code}")
            except (httpx.HTTPError, ValueError) as exc:
                result["errors"].append(f"version_error:{type(exc).__name__}")

            # 3. GET /v1/models
            try:
                r = client.get(f"{url}/v1/models")
                if r.status_code == 200:
                    payload = r.json()
                    data = payload.get("data") if isinstance(payload, dict) else None
                    if not isinstance(data, list):
                        result["errors"].append("models_malformed_response")
                    else:
                        model_ids = [
                            str(item["id"])
                            for item in data
                            if isinstance(item, dict) and item.get("id")
                        ]
                        max_len = next(
                            (
                                int(item["max_model_len"])
                                for item in data
                                if isinstance(item, dict)
                                and isinstance(item.get("max_model_len"), int)
                            ),
                            None,
                        )
                        result["models"] = {
                            "ok": len(model_ids) > 0,
                            "model_ids": model_ids,
                            "max_model_len": max_len,
                        }
                else:
                    result["errors"].append(f"models_http_{r.status_code}")
            except (httpx.HTTPError, ValueError) as exc:
                result["errors"].append(f"models_error:{type(exc).__name__}")

            # 4. GET /metrics (read-only scrapeability check)
            try:
                r = client.get(f"{url}/metrics")
                lines = [
                    ln.strip()
                    for ln in r.text.splitlines()
                    if ln.strip() and not ln.strip().startswith("#")
                ]
                result["metrics"] = {
                    "ok": r.status_code == 200 and len(lines) > 0,
                    "http_status": r.status_code,
                    "sample_line_count": len(lines),
                }
            except httpx.HTTPError as exc:
                result["errors"].append(f"metrics_error:{type(exc).__name__}")
    except Exception as exc:  # noqa: BLE001
        result["errors"].append(f"probe_error:{type(exc).__name__}")

    return result


ReadOnlyEndpointProbeFn = Callable[[str, float], dict[str, Any]]


def _make_check(
    *,
    check_id: str,
    status: ValidationStatus,
    provenance: ProvenanceTag,
    duration_s: float,
    summary: str,
    details: dict[str, Any],
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "status": status.value,
        "provenance": provenance.value,
        "timestamp": datetime.now(UTC).isoformat(),
        "duration_s": round(max(0.0, duration_s), 4),
        "summary": summary,
        "details": details,
    }


class InferenceValidator:
    """Strictly read-only validator for an already-running inference service."""

    stage_id = ValidationStageId.INFERENCE

    def __init__(
        self,
        *,
        endpoint_url: str | None = None,
        model_name: str | None = None,
        confirm_colocation: bool = False,
        gpu_uuid: str | None = None,
        managed_vllm_pids: list[int] | None = None,
        gpu_process_pids: list[int] | None = None,
        http_timeout_s: float = 5.0,
        endpoint_probe: ReadOnlyEndpointProbeFn | None = None,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.model_name = model_name
        self.confirm_colocation = confirm_colocation
        self.gpu_uuid = gpu_uuid
        self.managed_vllm_pids = managed_vllm_pids
        self.gpu_process_pids = gpu_process_pids
        self.http_timeout_s = http_timeout_s
        self._endpoint_probe = endpoint_probe or _default_readonly_http_probe

    def run(self, context: ValidatorContext) -> StageResult:
        """Inspect a running inference endpoint read-only; never launch or reconfigure servers."""
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()
        errors: list[str] = []
        warnings: list[str] = []
        evidence_ids: list[str] = []
        checks: list[dict[str, Any]] = []

        # 1. Discover any read-only project config if endpoint/model not explicitly supplied.
        discovered_cfg = discover_project_inference_config(context.target_project_root)
        raw_endpoint = self.endpoint_url or discovered_cfg["detected_endpoint_url"]
        expected_model = self.model_name or discovered_cfg["configured_model_name"]
        effective_pids = (
            list(self.managed_vllm_pids)
            if self.managed_vllm_pids is not None
            else (
                [discovered_cfg["pid_file_pid"]]
                if discovered_cfg["pid_file_pid"] is not None
                else []
            )
        )

        # Graceful skip when no endpoint is configured or discoverable.
        if not raw_endpoint:
            skip_status = (
                ValidationStatus.SKIPPED_NO_GPU
                if not context.profile.require_gpu
                else ValidationStatus.SKIPPED
            )
            payload = {
                "service_running": False,
                "endpoint_configured": False,
                "provenance": ProvenanceTag.UNAVAILABLE.value,
                "reason": "no_inference_endpoint_configured_or_detected",
                "checks": [
                    _make_check(
                        check_id="inference.endpoint_validation",
                        status=skip_status,
                        provenance=ProvenanceTag.UNAVAILABLE,
                        duration_s=0.0,
                        summary="No inference endpoint configured; no server was started.",
                        details={"sources_checked": discovered_cfg["sources"]},
                    )
                ],
            }
            ev = context.evidence_collector.collect_json(
                stage_id=self.stage_id,
                kind=EvidenceKind.JSON_ARTIFACT,
                relative_path="inference/inference_validation.json",
                payload=payload,
                provenance=ProvenanceTag.UNAVAILABLE,
                evidence_id="inference-validation-summary",
            )
            evidence_ids.append(ev.evidence_id)
            completed_at = datetime.now(UTC)
            return StageResult(
                stage_id=self.stage_id,
                status=skip_status,
                provenance=ProvenanceTag.UNAVAILABLE,
                started_at=started_at,
                completed_at=completed_at,
                duration_s=round(time.perf_counter() - t0, 4),
                summary=(
                    "No running inference service configured; inference validation skipped "
                    "(no server launched)."
                ),
                evidence_ids=evidence_ids,
                warnings=["No inference endpoint URL configured or detected."],
                details=payload,
            )

        # 2. Validate and sanitize endpoint URL (strip & warn on embedded credentials).
        sanitized_url, url_err, had_creds = validate_and_sanitize_endpoint_url(
            raw_endpoint
        )
        if had_creds:
            warnings.append(
                "Embedded credentials were detected in endpoint URL and stripped before logging."
            )
        if url_err or sanitized_url is None:
            checks.append(
                _make_check(
                    check_id="inference.endpoint_validation",
                    status=ValidationStatus.BLOCKED,
                    provenance=ProvenanceTag.UNAVAILABLE,
                    duration_s=0.0,
                    summary=f"Endpoint URL rejected: {url_err}",
                    details={"error": url_err},
                )
            )
            payload = {
                "service_running": False,
                "endpoint_configured": True,
                "endpoint_valid": False,
                "error": url_err,
                "checks": checks,
            }
            ev = context.evidence_collector.collect_json(
                stage_id=self.stage_id,
                kind=EvidenceKind.JSON_ARTIFACT,
                relative_path="inference/inference_validation.json",
                payload=payload,
                provenance=ProvenanceTag.UNAVAILABLE,
                evidence_id="inference-validation-summary",
            )
            evidence_ids.append(ev.evidence_id)
            completed_at = datetime.now(UTC)
            return StageResult(
                stage_id=self.stage_id,
                status=ValidationStatus.BLOCKED,
                provenance=ProvenanceTag.UNAVAILABLE,
                started_at=started_at,
                completed_at=completed_at,
                duration_s=round(time.perf_counter() - t0, 4),
                summary=f"Inference validation blocked: {url_err}",
                evidence_ids=evidence_ids,
                warnings=warnings,
                errors=[url_err or "invalid_endpoint_url"],
                details=payload,
            )

        checks.append(
            _make_check(
                check_id="inference.endpoint_validation",
                status=ValidationStatus.PASSED,
                provenance=ProvenanceTag.MEASURED,
                duration_s=0.0,
                summary=f"Validated read-only endpoint {sanitized_url}.",
                details={
                    "endpoint_url": sanitized_url,
                    "embedded_credentials_redacted": had_creds,
                },
            )
        )

        # 3. Read-only HTTP health/version/models/metrics probe.
        t_probe = time.perf_counter()
        probe = self._endpoint_probe(sanitized_url, self.http_timeout_s)
        probe_dur = time.perf_counter() - t_probe

        # Redact any error strings before persisting.
        sanitized_probe_errors = [
            redact_secrets(str(e))[0] for e in (probe.get("errors") or [])
        ]

        # Service not running (clean connection refused / unreachable without timeout).
        if not probe.get("reachable", False) and not probe.get("timed_out", False):
            checks.append(
                _make_check(
                    check_id="inference.health",
                    status=ValidationStatus.UNAVAILABLE,
                    provenance=ProvenanceTag.UNAVAILABLE,
                    duration_s=probe_dur,
                    summary=f"No running inference service reachable at {sanitized_url}.",
                    details={"errors": sanitized_probe_errors},
                )
            )
            payload = {
                "service_running": False,
                "endpoint_url": sanitized_url,
                "provenance": ProvenanceTag.UNAVAILABLE.value,
                "reason": "service_not_running_or_unreachable",
                "checks": checks,
            }
            ev = context.evidence_collector.collect_json(
                stage_id=self.stage_id,
                kind=EvidenceKind.JSON_ARTIFACT,
                relative_path="inference/inference_validation.json",
                payload=payload,
                provenance=ProvenanceTag.UNAVAILABLE,
                evidence_id="inference-validation-summary",
            )
            evidence_ids.append(ev.evidence_id)
            completed_at = datetime.now(UTC)
            return StageResult(
                stage_id=self.stage_id,
                status=ValidationStatus.UNAVAILABLE,
                provenance=ProvenanceTag.UNAVAILABLE,
                started_at=started_at,
                completed_at=completed_at,
                duration_s=round(time.perf_counter() - t0, 4),
                summary=(
                    f"Inference service unavailable at {sanitized_url}; "
                    "no server was started or modified."
                ),
                evidence_ids=evidence_ids,
                warnings=[
                    *warnings,
                    "No running inference service detected; read-only validator did not start one.",
                ],
                details=payload,
            )

        # HTTP timeout on a configured endpoint is an explicit failure.
        if probe.get("timed_out", False):
            errors.append(
                f"Inference health probe timed out after {self.http_timeout_s}s."
            )
            checks.append(
                _make_check(
                    check_id="inference.health",
                    status=ValidationStatus.FAILED,
                    provenance=ProvenanceTag.MEASURED,
                    duration_s=probe_dur,
                    summary=f"HTTP health probe timed out ({self.http_timeout_s}s).",
                    details={"timed_out": True, "errors": sanitized_probe_errors},
                )
            )

        # 4. Evaluate health, version, model identity, runtime config, and co-location.
        health_blk = (
            probe.get("health") if isinstance(probe.get("health"), dict) else {}
        )
        if not probe.get("timed_out", False):
            health_ok = bool(health_blk.get("ok", False))
            if not health_ok:
                errors.append(
                    f"Inference /health check failed (http_status={health_blk.get('http_status')})."
                )
            checks.append(
                _make_check(
                    check_id="inference.health",
                    status=ValidationStatus.PASSED
                    if health_ok
                    else ValidationStatus.FAILED,
                    provenance=ProvenanceTag.MEASURED,
                    duration_s=probe_dur,
                    summary=(
                        "Endpoint /health returned 200 OK."
                        if health_ok
                        else f"Endpoint /health unhealthy ({health_blk.get('http_status')})."
                    ),
                    details=health_blk,
                )
            )

        ver_blk = probe.get("version") if isinstance(probe.get("version"), dict) else {}
        vllm_version = ver_blk.get("version")
        ver_tuple = parse_vllm_version_tuple(vllm_version)
        prefix_caching_default_on = (
            (ver_tuple >= (0, 8, 0)) if ver_tuple is not None else None
        )
        if prefix_caching_default_on is True:
            warnings.append(
                f"vLLM {vllm_version} enables automatic prefix caching by default; "
                "use unique_prefixes for baseline benchmarks."
            )
        checks.append(
            _make_check(
                check_id="inference.version",
                status=(
                    ValidationStatus.PASSED
                    if vllm_version
                    else ValidationStatus.UNAVAILABLE
                ),
                provenance=(
                    ProvenanceTag.MEASURED
                    if vllm_version
                    else ProvenanceTag.UNAVAILABLE
                ),
                duration_s=0.0,
                summary=f"Server version: {vllm_version or 'UNAVAILABLE'}.",
                details={
                    "version": vllm_version,
                    "prefix_caching_default_on": prefix_caching_default_on,
                },
            )
        )

        models_blk = (
            probe.get("models") if isinstance(probe.get("models"), dict) else {}
        )
        raw_model_ids = models_blk.get("model_ids")
        model_ids = (
            [str(m) for m in raw_model_ids] if isinstance(raw_model_ids, list) else []
        )
        if "models_malformed_response" in sanitized_probe_errors:
            errors.append("Malformed /v1/models JSON response from inference service.")
        elif expected_model and model_ids and expected_model not in model_ids:
            errors.append(
                f"Configured model {expected_model!r} not listed by /v1/models ({model_ids})."
            )
        elif not model_ids and not probe.get("timed_out", False):
            warnings.append("Model identity unavailable from /v1/models.")

        checks.append(
            _make_check(
                check_id="inference.model_identity",
                status=(
                    ValidationStatus.FAILED
                    if any("models" in e or "Configured model" in e for e in errors)
                    else (
                        ValidationStatus.PASSED
                        if model_ids
                        else ValidationStatus.UNAVAILABLE
                    )
                ),
                provenance=ProvenanceTag.MEASURED
                if model_ids
                else ProvenanceTag.UNAVAILABLE,
                duration_s=0.0,
                summary=(
                    f"Exposed model(s): {model_ids}."
                    if model_ids
                    else "Model identity UNAVAILABLE."
                ),
                details={"expected_model": expected_model, "exposed_models": model_ids},
            )
        )

        # Runtime configuration (merge live /v1/models max_model_len with read-only config).
        runtime_cfg = dict(discovered_cfg["runtime_config"])
        if isinstance(models_blk.get("max_model_len"), int):
            runtime_cfg["max_model_len"] = models_blk["max_model_len"]
        unavailable_cfg_fields = sorted(k for k, v in runtime_cfg.items() if v is None)
        checks.append(
            _make_check(
                check_id="inference.runtime_config",
                status=(
                    ValidationStatus.PASSED
                    if len(unavailable_cfg_fields) < len(runtime_cfg)
                    else ValidationStatus.UNAVAILABLE
                ),
                provenance=(
                    ProvenanceTag.MEASURED
                    if isinstance(models_blk.get("max_model_len"), int)
                    else ProvenanceTag.UNAVAILABLE
                ),
                duration_s=0.0,
                summary=(
                    f"Runtime config partially captured "
                    f"(unavailable: {unavailable_cfg_fields})."
                    if unavailable_cfg_fields
                    else "All runtime configuration fields captured."
                ),
                details={
                    "runtime_config": runtime_cfg,
                    "unavailable_fields": unavailable_cfg_fields,
                    "config_sources": discovered_cfg["sources"],
                },
            )
        )

        # 5. Co-location verification (AGENTS.md Section 6).
        colocation = evaluate_colocation_status(
            endpoint_url=sanitized_url,
            confirm_colocation=self.confirm_colocation,
            gpu_uuid=self.gpu_uuid,
            managed_vllm_pids=effective_pids,
            gpu_process_pids=self.gpu_process_pids,
        )
        warnings.extend(colocation["warnings"])
        checks.append(
            _make_check(
                check_id="inference.colocation",
                status=(
                    ValidationStatus.PASSED
                    if colocation["association_status"] == "VERIFIED"
                    else ValidationStatus.UNAVAILABLE
                ),
                provenance=ProvenanceTag(colocation["provenance"]),
                duration_s=0.0,
                summary=f"GPU co-location status: {colocation['association_status']}.",
                details=colocation,
            )
        )

        # Persist sanitized probe and summary evidence.
        ev_probe = context.evidence_collector.collect_json(
            stage_id=self.stage_id,
            kind=EvidenceKind.JSON_ARTIFACT,
            relative_path="inference/vllm_readonly_probe.json",
            payload={
                "endpoint_url": sanitized_url,
                "probe": probe,
                "sanitized_errors": sanitized_probe_errors,
            },
            provenance=ProvenanceTag.MEASURED,
            evidence_id="inference-readonly-probe",
        )
        evidence_ids.append(ev_probe.evidence_id)

        summary_payload = {
            "service_running": True,
            "endpoint_configured": True,
            "endpoint_url": sanitized_url,
            "expected_model": expected_model,
            "exposed_models": model_ids,
            "vllm_version": vllm_version,
            "vllm_version_provenance": (
                ProvenanceTag.MEASURED.value
                if vllm_version
                else ProvenanceTag.UNAVAILABLE.value
            ),
            "prefix_caching_default_on": prefix_caching_default_on,
            "runtime_config": runtime_cfg,
            "colocation": colocation,
            "checks": checks,
        }
        ev_summary = context.evidence_collector.collect_json(
            stage_id=self.stage_id,
            kind=EvidenceKind.JSON_ARTIFACT,
            relative_path="inference/inference_validation.json",
            payload=summary_payload,
            provenance=ProvenanceTag.MEASURED,
            evidence_id="inference-validation-summary",
        )
        evidence_ids.append(ev_summary.evidence_id)

        status = ValidationStatus.FAILED if errors else ValidationStatus.PASSED
        summary_msg = (
            f"Inference service verified read-only at {sanitized_url} "
            f"(version={vllm_version or 'UNAVAILABLE'}, "
            f"colocation={colocation['association_status']})."
            if status == ValidationStatus.PASSED
            else f"Inference validation failed ({len(errors)} error(s))."
        )

        completed_at = datetime.now(UTC)
        return StageResult(
            stage_id=self.stage_id,
            status=status,
            provenance=ProvenanceTag.MEASURED,
            started_at=started_at,
            completed_at=completed_at,
            duration_s=round(time.perf_counter() - t0, 4),
            summary=summary_msg,
            evidence_ids=evidence_ids,
            warnings=warnings,
            errors=errors,
            details=summary_payload,
        )
