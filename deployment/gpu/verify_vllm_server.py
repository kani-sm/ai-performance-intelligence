#!/usr/bin/env python3
"""Verify a running vLLM server: readiness, /version, /metrics, completion, streaming, and usage."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx


def _auth_headers(api_key: str | None) -> dict[str, str]:
    if not api_key:
        return {}
    return {"Authorization": f"Bearer {api_key}"}


def verify_vllm_server(
    *,
    base_url: str,
    model_name: str,
    api_key: str | None = None,
    timeout_s: float = 60.0,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Run non-destructive smoke checks against a live vLLM endpoint."""
    url = base_url.rstrip("/")
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout_s)
    headers = _auth_headers(api_key)
    checks: dict[str, Any] = {}
    errors: list[str] = []

    try:
        # 1. /health
        try:
            r = http.get(f"{url}/health", headers=headers)
            checks["health"] = {"ok": r.status_code == 200, "http_status": r.status_code}
            if r.status_code != 200:
                errors.append(f"health_http_{r.status_code}")
        except httpx.HTTPError as exc:
            checks["health"] = {"ok": False, "error": type(exc).__name__}
            errors.append("health_unreachable")

        # 2. /version
        try:
            r = http.get(f"{url}/version", headers=headers)
            payload = r.json() if r.status_code == 200 else None
            version = payload.get("version") if isinstance(payload, dict) else None
            checks["version"] = {
                "ok": r.status_code == 200 and version is not None,
                "http_status": r.status_code,
                "version": version,
                "provenance": "MEASURED" if version else "UNAVAILABLE",
            }
            if not checks["version"]["ok"]:
                errors.append("version_check_failed")
        except (httpx.HTTPError, ValueError) as exc:
            checks["version"] = {
                "ok": False,
                "error": type(exc).__name__,
                "provenance": "UNAVAILABLE",
            }
            errors.append("version_check_error")

        # 3. /metrics
        try:
            r = http.get(f"{url}/metrics", headers=headers)
            metric_lines = [
                ln.strip()
                for ln in r.text.splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            checks["metrics"] = {
                "ok": r.status_code == 200 and len(metric_lines) > 0,
                "http_status": r.status_code,
                "sample_line_count": len(metric_lines),
                "provenance": "MEASURED"
                if (r.status_code == 200 and metric_lines)
                else "UNAVAILABLE",
            }
            if not checks["metrics"]["ok"]:
                errors.append("metrics_check_failed")
        except httpx.HTTPError as exc:
            checks["metrics"] = {
                "ok": False,
                "error": type(exc).__name__,
                "provenance": "UNAVAILABLE",
            }
            errors.append("metrics_check_error")

        # 4. /v1/models
        try:
            r = http.get(f"{url}/v1/models", headers=headers)
            data = r.json().get("data", []) if r.status_code == 200 else []
            model_ids = [
                item.get("id") for item in data if isinstance(item, dict) and item.get("id")
            ]
            checks["models"] = {
                "ok": r.status_code == 200 and model_name in model_ids,
                "http_status": r.status_code,
                "available_models": model_ids,
            }
            if not checks["models"]["ok"]:
                errors.append("model_not_listed")
        except (httpx.HTTPError, ValueError) as exc:
            checks["models"] = {"ok": False, "error": type(exc).__name__}
            errors.append("models_check_error")

        # 5. Non-streaming completion + usage check
        prompt = "Reply with the single word OK."
        try:
            t0 = time.perf_counter()
            r = http.post(
                f"{url}/v1/chat/completions",
                headers={**headers, "Content-Type": "application/json"},
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "stream": False,
                },
            )
            e2e_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            body = r.json() if r.status_code == 200 else {}
            usage = body.get("usage") if isinstance(body, dict) else None
            has_usage = (
                isinstance(usage, dict)
                and isinstance(usage.get("prompt_tokens"), int)
                and isinstance(usage.get("completion_tokens"), int)
            )
            checks["completion"] = {
                "ok": r.status_code == 200 and has_usage,
                "http_status": r.status_code,
                "end_to_end_latency_ms": e2e_ms,
                "usage": usage if has_usage else None,
                "usage_provenance": "MEASURED" if has_usage else "UNAVAILABLE",
            }
            if not checks["completion"]["ok"]:
                errors.append("completion_check_failed")
        except (httpx.HTTPError, ValueError) as exc:
            checks["completion"] = {"ok": False, "error": type(exc).__name__}
            errors.append("completion_check_error")

        # 6. Streaming SSE + include_usage check
        try:
            t0 = time.perf_counter()
            first_content_ms: float | None = None
            stream_usage: dict[str, Any] | None = None
            with http.stream(
                "POST",
                f"{url}/v1/chat/completions",
                headers={
                    **headers,
                    "Accept": "text/event-stream",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            ) as stream_resp:
                for line in stream_resp.iter_lines():
                    if not line or not line.strip().startswith("data:"):
                        continue
                    data_str = line.strip()[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if first_content_ms is None:
                        choices = event.get("choices") or []
                        if choices and isinstance(choices[0], dict):
                            delta = choices[0].get("delta") or {}
                            if isinstance(delta.get("content"), str) and delta["content"]:
                                first_content_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    usage = event.get("usage")
                    if (
                        isinstance(usage, dict)
                        and isinstance(usage.get("prompt_tokens"), int)
                        and isinstance(usage.get("completion_tokens"), int)
                    ):
                        stream_usage = usage
                stream_status = stream_resp.status_code

            e2e_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            stream_ok = (
                stream_status == 200 and first_content_ms is not None and stream_usage is not None
            )
            checks["streaming"] = {
                "ok": stream_ok,
                "http_status": stream_status,
                "ttft_ms": first_content_ms,
                "end_to_end_latency_ms": e2e_ms,
                "usage": stream_usage,
                "usage_provenance": "MEASURED" if stream_usage else "UNAVAILABLE",
            }
            if not stream_ok:
                errors.append("streaming_check_failed")
        except httpx.HTTPError as exc:
            checks["streaming"] = {"ok": False, "error": type(exc).__name__}
            errors.append("streaming_check_error")
    finally:
        if owns_client:
            http.close()

    return {
        "verified_at": datetime.now(UTC).isoformat(),
        "endpoint_url": url,
        "model_name": model_name,
        "all_passed": len(errors) == 0,
        "errors": errors,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a live vLLM endpoint end-to-end.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    api_key = os.environ.get("VLLM_API_KEY") or None
    result = verify_vllm_server(base_url=args.base_url, model_name=args.model_name, api_key=api_key)
    encoded = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
