#!/usr/bin/env python3
"""Record GPU instance rental timestamps and compute estimated cost from actual pricing."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any


def estimate_cost(
    *,
    provider: str,
    gpu_instance_type: str,
    hourly_price_usd: float | None,
    start_time_iso: str,
    end_time_iso: str | None = None,
) -> dict[str, Any]:
    """Compute estimated instance cost without fabricating missing prices."""
    start_dt = datetime.fromisoformat(start_time_iso)
    end_dt = datetime.fromisoformat(end_time_iso) if end_time_iso else None
    duration_hours: float | None = None
    estimated_cost_usd: float | None = None

    if end_dt is not None:
        if end_dt < start_dt:
            raise ValueError("end_time_iso cannot precede start_time_iso")
        duration_hours = (end_dt - start_dt).total_seconds() / 3600.0
        if hourly_price_usd is not None:
            if hourly_price_usd < 0:
                raise ValueError("hourly_price_usd cannot be negative")
            estimated_cost_usd = round(duration_hours * hourly_price_usd, 4)

    return {
        "provider": provider,
        "gpu_instance_type": gpu_instance_type,
        "hourly_price_usd": hourly_price_usd,
        "start_time": start_dt.isoformat(),
        "end_time": end_dt.isoformat() if end_dt else None,
        "duration_hours": round(duration_hours, 4) if duration_hours is not None else None,
        "estimated_cost_usd": estimated_cost_usd,
        "provenance": "ESTIMATED" if estimated_cost_usd is not None else "UNAVAILABLE",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute rented GPU session cost estimate.")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--gpu-instance-type", required=True)
    parser.add_argument("--hourly-price-usd", type=float, default=None)
    parser.add_argument("--start-time", required=True, help="ISO-8601 timestamp")
    parser.add_argument("--end-time", default="", help="ISO-8601 timestamp")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    record = estimate_cost(
        provider=args.provider,
        gpu_instance_type=args.gpu_instance_type,
        hourly_price_usd=args.hourly_price_usd,
        start_time_iso=args.start_time,
        end_time_iso=args.end_time.strip() or None,
    )
    encoded = json.dumps(record, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
