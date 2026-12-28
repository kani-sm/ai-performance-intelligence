"""Persistence helpers for normalized measurement facts."""

from collections.abc import Sequence
from enum import Enum
from typing import Any

from sqlalchemy.orm import Session

from app.data.models import HardwareProfile, MetricSample, ModelSpec
from app.data.schemas import HardwareProfileCreate, MetricSampleCreate, ModelSpecCreate


def _to_orm_dict(model: Any) -> dict[str, Any]:
    """Dump Pydantic model preserving Python datetime objects while unwrapping StrEnum."""
    raw = model.model_dump()
    return {k: (v.value if isinstance(v, Enum) else v) for k, v in raw.items()}


def persist_metric_samples(
    session: Session,
    samples: Sequence[MetricSampleCreate],
) -> list[MetricSample]:
    """Persist validated MetricSampleCreate records in a single transaction."""
    records = [MetricSample(**_to_orm_dict(sample)) for sample in samples]
    session.add_all(records)
    session.commit()
    return records


def persist_model_spec(session: Session, spec: ModelSpecCreate) -> ModelSpec:
    """Persist a validated ModelSpec."""
    record = ModelSpec(**_to_orm_dict(spec))
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def persist_hardware_profile(
    session: Session,
    profile: HardwareProfileCreate,
) -> HardwareProfile:
    """Persist a validated HardwareProfile keeping discovered and theoretical specs separate."""
    record = HardwareProfile(**_to_orm_dict(profile))
    session.add(record)
    session.commit()
    session.refresh(record)
    return record
