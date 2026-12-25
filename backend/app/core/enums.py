"""Canonical enums enforcing provenance, status, and safety semantics."""

from enum import StrEnum


class ProvenanceTag(StrEnum):
    """Mandatory provenance classification for every metric and finding."""

    MEASURED = "MEASURED"
    SIMULATED = "SIMULATED"
    ESTIMATED = "ESTIMATED"
    THEORETICAL = "THEORETICAL"
    UNAVAILABLE = "UNAVAILABLE"


class BenchmarkStatus(StrEnum):
    """Lifecycle states for a single benchmark run."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class FindingStatus(StrEnum):
    """Diagnostic honesty states for BottleneckFinding records."""

    DETECTED = "DETECTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    NO_SIGNIFICANT_BOTTLENECK_DETECTED = "NO_SIGNIFICANT_BOTTLENECK_DETECTED"


class FindingSeverity(StrEnum):
    """Severity levels for diagnostic findings."""

    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class QualityStatus(StrEnum):
    """Output quality verification status for experiment comparisons."""

    VERIFIED = "VERIFIED"
    DEGRADED = "DEGRADED"
    INCONCLUSIVE = "INCONCLUSIVE"
    UNVERIFIED = "UNVERIFIED"


class ExperimentOutcome(StrEnum):
    """Outcome classification for baseline vs. candidate comparisons."""

    IMPROVED = "IMPROVED"
    REGRESSED = "REGRESSED"
    NEUTRAL = "NEUTRAL"
    INCONCLUSIVE = "INCONCLUSIVE"
    UNVERIFIED_QUALITY = "UNVERIFIED_QUALITY"
    BLOCKED_BY_QUALITY = "BLOCKED_BY_QUALITY"
