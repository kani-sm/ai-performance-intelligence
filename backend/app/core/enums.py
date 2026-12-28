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
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ExecutionMode(StrEnum):
    """Supported benchmark load-generation modes."""

    CLOSED_LOOP = "CLOSED_LOOP"
    OPEN_LOOP = "OPEN_LOOP"


class ArrivalProcess(StrEnum):
    """Supported open-loop arrival processes."""

    FIXED = "FIXED"
    POISSON = "POISSON"


class OverloadPolicy(StrEnum):
    """Behavior when open-loop arrivals hit max_in_flight_requests."""

    BLOCK = "BLOCK"
    DROP = "DROP"


class CacheControlPolicy(StrEnum):
    """Prompt prefix cache-control policy for benchmark runs."""

    UNIQUE_PREFIXES = "unique_prefixes"
    PREFIX_CACHE_HIT = "prefix_cache_hit"
    DISABLED = "disabled"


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


class RecommendationStatus(StrEnum):
    """Lifecycle states for hardware-aware optimization recommendations."""

    PROPOSED = "PROPOSED"
    BLOCKED = "BLOCKED"
    EXPORTED = "EXPORTED"
    SUPERSEDED = "SUPERSEDED"


class OptimizationExperimentStatus(StrEnum):
    """Lifecycle states for optimization experiments."""

    DRAFT = "DRAFT"
    EXPORTED = "EXPORTED"
    CANDIDATE_ATTACHED = "CANDIDATE_ATTACHED"
    COMPARED = "COMPARED"
    FAILED = "FAILED"
    COMPLETED = "COMPLETED"


class ConfigVerificationStatus(StrEnum):
    """Verification status comparing proposed vs. actually observed candidate flags."""

    UNVERIFIED = "UNVERIFIED"
    VERIFIED = "VERIFIED"
    MISMATCH = "MISMATCH"


class QualityEvaluationStatus(StrEnum):
    """Execution status of a quality evaluation run."""

    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    INCOMPLETE = "INCOMPLETE"


class QualityGateDecision(StrEnum):
    """Acceptance gate decision derived from baseline vs. candidate quality evaluation."""

    QUALITY_PASS = "QUALITY_PASS"
    QUALITY_REJECTED = "QUALITY_REJECTED"
    QUALITY_UNVERIFIED = "QUALITY_UNVERIFIED"
    QUALITY_INCONCLUSIVE = "QUALITY_INCONCLUSIVE"


class OptimizationDecision(StrEnum):
    """Final persisted optimization outcome decision."""

    OPTIMIZATION_ACCEPTED = "OPTIMIZATION_ACCEPTED"
    QUALITY_REJECTED = "QUALITY_REJECTED"
    QUALITY_UNVERIFIED = "QUALITY_UNVERIFIED"
    PERFORMANCE_REGRESSED = "PERFORMANCE_REGRESSED"
    EXPERIMENT_FAILED = "EXPERIMENT_FAILED"
    CONFIG_MISMATCH = "CONFIG_MISMATCH"
    INCONCLUSIVE = "INCONCLUSIVE"
    NEUTRAL = "NEUTRAL"
