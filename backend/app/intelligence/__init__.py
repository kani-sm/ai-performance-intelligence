"""Intelligence Engine package (roofline modeling and evidence-based diagnostics).

HARD RULE: This package must never import ``app.measurement``, GPU collectors,
benchmark execution code, or Prometheus scrapers.
"""

from app.intelligence.roofline import (
    ArithmeticIntensityEstimate,
    RooflineResult,
    compute_roofline_bounds,
    dtype_bytes,
    estimate_llm_arithmetic_intensity,
    evaluate_roofline,
    validate_achieved_bandwidth_source,
)
from app.intelligence.rules import (
    RULE_A_CATEGORY,
    RULE_B_CATEGORY,
    RULE_C_CATEGORY,
    CategoricalConfidence,
    DiagnosticAssessment,
    evaluate_rule_a_kv_cache_and_preemption,
    evaluate_rule_b_queueing_saturation,
    evaluate_rule_c_memory_bandwidth_decode,
)
from app.intelligence.scheduler_queuing import (
    CATEGORY_CAPACITY_SCHEDULER_QUEUING,
    diagnose_capacity_scheduler_queuing,
    persist_finding,
)
from app.intelligence.validation import RuleValidationReport, validate_rule_on_splits

__all__ = [
    "ArithmeticIntensityEstimate",
    "CATEGORY_CAPACITY_SCHEDULER_QUEUING",
    "CategoricalConfidence",
    "DiagnosticAssessment",
    "RULE_A_CATEGORY",
    "RULE_B_CATEGORY",
    "RULE_C_CATEGORY",
    "RooflineResult",
    "RuleValidationReport",
    "compute_roofline_bounds",
    "diagnose_capacity_scheduler_queuing",
    "dtype_bytes",
    "estimate_llm_arithmetic_intensity",
    "evaluate_roofline",
    "evaluate_rule_a_kv_cache_and_preemption",
    "evaluate_rule_b_queueing_saturation",
    "evaluate_rule_c_memory_bandwidth_decode",
    "persist_finding",
    "validate_achieved_bandwidth_source",
    "validate_rule_on_splits",
]
