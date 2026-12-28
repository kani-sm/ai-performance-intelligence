"""Experimentation Engine package: recommendations, config registry, export, stats, quality."""

from app.experimentation.capability_registry import (
    VLLM_FLAG_REGISTRY,
    ConfigValidationResult,
    build_vllm_launch_command,
    is_prefix_caching_default_on,
    validate_vllm_config,
)
from app.experimentation.comparison import compare_benchmark_runs, compare_metric_distributions
from app.experimentation.export_mode import (
    compute_flag_diff,
    generate_export_artifact,
    verify_applied_config,
)
from app.experimentation.outcomes import finalize_optimization_outcome
from app.experimentation.quality import (
    DEFAULT_DATASET_ID,
    ModelGradedEvaluatorMeta,
    QualityGateThresholds,
    compare_quality_evaluations,
    evaluate_outputs,
    load_quality_dataset,
)
from app.experimentation.recommendations import (
    UNKNOWN_IMPACT_TEXT,
    generate_recommendations_for_findings,
)

__all__ = [
    "DEFAULT_DATASET_ID",
    "UNKNOWN_IMPACT_TEXT",
    "VLLM_FLAG_REGISTRY",
    "ConfigValidationResult",
    "ModelGradedEvaluatorMeta",
    "QualityGateThresholds",
    "build_vllm_launch_command",
    "compare_benchmark_runs",
    "compare_metric_distributions",
    "compare_quality_evaluations",
    "compute_flag_diff",
    "evaluate_outputs",
    "finalize_optimization_outcome",
    "generate_export_artifact",
    "generate_recommendations_for_findings",
    "is_prefix_caching_default_on",
    "load_quality_dataset",
    "validate_vllm_config",
    "verify_applied_config",
]
