"""Add experimentation, recommendation, quality evaluation, and outcome tables.

Revision ID: 0005_experimentation_and_quality
Revises: 0004_finding_enrichment_fields
Create Date: 2026-12-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005_experimentation_and_quality"
down_revision: str | None = "0004_finding_enrichment_fields"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "optimization_recommendations",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("baseline_benchmark_id", sa.String(length=36), nullable=False),
        sa.Column("finding_ids_json", sa.JSON(), nullable=False),
        sa.Column("category", sa.String(length=128), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column("evidence_summary_json", sa.JSON(), nullable=False),
        sa.Column("suggested_config_change_json", sa.JSON(), nullable=False),
        sa.Column("hardware_compatibility_json", sa.JSON(), nullable=False),
        sa.Column("vllm_compatibility_json", sa.JSON(), nullable=False),
        sa.Column("model_compatibility_json", sa.JSON(), nullable=False),
        sa.Column("requires_restart", sa.Boolean(), nullable=False),
        sa.Column("expected_direction", sa.String(length=255), nullable=False),
        sa.Column("estimated_performance_impact", sa.String(length=255), nullable=False),
        sa.Column("risks_json", sa.JSON(), nullable=False),
        sa.Column("validation_procedure_json", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("provenance", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('PROPOSED','BLOCKED','EXPORTED','SUPERSEDED')",
            name="ck_opt_recommendations_status",
        ),
        sa.CheckConstraint(
            "provenance IN ('MEASURED','SIMULATED','ESTIMATED','THEORETICAL','UNAVAILABLE')",
            name="ck_opt_recommendations_provenance",
        ),
        sa.ForeignKeyConstraint(
            ["baseline_benchmark_id"], ["benchmark_runs.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_optimization_recommendations_baseline_benchmark_id",
        "optimization_recommendations",
        ["baseline_benchmark_id"],
    )
    op.create_index(
        "ix_optimization_recommendations_category", "optimization_recommendations", ["category"]
    )
    op.create_index(
        "ix_optimization_recommendations_status", "optimization_recommendations", ["status"]
    )
    op.create_index(
        "ix_optimization_recommendations_provenance",
        "optimization_recommendations",
        ["provenance"],
    )

    op.create_table(
        "optimization_experiments",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("recommendation_id", sa.String(length=36), nullable=True),
        sa.Column("baseline_run_id", sa.String(length=36), nullable=False),
        sa.Column("candidate_run_id", sa.String(length=36), nullable=True),
        sa.Column("baseline_repetition_group_id", sa.String(length=64), nullable=True),
        sa.Column("candidate_repetition_group_id", sa.String(length=64), nullable=True),
        sa.Column("workload_id", sa.String(length=36), nullable=False),
        sa.Column("model_spec_id", sa.String(length=36), nullable=False),
        sa.Column("hardware_profile_id", sa.String(length=36), nullable=False),
        sa.Column("baseline_config_json", sa.JSON(), nullable=False),
        sa.Column("proposed_candidate_config_json", sa.JSON(), nullable=False),
        sa.Column("actual_applied_config_json", sa.JSON(), nullable=True),
        sa.Column("flag_diff_json", sa.JSON(), nullable=False),
        sa.Column("export_artifact_json", sa.JSON(), nullable=True),
        sa.Column("config_verification_status", sa.String(length=32), nullable=False),
        sa.Column("config_verification_details_json", sa.JSON(), nullable=True),
        sa.Column("changed_dimensions_count", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("failure_reason", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('DRAFT','EXPORTED','CANDIDATE_ATTACHED','COMPARED','FAILED','COMPLETED')",
            name="ck_opt_experiments_status",
        ),
        sa.CheckConstraint(
            "config_verification_status IN ('UNVERIFIED','VERIFIED','MISMATCH')",
            name="ck_opt_experiments_config_verification",
        ),
        sa.ForeignKeyConstraint(
            ["recommendation_id"], ["optimization_recommendations.id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(["baseline_run_id"], ["benchmark_runs.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["candidate_run_id"], ["benchmark_runs.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["workload_id"], ["workloads.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["model_spec_id"], ["model_specs.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(
            ["hardware_profile_id"], ["hardware_profiles.id"], ondelete="RESTRICT"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_optimization_experiments_name", "optimization_experiments", ["name"])
    op.create_index(
        "ix_optimization_experiments_recommendation_id",
        "optimization_experiments",
        ["recommendation_id"],
    )
    op.create_index(
        "ix_optimization_experiments_baseline_run_id",
        "optimization_experiments",
        ["baseline_run_id"],
    )
    op.create_index(
        "ix_optimization_experiments_candidate_run_id",
        "optimization_experiments",
        ["candidate_run_id"],
    )
    op.create_index(
        "ix_optimization_experiments_config_verification_status",
        "optimization_experiments",
        ["config_verification_status"],
    )
    op.create_index("ix_optimization_experiments_status", "optimization_experiments", ["status"])

    op.create_table(
        "quality_evaluations",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("experiment_id", sa.String(length=36), nullable=True),
        sa.Column("benchmark_run_id", sa.String(length=36), nullable=True),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("dataset_id", sa.String(length=128), nullable=False),
        sa.Column("dataset_version", sa.String(length=64), nullable=False),
        sa.Column("prompt_template_id", sa.String(length=128), nullable=False),
        sa.Column("sampling_params_json", sa.JSON(), nullable=False),
        sa.Column("model_revision", sa.String(length=128), nullable=True),
        sa.Column("quantization_method", sa.String(length=128), nullable=True),
        sa.Column("model_artifact", sa.String(length=255), nullable=True),
        sa.Column("evaluator_type", sa.String(length=32), nullable=False),
        sa.Column("evaluator_metadata_json", sa.JSON(), nullable=True),
        sa.Column("sample_count", sa.Integer(), nullable=False),
        sa.Column("metrics_json", sa.JSON(), nullable=False),
        sa.Column("item_results_json", sa.JSON(), nullable=False),
        sa.Column("provenance", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("role IN ('baseline','candidate')", name="ck_quality_evals_role"),
        sa.CheckConstraint(
            "evaluator_type IN ('deterministic','model_graded')",
            name="ck_quality_evals_evaluator_type",
        ),
        sa.CheckConstraint(
            "status IN ('COMPLETED','FAILED','INCOMPLETE')",
            name="ck_quality_evals_status",
        ),
        sa.CheckConstraint(
            "provenance IN ('MEASURED','SIMULATED','ESTIMATED','THEORETICAL','UNAVAILABLE')",
            name="ck_quality_evals_provenance",
        ),
        sa.ForeignKeyConstraint(
            ["experiment_id"], ["optimization_experiments.id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(["benchmark_run_id"], ["benchmark_runs.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_quality_evaluations_experiment_id", "quality_evaluations", ["experiment_id"]
    )
    op.create_index(
        "ix_quality_evaluations_benchmark_run_id", "quality_evaluations", ["benchmark_run_id"]
    )
    op.create_index("ix_quality_evaluations_role", "quality_evaluations", ["role"])
    op.create_index("ix_quality_evaluations_dataset_id", "quality_evaluations", ["dataset_id"])
    op.create_index("ix_quality_evaluations_provenance", "quality_evaluations", ["provenance"])
    op.create_index("ix_quality_evaluations_status", "quality_evaluations", ["status"])

    op.create_table(
        "optimization_outcomes",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("experiment_id", sa.String(length=36), nullable=False),
        sa.Column("comparison_id", sa.String(length=36), nullable=True),
        sa.Column("baseline_config_json", sa.JSON(), nullable=False),
        sa.Column("candidate_config_json", sa.JSON(), nullable=False),
        sa.Column("actual_applied_config_json", sa.JSON(), nullable=True),
        sa.Column("hardware_snapshot_json", sa.JSON(), nullable=False),
        sa.Column("workload_snapshot_json", sa.JSON(), nullable=False),
        sa.Column("model_snapshot_json", sa.JSON(), nullable=False),
        sa.Column("benchmark_results_json", sa.JSON(), nullable=False),
        sa.Column("statistical_comparison_json", sa.JSON(), nullable=False),
        sa.Column("baseline_quality_eval_id", sa.String(length=36), nullable=True),
        sa.Column("candidate_quality_eval_id", sa.String(length=36), nullable=True),
        sa.Column("quality_comparison_json", sa.JSON(), nullable=True),
        sa.Column("acceptance_thresholds_json", sa.JSON(), nullable=False),
        sa.Column("quality_status", sa.String(length=32), nullable=False),
        sa.Column("final_decision", sa.String(length=64), nullable=False),
        sa.Column("failure_reasons_json", sa.JSON(), nullable=False),
        sa.Column("prediction_error_json", sa.JSON(), nullable=True),
        sa.Column("provenance", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "quality_status IN ('VERIFIED','DEGRADED','INCONCLUSIVE','UNVERIFIED')",
            name="ck_opt_outcomes_quality_status",
        ),
        sa.CheckConstraint(
            "final_decision IN ('OPTIMIZATION_ACCEPTED','QUALITY_REJECTED','QUALITY_UNVERIFIED',"
            "'PERFORMANCE_REGRESSED','EXPERIMENT_FAILED','CONFIG_MISMATCH','INCONCLUSIVE',"
            "'NEUTRAL')",
            name="ck_opt_outcomes_final_decision",
        ),
        sa.CheckConstraint(
            "NOT (final_decision = 'OPTIMIZATION_ACCEPTED' "
            "AND quality_status IN ('UNVERIFIED','DEGRADED','INCONCLUSIVE'))",
            name="ck_opt_outcomes_quality_gate",
        ),
        sa.CheckConstraint(
            "provenance IN ('MEASURED','SIMULATED','ESTIMATED','THEORETICAL','UNAVAILABLE')",
            name="ck_opt_outcomes_provenance",
        ),
        sa.ForeignKeyConstraint(
            ["experiment_id"], ["optimization_experiments.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["comparison_id"], ["experiment_comparisons.id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(
            ["baseline_quality_eval_id"], ["quality_evaluations.id"], ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(
            ["candidate_quality_eval_id"], ["quality_evaluations.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_optimization_outcomes_experiment_id", "optimization_outcomes", ["experiment_id"]
    )
    op.create_index(
        "ix_optimization_outcomes_comparison_id", "optimization_outcomes", ["comparison_id"]
    )
    op.create_index(
        "ix_optimization_outcomes_quality_status", "optimization_outcomes", ["quality_status"]
    )
    op.create_index(
        "ix_optimization_outcomes_final_decision", "optimization_outcomes", ["final_decision"]
    )
    op.create_index("ix_optimization_outcomes_provenance", "optimization_outcomes", ["provenance"])


def downgrade() -> None:
    op.drop_table("optimization_outcomes")
    op.drop_table("quality_evaluations")
    op.drop_table("optimization_experiments")
    op.drop_table("optimization_recommendations")
