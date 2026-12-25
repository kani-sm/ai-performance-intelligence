"""Initial schema for AI Performance Intelligence.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-26
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "hardware_profiles",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("gpu_model", sa.String(length=255), nullable=False),
        sa.Column("gpu_architecture", sa.String(length=128), nullable=True),
        sa.Column("gpu_uuid", sa.String(length=128), nullable=True),
        sa.Column("compute_capability", sa.String(length=32), nullable=True),
        sa.Column("memory_type", sa.String(length=64), nullable=True),
        sa.Column("memory_capacity_gb", sa.Float(), nullable=True),
        sa.Column("peak_memory_bandwidth_gbps", sa.Float(), nullable=True),
        sa.Column("peak_compute_tflops", sa.Float(), nullable=True),
        sa.Column("precision_support", sa.JSON(), nullable=True),
        sa.Column("hardware_spec_source", sa.String(length=255), nullable=True),
        sa.Column("hardware_spec_provenance", sa.String(length=32), nullable=False),
        sa.Column("discovered_fields_json", sa.JSON(), nullable=True),
        sa.Column("theoretical_fields_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "hardware_spec_provenance IN ('MEASURED','SIMULATED','ESTIMATED',"
            "'THEORETICAL','UNAVAILABLE')",
            name="ck_hardware_profiles_spec_provenance",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_hardware_profiles_gpu_model", "hardware_profiles", ["gpu_model"])
    op.create_index("ix_hardware_profiles_gpu_uuid", "hardware_profiles", ["gpu_uuid"])

    op.create_table(
        "model_specs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("model_name", sa.String(length=255), nullable=False),
        sa.Column("model_revision", sa.String(length=128), nullable=True),
        sa.Column("tokenizer_revision", sa.String(length=128), nullable=True),
        sa.Column("num_layers", sa.Integer(), nullable=True),
        sa.Column("hidden_size", sa.Integer(), nullable=True),
        sa.Column("num_attention_heads", sa.Integer(), nullable=True),
        sa.Column("num_kv_heads", sa.Integer(), nullable=True),
        sa.Column("head_dim", sa.Integer(), nullable=True),
        sa.Column("intermediate_size", sa.Integer(), nullable=True),
        sa.Column("vocab_size", sa.Integer(), nullable=True),
        sa.Column("param_count_b", sa.Float(), nullable=True),
        sa.Column("weight_dtype", sa.String(length=64), nullable=True),
        sa.Column("kv_dtype", sa.String(length=64), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_model_specs_model_name", "model_specs", ["model_name"])

    op.create_table(
        "workloads",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("workload_name", sa.String(length=255), nullable=False),
        sa.Column("workload_type", sa.String(length=64), nullable=False),
        sa.Column("prompt_length", sa.Integer(), nullable=True),
        sa.Column("output_length", sa.Integer(), nullable=True),
        sa.Column("arrival_rate_rps", sa.Float(), nullable=True),
        sa.Column("concurrency", sa.Integer(), nullable=True),
        sa.Column("seed", sa.Integer(), nullable=True),
        sa.Column("cache_control", sa.String(length=128), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_workloads_workload_name", "workloads", ["workload_name"])
    op.create_index("ix_workloads_workload_type", "workloads", ["workload_type"])

    op.create_table(
        "benchmark_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("workload_id", sa.String(length=36), nullable=False),
        sa.Column("model_spec_id", sa.String(length=36), nullable=False),
        sa.Column("hardware_profile_id", sa.String(length=36), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("full_vllm_launch_command", sa.Text(), nullable=True),
        sa.Column("vllm_version", sa.String(length=64), nullable=True),
        sa.Column("repetition_group_id", sa.String(length=64), nullable=True),
        sa.Column("repetition_index", sa.Integer(), nullable=True),
        sa.Column("target_arrival_rate_rps", sa.Float(), nullable=True),
        sa.Column("actual_dispatch_rate_rps", sa.Float(), nullable=True),
        sa.Column("concurrency", sa.Integer(), nullable=True),
        sa.Column("max_in_flight_requests", sa.Integer(), nullable=True),
        sa.Column("overload_policy", sa.String(length=64), nullable=True),
        sa.Column("warmup_request_count", sa.Integer(), nullable=True),
        sa.Column("measured_request_count", sa.Integer(), nullable=True),
        sa.Column("model_revision", sa.String(length=128), nullable=True),
        sa.Column("tokenizer_revision", sa.String(length=128), nullable=True),
        sa.Column("collector_host_id", sa.String(length=255), nullable=True),
        sa.Column("gpu_uuid", sa.String(length=128), nullable=True),
        sa.Column("environment_snapshot_json", sa.JSON(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('PENDING','RUNNING','COMPLETED','FAILED','CANCELLED')",
            name="ck_benchmark_runs_status",
        ),
        sa.ForeignKeyConstraint(
            ["hardware_profile_id"], ["hardware_profiles.id"], ondelete="RESTRICT"
        ),
        sa.ForeignKeyConstraint(["model_spec_id"], ["model_specs.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["workload_id"], ["workloads.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_benchmark_runs_collector_host_id", "benchmark_runs", ["collector_host_id"])
    op.create_index("ix_benchmark_runs_gpu_uuid", "benchmark_runs", ["gpu_uuid"])
    op.create_index(
        "ix_benchmark_runs_group_index",
        "benchmark_runs",
        ["repetition_group_id", "repetition_index"],
    )
    op.create_index(
        "ix_benchmark_runs_hardware_profile_id", "benchmark_runs", ["hardware_profile_id"]
    )
    op.create_index("ix_benchmark_runs_model_spec_id", "benchmark_runs", ["model_spec_id"])
    op.create_index(
        "ix_benchmark_runs_repetition_group_id", "benchmark_runs", ["repetition_group_id"]
    )
    op.create_index("ix_benchmark_runs_started_at", "benchmark_runs", ["started_at"])
    op.create_index("ix_benchmark_runs_status", "benchmark_runs", ["status"])
    op.create_index("ix_benchmark_runs_workload_id", "benchmark_runs", ["workload_id"])

    op.create_table(
        "bottleneck_findings",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("benchmark_id", sa.String(length=36), nullable=False),
        sa.Column("category", sa.String(length=128), nullable=False),
        sa.Column("severity", sa.String(length=32), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("status", sa.String(length=64), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("supporting_metric_ids", sa.JSON(), nullable=False),
        sa.Column("thresholds_json", sa.JSON(), nullable=True),
        sa.Column("limitations_json", sa.JSON(), nullable=True),
        sa.Column("missing_evidence_json", sa.JSON(), nullable=True),
        sa.Column("provenance", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('DETECTED','INSUFFICIENT_EVIDENCE','NO_SIGNIFICANT_BOTTLENECK_DETECTED')",
            name="ck_bottleneck_findings_status",
        ),
        sa.CheckConstraint(
            "severity IN ('INFO','LOW','MEDIUM','HIGH','CRITICAL')",
            name="ck_bottleneck_findings_severity",
        ),
        sa.CheckConstraint(
            "provenance IN ('MEASURED','SIMULATED','ESTIMATED','THEORETICAL','UNAVAILABLE')",
            name="ck_bottleneck_findings_provenance",
        ),
        sa.CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_bottleneck_findings_confidence",
        ),
        sa.ForeignKeyConstraint(["benchmark_id"], ["benchmark_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_bottleneck_findings_benchmark_id", "bottleneck_findings", ["benchmark_id"])
    op.create_index("ix_bottleneck_findings_category", "bottleneck_findings", ["category"])
    op.create_index("ix_bottleneck_findings_provenance", "bottleneck_findings", ["provenance"])
    op.create_index("ix_bottleneck_findings_severity", "bottleneck_findings", ["severity"])
    op.create_index("ix_bottleneck_findings_status", "bottleneck_findings", ["status"])

    op.create_table(
        "experiment_comparisons",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("baseline_run_id", sa.String(length=36), nullable=False),
        sa.Column("candidate_run_id", sa.String(length=36), nullable=False),
        sa.Column("flag_diff_json", sa.JSON(), nullable=True),
        sa.Column("performance_delta_json", sa.JSON(), nullable=True),
        sa.Column("quality_baseline", sa.Float(), nullable=True),
        sa.Column("quality_candidate", sa.Float(), nullable=True),
        sa.Column("quality_delta", sa.Float(), nullable=True),
        sa.Column("quality_status", sa.String(length=32), nullable=False),
        sa.Column("outcome", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "baseline_run_id != candidate_run_id",
            name="ck_experiment_comparisons_distinct_runs",
        ),
        sa.CheckConstraint(
            "quality_status IN ('VERIFIED','DEGRADED','INCONCLUSIVE','UNVERIFIED')",
            name="ck_experiment_comparisons_quality_status",
        ),
        sa.CheckConstraint(
            "outcome IN ('IMPROVED','REGRESSED','NEUTRAL','INCONCLUSIVE',"
            "'UNVERIFIED_QUALITY','BLOCKED_BY_QUALITY')",
            name="ck_experiment_comparisons_outcome",
        ),
        sa.CheckConstraint(
            "NOT (outcome = 'IMPROVED' AND quality_status IN ('UNVERIFIED','DEGRADED'))",
            name="ck_experiment_comparisons_quality_gate",
        ),
        sa.ForeignKeyConstraint(["baseline_run_id"], ["benchmark_runs.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["candidate_run_id"], ["benchmark_runs.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_experiment_comparisons_baseline_run_id", "experiment_comparisons", ["baseline_run_id"]
    )
    op.create_index(
        "ix_experiment_comparisons_candidate_run_id", "experiment_comparisons", ["candidate_run_id"]
    )
    op.create_index("ix_experiment_comparisons_outcome", "experiment_comparisons", ["outcome"])
    op.create_index(
        "ix_experiment_comparisons_quality_status", "experiment_comparisons", ["quality_status"]
    )
    op.create_index(
        "ix_experiment_comparisons_runs",
        "experiment_comparisons",
        ["baseline_run_id", "candidate_run_id"],
    )

    op.create_table(
        "metric_samples",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("benchmark_id", sa.String(length=36), nullable=False),
        sa.Column("metric_name", sa.String(length=255), nullable=False),
        sa.Column("value", sa.Float(), nullable=True),
        sa.Column("unit", sa.String(length=64), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source", sa.String(length=128), nullable=False),
        sa.Column("provenance", sa.String(length=32), nullable=False),
        sa.Column("labels_json", sa.JSON(), nullable=True),
        sa.Column("raw_metric_name", sa.String(length=255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "provenance IN ('MEASURED','SIMULATED','ESTIMATED','THEORETICAL','UNAVAILABLE')",
            name="ck_metric_samples_provenance",
        ),
        sa.CheckConstraint(
            "(provenance = 'UNAVAILABLE' AND value IS NULL) OR "
            "(provenance != 'UNAVAILABLE' AND value IS NOT NULL)",
            name="ck_metric_samples_unavailable_value",
        ),
        sa.ForeignKeyConstraint(["benchmark_id"], ["benchmark_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_metric_samples_benchmark_id", "metric_samples", ["benchmark_id"])
    op.create_index(
        "ix_metric_samples_benchmark_metric_ts",
        "metric_samples",
        ["benchmark_id", "metric_name", "timestamp"],
    )
    op.create_index("ix_metric_samples_metric_name", "metric_samples", ["metric_name"])
    op.create_index("ix_metric_samples_provenance", "metric_samples", ["provenance"])
    op.create_index("ix_metric_samples_source", "metric_samples", ["source"])
    op.create_index("ix_metric_samples_timestamp", "metric_samples", ["timestamp"])


def downgrade() -> None:
    op.drop_table("metric_samples")
    op.drop_table("experiment_comparisons")
    op.drop_table("bottleneck_findings")
    op.drop_table("benchmark_runs")
    op.drop_table("workloads")
    op.drop_table("model_specs")
    op.drop_table("hardware_profiles")
