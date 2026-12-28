"""Add experiment identity and artifact provenance fields to benchmark_runs.

Revision ID: 0003_experiment_artifact_fields
Revises: 0002_add_queued_benchmark_status
Create Date: 2026-12-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_experiment_artifact_fields"
down_revision: str | None = "0002_add_queued_benchmark_status"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("benchmark_runs") as batch_op:
        batch_op.add_column(sa.Column("experiment_id", sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column("configuration_label", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("artifact_filename", sa.String(length=255), nullable=True))
        batch_op.add_column(sa.Column("artifact_sha256", sa.String(length=64), nullable=True))
        batch_op.create_index("ix_benchmark_runs_experiment_id", ["experiment_id"])
        batch_op.create_index("ix_benchmark_runs_configuration_label", ["configuration_label"])
        batch_op.create_index("ix_benchmark_runs_artifact_sha256", ["artifact_sha256"])
        batch_op.create_index(
            "ix_benchmark_runs_experiment_config", ["experiment_id", "configuration_label"]
        )


def downgrade() -> None:
    with op.batch_alter_table("benchmark_runs") as batch_op:
        batch_op.drop_index("ix_benchmark_runs_experiment_config")
        batch_op.drop_index("ix_benchmark_runs_artifact_sha256")
        batch_op.drop_index("ix_benchmark_runs_configuration_label")
        batch_op.drop_index("ix_benchmark_runs_experiment_id")
        batch_op.drop_column("artifact_sha256")
        batch_op.drop_column("artifact_filename")
        batch_op.drop_column("configuration_label")
        batch_op.drop_column("experiment_id")
