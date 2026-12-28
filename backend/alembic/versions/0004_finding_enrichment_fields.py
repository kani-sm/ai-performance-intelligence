"""Add nullable diagnostic enrichment columns to bottleneck_findings.

Revision ID: 0004_finding_enrichment_fields
Revises: 0003_experiment_artifact_fields
Create Date: 2026-12-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_finding_enrichment_fields"
down_revision: str | None = "0003_experiment_artifact_fields"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("bottleneck_findings") as batch_op:
        batch_op.add_column(sa.Column("alternative_explanations", sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column("suggested_next_measurement", sa.Text(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("bottleneck_findings") as batch_op:
        batch_op.drop_column("suggested_next_measurement")
        batch_op.drop_column("alternative_explanations")
