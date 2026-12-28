"""Allow QUEUED status in benchmark_runs.status check constraint.

Revision ID: 0002_add_queued_benchmark_status
Revises: 0001_initial_schema
Create Date: 2026-12-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_add_queued_benchmark_status"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("benchmark_runs", recreate="always") as batch_op:
        batch_op.drop_constraint("ck_benchmark_runs_status", type_="check")
        batch_op.create_check_constraint(
            "ck_benchmark_runs_status",
            sa.text("status IN ('PENDING','QUEUED','RUNNING','COMPLETED','FAILED','CANCELLED')"),
        )


def downgrade() -> None:
    op.execute(sa.text("UPDATE benchmark_runs SET status = 'PENDING' WHERE status = 'QUEUED'"))
    with op.batch_alter_table("benchmark_runs", recreate="always") as batch_op:
        batch_op.drop_constraint("ck_benchmark_runs_status", type_="check")
        batch_op.create_check_constraint(
            "ck_benchmark_runs_status",
            sa.text("status IN ('PENDING','RUNNING','COMPLETED','FAILED','CANCELLED')"),
        )
