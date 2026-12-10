"""Phase 2B.4 usage_log queue_wait_ms and ttft_ms columns.

Revision ID: 0004_usage_queue_metrics
Revises: 0003_usage_rag_columns
Create Date: 2026-12-10

"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0004_usage_queue_metrics"
down_revision: Union[str, Sequence[str], None] = "0003_usage_rag_columns"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("usage_log", sa.Column("queue_wait_ms", sa.Integer(), nullable=True))
    op.add_column("usage_log", sa.Column("ttft_ms", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("usage_log", "ttft_ms")
    op.drop_column("usage_log", "queue_wait_ms")
