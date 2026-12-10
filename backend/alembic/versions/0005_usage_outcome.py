"""Phase 3.0 usage_log outcome and user_message_id columns.

Revision ID: 0005_usage_outcome
Revises: 0004_usage_queue_metrics
Create Date: 2026-12-10

"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0005_usage_outcome"
down_revision: Union[str, Sequence[str], None] = "0004_usage_queue_metrics"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("usage_log", sa.Column("outcome", sa.String(length=16), nullable=True))
    op.add_column("usage_log", sa.Column("user_message_id", sa.String(length=64), nullable=True))


def downgrade() -> None:
    op.drop_column("usage_log", "user_message_id")
    op.drop_column("usage_log", "outcome")
