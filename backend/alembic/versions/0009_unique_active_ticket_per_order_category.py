"""Enforce unique active support ticket per (order_id, category).

Revision ID: 0009_unique_active_ticket
Revises: 0008_uploaded_documents
Create Date: 2026-12-14

"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0009_unique_active_ticket"
down_revision: Union[str, Sequence[str], None] = "0008_uploaded_documents"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_index(
        "uq_tickets_active_order_category",
        "tickets",
        ["order_id", "category"],
        unique=True,
        sqlite_where=sa.text("order_id IS NOT NULL AND status NOT IN ('closed', 'resolved')"),
    )


def downgrade() -> None:
    op.drop_index("uq_tickets_active_order_category", table_name="tickets")
