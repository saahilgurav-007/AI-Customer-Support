"""Phase 2B usage_log RAG telemetry columns.

Revision ID: 0003_usage_rag_columns
Revises: 0002_rag_tables
Create Date: 2026-12-08

"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0003_usage_rag_columns"
down_revision: Union[str, Sequence[str], None] = "0002_rag_tables"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("usage_log", sa.Column("mode", sa.String(length=16), nullable=True))
    op.add_column("usage_log", sa.Column("retrieval_top_score", sa.Float(), nullable=True))
    op.add_column("usage_log", sa.Column("retrieval_chunks", sa.Integer(), nullable=True))
    op.add_column("usage_log", sa.Column("embed_ms", sa.Integer(), nullable=True))
    op.add_column("usage_log", sa.Column("search_ms", sa.Integer(), nullable=True))
    op.add_column("usage_log", sa.Column("gen_ms", sa.Integer(), nullable=True))
    op.add_column(
        "usage_log",
        sa.Column("embed_calls", sa.Integer(), nullable=False, server_default="0"),
    )


def downgrade() -> None:
    op.drop_column("usage_log", "embed_calls")
    op.drop_column("usage_log", "gen_ms")
    op.drop_column("usage_log", "search_ms")
    op.drop_column("usage_log", "embed_ms")
    op.drop_column("usage_log", "retrieval_chunks")
    op.drop_column("usage_log", "retrieval_top_score")
    op.drop_column("usage_log", "mode")
