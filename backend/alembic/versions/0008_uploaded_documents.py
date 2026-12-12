"""Phase 4C.1 admin uploaded documents with approval workflow.

Revision ID: 0008_uploaded_documents
Revises: 0007_staff_auth_and_audit
Create Date: 2026-12-13

"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0008_uploaded_documents"
down_revision: Union[str, Sequence[str], None] = "0007_staff_auth_and_audit"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "uploaded_documents",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("title", sa.String(length=256), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="pending"),
        sa.Column("chunk_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("uploaded_by", sa.String(length=64), nullable=True),
        sa.Column("uploaded_by_username", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reviewed_by", sa.String(length=64), nullable=True),
        sa.Column("reviewed_by_username", sa.String(length=64), nullable=True),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_by", sa.String(length=64), nullable=True),
        sa.Column("revoked_by_username", sa.String(length=64), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["uploaded_by"], ["staff_users.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["reviewed_by"], ["staff_users.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["revoked_by"], ["staff_users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("title"),
        sa.UniqueConstraint("content_hash"),
    )
    op.create_index("ix_uploaded_documents_content_hash", "uploaded_documents", ["content_hash"], unique=True)
    op.create_index("ix_uploaded_documents_status", "uploaded_documents", ["status"])
    op.create_index("ix_uploaded_documents_uploaded_by", "uploaded_documents", ["uploaded_by"])
    op.create_index("ix_uploaded_documents_created_at", "uploaded_documents", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_uploaded_documents_created_at", table_name="uploaded_documents")
    op.drop_index("ix_uploaded_documents_uploaded_by", table_name="uploaded_documents")
    op.drop_index("ix_uploaded_documents_status", table_name="uploaded_documents")
    op.drop_index("ix_uploaded_documents_content_hash", table_name="uploaded_documents")
    op.drop_table("uploaded_documents")
