"""Phase 4A staff users, sessions, login attempts, and audit log tables.

Revision ID: 0007_staff_auth_and_audit
Revises: 0006_store_tools_tables
Create Date: 2026-12-12

"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0007_staff_auth_and_audit"
down_revision: Union[str, Sequence[str], None] = "0006_store_tools_tables"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "staff_users",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("username", sa.String(length=64), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("password_hash", sa.String(length=128), nullable=False),
        sa.Column("password_salt", sa.String(length=64), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("disabled_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("username"),
    )
    op.create_index("ix_staff_users_username", "staff_users", ["username"], unique=True)

    op.create_table(
        "staff_sessions",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("staff_user_id", sa.String(length=64), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["staff_user_id"], ["staff_users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("token_hash"),
    )
    op.create_index("ix_staff_sessions_staff_user_id", "staff_sessions", ["staff_user_id"])
    op.create_index("ix_staff_sessions_token_hash", "staff_sessions", ["token_hash"], unique=True)

    op.create_table(
        "staff_login_attempts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("username", sa.String(length=64), nullable=False),
        sa.Column("ip_hash", sa.String(length=64), nullable=False),
        sa.Column("success", sa.Boolean(), nullable=False),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_staff_login_attempts_username", "staff_login_attempts", ["username"])
    op.create_index("ix_staff_login_attempts_ip_hash", "staff_login_attempts", ["ip_hash"])
    op.create_index("ix_staff_login_attempts_at", "staff_login_attempts", ["at"])

    op.create_table(
        "staff_audit_log",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("staff_user_id", sa.String(length=64), nullable=True),
        sa.Column("username", sa.String(length=64), nullable=True),
        sa.Column("event_type", sa.String(length=32), nullable=False),
        sa.Column("target_type", sa.String(length=32), nullable=True),
        sa.Column("target_id", sa.String(length=64), nullable=True),
        sa.Column("detail_json", sa.Text(), nullable=True),
        sa.Column("ip_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["staff_user_id"], ["staff_users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_staff_audit_log_staff_user_id", "staff_audit_log", ["staff_user_id"])
    op.create_index("ix_staff_audit_log_username", "staff_audit_log", ["username"])
    op.create_index("ix_staff_audit_log_event_type", "staff_audit_log", ["event_type"])
    op.create_index("ix_staff_audit_log_target_id", "staff_audit_log", ["target_id"])
    op.create_index("ix_staff_audit_log_created_at", "staff_audit_log", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_staff_audit_log_created_at", table_name="staff_audit_log")
    op.drop_index("ix_staff_audit_log_target_id", table_name="staff_audit_log")
    op.drop_index("ix_staff_audit_log_event_type", table_name="staff_audit_log")
    op.drop_index("ix_staff_audit_log_username", table_name="staff_audit_log")
    op.drop_index("ix_staff_audit_log_staff_user_id", table_name="staff_audit_log")
    op.drop_table("staff_audit_log")

    op.drop_index("ix_staff_login_attempts_at", table_name="staff_login_attempts")
    op.drop_index("ix_staff_login_attempts_ip_hash", table_name="staff_login_attempts")
    op.drop_index("ix_staff_login_attempts_username", table_name="staff_login_attempts")
    op.drop_table("staff_login_attempts")

    op.drop_index("ix_staff_sessions_token_hash", table_name="staff_sessions")
    op.drop_index("ix_staff_sessions_staff_user_id", table_name="staff_sessions")
    op.drop_table("staff_sessions")

    op.drop_index("ix_staff_users_username", table_name="staff_users")
    op.drop_table("staff_users")
