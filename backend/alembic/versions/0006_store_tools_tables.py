"""Phase 3A store, order verification, tickets, and pending_actions tables.

Revision ID: 0006_store_tools_tables
Revises: 0005_usage_outcome
Create Date: 2026-12-11

"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0006_store_tools_tables"
down_revision: Union[str, Sequence[str], None] = "0005_usage_outcome"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "products",
        sa.Column("sku", sa.String(length=32), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("price_cents", sa.Integer(), nullable=False),
        sa.Column("stock_status", sa.String(length=32), nullable=False),
        sa.Column("stock_note", sa.Text(), nullable=True),
        sa.Column("restock_eta", sa.String(length=64), nullable=True),
        sa.PrimaryKeyConstraint("sku"),
    )

    op.create_table(
        "orders",
        sa.Column("order_id", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("placed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("dispatched_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("carrier", sa.String(length=64), nullable=True),
        sa.Column("tracking_number", sa.String(length=64), nullable=True),
        sa.Column("eta_start", sa.DateTime(timezone=True), nullable=True),
        sa.Column("eta_end", sa.DateTime(timezone=True), nullable=True),
        sa.Column("total_cents", sa.Integer(), nullable=False),
        sa.Column("pin_hash", sa.String(length=128), nullable=False),
        sa.Column("pin_salt", sa.String(length=64), nullable=False),
        sa.PrimaryKeyConstraint("order_id"),
    )

    op.create_table(
        "order_items",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("order_id", sa.String(length=32), nullable=False),
        sa.Column("sku", sa.String(length=32), nullable=False),
        sa.Column("product_name", sa.String(length=200), nullable=False),
        sa.Column("qty", sa.Integer(), nullable=False),
        sa.Column("unit_price_cents", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["order_id"], ["orders.order_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["sku"], ["products.sku"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_order_items_order_id", "order_items", ["order_id"])
    op.create_index("ix_order_items_sku", "order_items", ["sku"])

    op.create_table(
        "tickets",
        sa.Column("ticket_id", sa.String(length=32), nullable=False),
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("priority", sa.String(length=16), nullable=False, server_default="normal"),
        sa.Column("summary_redacted", sa.Text(), nullable=False),
        sa.Column("order_id", sa.String(length=32), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="open"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("ticket_id"),
    )
    op.create_index("ix_tickets_session_id", "tickets", ["session_id"])
    op.create_index("ix_tickets_order_id", "tickets", ["order_id"])

    op.create_table(
        "pending_actions",
        sa.Column("token_id", sa.String(length=64), nullable=False),
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("action", sa.String(length=64), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("token_id"),
    )
    op.create_index("ix_pending_actions_session_id", "pending_actions", ["session_id"])

    op.create_table(
        "order_verifications",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("order_id", sa.String(length=32), nullable=False),
        sa.Column("verified_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id", ], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_order_verifications_session_id", "order_verifications", ["session_id"])
    op.create_index("ix_order_verifications_order_id", "order_verifications", ["order_id"])
    op.create_index("ix_order_verif_session_order", "order_verifications", ["session_id", "order_id"])

    op.create_table(
        "verification_attempts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("order_id", sa.String(length=32), nullable=False),
        sa.Column("ip_hash", sa.String(length=64), nullable=False),
        sa.Column("success", sa.Boolean(), nullable=False),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_verification_attempts_session_id", "verification_attempts", ["session_id"])
    op.create_index("ix_verification_attempts_order_id", "verification_attempts", ["order_id"])
    op.create_index("ix_verification_attempts_at", "verification_attempts", ["at"])


def downgrade() -> None:
    op.drop_index("ix_verification_attempts_at", table_name="verification_attempts")
    op.drop_index("ix_verification_attempts_order_id", table_name="verification_attempts")
    op.drop_index("ix_verification_attempts_session_id", table_name="verification_attempts")
    op.drop_table("verification_attempts")

    op.drop_index("ix_order_verif_session_order", table_name="order_verifications")
    op.drop_index("ix_order_verifications_order_id", table_name="order_verifications")
    op.drop_index("ix_order_verifications_session_id", table_name="order_verifications")
    op.drop_table("order_verifications")

    op.drop_index("ix_pending_actions_session_id", table_name="pending_actions")
    op.drop_table("pending_actions")

    op.drop_index("ix_tickets_order_id", table_name="tickets")
    op.drop_index("ix_tickets_session_id", table_name="tickets")
    op.drop_table("tickets")

    op.drop_index("ix_order_items_sku", table_name="order_items")
    op.drop_index("ix_order_items_order_id", table_name="order_items")
    op.drop_table("order_items")

    op.drop_table("orders")
    op.drop_table("products")
