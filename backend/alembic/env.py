"""Alembic environment configuration."""

from __future__ import annotations

from logging.config import fileConfig
import logging

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.config import get_database_url, resolve_database_url
from app.db import Base, ensure_sqlite_parent_dir
import app.models  # noqa: F401  -- ensure models are registered on Base.metadata

config = context.config

if config.config_file_name is not None and not getattr(logging.getLogger(), "_dmax_configured", False):
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# If caller (e.g. pytest) didn't override sqlalchemy.url from alembic.ini default,
# resolve it via app.config so app and Alembic always share the exact same DB path.
configured_url = config.get_main_option("sqlalchemy.url")
if not configured_url or configured_url == "sqlite:///data/dmax_support.db":
    active_url = get_database_url()
else:
    active_url = resolve_database_url(configured_url)

config.set_main_option("sqlalchemy.url", active_url)
ensure_sqlite_parent_dir(active_url)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
