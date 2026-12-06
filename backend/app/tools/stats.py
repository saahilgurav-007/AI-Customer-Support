"""CLI tool: python -m app.tools.stats — prints today's usage_log summary."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import func, select

from app.db import create_db_engine, create_session_factory
from app.models import UsageLog


def main() -> int:
    backend_dir = Path(__file__).resolve().parent.parent.parent
    env_path = backend_dir / ".env"
    if env_path.exists():
        load_dotenv(env_path)

    database_url = os.environ.get("DATABASE_URL", "sqlite:///./dmax_support.db")
    engine = create_db_engine(database_url)
    session_factory = create_session_factory(engine)

    today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    with session_factory() as db:
        rows = (
            db.execute(
                select(UsageLog).where(UsageLog.created_at >= today_start)
            )
            .scalars()
            .all()
        )

    total_requests = len(rows)
    total_input_tokens = sum(r.input_tokens or 0 for r in rows)
    total_output_tokens = sum(r.output_tokens or 0 for r in rows)
    count_429 = sum(1 for r in rows if r.status in ("rate_limited", "budget_exceeded", "daily_cap"))
    count_errors = sum(1 for r in rows if r.status == "error")
    count_flagged = sum(1 for r in rows if r.flagged)
    latencies = [r.latency_ms for r in rows if r.latency_ms is not None]
    avg_latency = (sum(latencies) / len(latencies)) if latencies else 0.0

    print("=== DMax Assistant Daily Usage Stats (UTC Today) ===")
    print(f"Requests:        {total_requests}")
    print(f"Input tokens:    {total_input_tokens}")
    print(f"Output tokens:   {total_output_tokens}")
    print(f"Total tokens:    {total_input_tokens + total_output_tokens}")
    print(f"429 count:       {count_429}")
    print(f"Errors:          {count_errors}")
    print(f"Flagged count:   {count_flagged}")
    print(f"Avg latency ms:  {avg_latency:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
