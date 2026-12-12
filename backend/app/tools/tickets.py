"""Local admin CLI for support tickets: python -m app.tools.tickets [list|show|close]."""

from __future__ import annotations

import argparse
import sys

from sqlalchemy import select

from app.config import get_database_url
from app.db import create_db_engine, create_session_factory, ensure_database_migrated
from app.logging_config import setup_logging
from app.models import Ticket


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local admin CLI for DMax support tickets.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List support tickets.")
    p_list.add_argument(
        "--status",
        choices=["open", "in_progress", "resolved", "closed"],
        default=None,
        help="Filter by status.",
    )

    p_show = sub.add_parser("show", help="Show a single support ticket.")
    p_show.add_argument("ticket_id", help="Ticket ID (e.g. DMX-T-000001).")

    p_close = sub.add_parser("close", help="Close a support ticket.")
    p_close.add_argument("ticket_id", help="Ticket ID (e.g. DMX-T-000001).")

    args = parser.parse_args(argv)
    setup_logging()
    db_url = get_database_url()
    engine = create_db_engine(db_url)
    ensure_database_migrated(engine, db_url)
    session_factory = create_session_factory(engine)

    try:
        with session_factory() as db:
            if args.cmd == "list":
                stmt = select(Ticket).order_by(Ticket.created_at.desc())
                if args.status:
                    stmt = stmt.where(Ticket.status == args.status)
                rows = db.execute(stmt).scalars().all()
                if not rows:
                    print("No tickets found.")
                    return 0
                for t in rows:
                    print(
                        f"{t.ticket_id}  status={t.status}  priority={t.priority}  "
                        f"category={t.category}  order_id={t.order_id or '-'}  created={t.created_at.isoformat()}"
                    )
                return 0

            if args.cmd == "show":
                t = db.get(Ticket, args.ticket_id.strip().upper())
                if t is None:
                    print(f"Ticket not found: {args.ticket_id}", file=sys.stderr)
                    return 1
                print(f"Ticket ID: {t.ticket_id}")
                print(f"Status:    {t.status}")
                print(f"Category:  {t.category}")
                print(f"Priority:  {t.priority}")
                print(f"Order ID:  {t.order_id or '-'}")
                print(f"Created:   {t.created_at.isoformat()}")
                print(f"Summary:   {t.summary_redacted}")
                return 0

            if args.cmd == "close":
                t = db.get(Ticket, args.ticket_id.strip().upper())
                if t is None:
                    print(f"Ticket not found: {args.ticket_id}", file=sys.stderr)
                    return 1
                t.status = "closed"
                db.commit()
                print(f"Closed ticket {t.ticket_id}")
                return 0
    finally:
        engine.dispose()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
