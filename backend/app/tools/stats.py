"""CLI tool: python -m app.tools.stats — prints today's usage_log summary, outcomes, and deflected keywords."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select

from app.config import get_database_url
from app.db import create_db_engine, create_session_factory
from app.models import Message, UsageLog
from app.outcomes import extract_deflected_keywords


def main() -> int:
    database_url = get_database_url()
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
        deflected_msg_ids = [
            r.user_message_id
            for r in rows
            if r.outcome == "refused" and r.user_message_id
        ]
        deflected_texts: list[str] = []
        if deflected_msg_ids:
            deflected_texts = list(
                db.execute(
                    select(Message.content).where(
                        Message.id.in_(deflected_msg_ids),
                        Message.role == "user",
                    )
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

    context_count = sum(1 for r in rows if r.mode == "context")
    no_context_count = sum(1 for r in rows if r.mode == "no_context")
    total_embed_calls = sum(r.embed_calls or 0 for r in rows)
    top_scores = [r.retrieval_top_score for r in rows if r.retrieval_top_score is not None]
    avg_top_score = (sum(top_scores) / len(top_scores)) if top_scores else 0.0
    embed_fallbacks = sum(
        1
        for r in rows
        if r.mode == "no_context" and r.retrieval_top_score is None
    )

    outcome_counts = {
        k: sum(1 for r in rows if r.outcome == k)
        for k in ("answered", "clarified", "refused", "blocked", "error")
    }
    top_keywords = extract_deflected_keywords(deflected_texts, top_n=10)

    print("=== DMax Assistant Daily Usage Stats (UTC Today) ===")
    print(f"Requests:        {total_requests}")
    print(f"Input tokens:    {total_input_tokens}")
    print(f"Output tokens:   {total_output_tokens}")
    print(f"Total tokens:    {total_input_tokens + total_output_tokens}")
    print(f"429 count:       {count_429}")
    print(f"Errors:          {count_errors}")
    print(f"Flagged count:   {count_flagged}")
    print(f"Avg latency ms:  {avg_latency:.1f}")
    print(f"Context mode:    {context_count}")
    print(f"No-context mode: {no_context_count}")
    print(f"Embedding calls: {total_embed_calls}")
    print(f"Avg top score:   {avg_top_score:.4f}")
    print(f"Embed fallbacks: {embed_fallbacks}")
    print(
        "Outcomes:        "
        + " ".join(f"{k}={outcome_counts[k]}" for k in ("answered", "clarified", "refused", "blocked", "error"))
    )
    print("Top deflected keywords:")
    if top_keywords:
        for idx, (kw, cnt) in enumerate(top_keywords, start=1):
            print(f"  {idx:2d}. {kw} ({cnt})")
    else:
        print("  (none)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
