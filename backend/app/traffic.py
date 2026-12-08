"""In-memory traffic control: token-bucket rate limits, daily cap (Pacific time), concurrency semaphore."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.models import UsageLog

PRE_PROVIDER_REJECTION_STATUSES = ("rate_limited", "budget_exceeded", "daily_cap")


def _pacific_tz():
    try:
        return ZoneInfo("America/Los_Angeles")
    except ZoneInfoNotFoundError:
        return timezone(timedelta(hours=-8))


@dataclass
class _Bucket:
    tokens: float
    last_refill: float


class TokenBucketLimiter:
    """In-memory token-bucket rate limiter keyed by arbitrary string (session_id or IP)."""

    def __init__(self, rate_per_min: int) -> None:
        self.capacity = float(max(1, rate_per_min))
        self.refill_per_sec = self.capacity / 60.0
        self._buckets: dict[str, _Bucket] = {}

    def allow(self, key: str, now: float | None = None) -> tuple[bool, int]:
        ts = now if now is not None else time.monotonic()
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket(tokens=self.capacity, last_refill=ts)
            self._buckets[key] = bucket
        else:
            elapsed = max(0.0, ts - bucket.last_refill)
            bucket.tokens = min(self.capacity, bucket.tokens + elapsed * self.refill_per_sec)
            bucket.last_refill = ts

        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return True, 0

        needed = 1.0 - bucket.tokens
        retry_after = max(1, math.ceil(needed / self.refill_per_sec))
        return False, retry_after


class DailyRequestCap:
    """Global daily request counter resetting at midnight Pacific Time, seeded from usage_log."""

    def __init__(self, cap: int, session_factory: sessionmaker[Session] | None = None) -> None:
        self.cap = max(1, cap)
        self._tz = _pacific_tz()
        self._session_factory = session_factory
        self._current_day: str = ""
        self._count: int = 0

    def _today_pt(self, now: datetime | None = None) -> tuple[str, datetime]:
        dt = (now or datetime.now(timezone.utc)).astimezone(self._tz)
        return dt.strftime("%Y-%m-%d"), dt

    def _load_count_from_db(self, pt_midnight_utc: datetime) -> int:
        if self._session_factory is None:
            return 0
        with self._session_factory() as db:
            row = db.execute(
                select(
                    func.count(UsageLog.id),
                    func.coalesce(func.sum(UsageLog.embed_calls), 0),
                ).where(
                    UsageLog.created_at >= pt_midnight_utc,
                    UsageLog.status.notin_(PRE_PROVIDER_REJECTION_STATUSES),
                )
            ).one()
            return int(row[0] or 0) + int(row[1] or 0)

    def record_extra_calls(self, count: int) -> None:
        """Account additional provider calls (such as query embeddings) against today's cap."""
        if count > 0:
            self._count += count

    def allow(self, now: datetime | None = None) -> tuple[bool, int]:
        day_str, dt = self._today_pt(now)
        if day_str != self._current_day:
            pt_midnight_utc = dt.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(
                timezone.utc
            )
            self._count = self._load_count_from_db(pt_midnight_utc)
            self._current_day = day_str

        if self._count < self.cap:
            self._count += 1
            return True, 0

        tomorrow = (dt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        retry_after = max(1, math.ceil((tomorrow - dt).total_seconds()))
        return False, retry_after


class TrafficController:
    """Coordinates per-session, per-IP rate limits, global daily cap, and LLM concurrency."""

    def __init__(
        self,
        rate_limit_per_min: int,
        global_daily_cap: int,
        max_concurrent_llm_calls: int,
        session_factory: sessionmaker[Session] | None = None,
    ) -> None:
        self.session_limiter = TokenBucketLimiter(rate_limit_per_min)
        self.ip_limiter = TokenBucketLimiter(rate_limit_per_min)
        self.daily_cap = DailyRequestCap(global_daily_cap, session_factory=session_factory)
        self.llm_semaphore = asyncio.Semaphore(max(1, max_concurrent_llm_calls))
