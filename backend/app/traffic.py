"""In-memory traffic control: token-bucket rate limits, async sliding-window limiters, daily cap, concurrency semaphore."""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.models import UsageLog

PRE_PROVIDER_REJECTION_STATUSES = ("rate_limited", "budget_exceeded", "daily_cap")


class LimiterWaitExceeded(Exception):
    """Raised when waiting in a sliding-window queue exceeds max_wait_seconds."""

    def __init__(self, retry_after: int) -> None:
        self.retry_after = max(1, retry_after)
        super().__init__(f"Queue max wait exceeded; retry after {self.retry_after}s")


@dataclass(slots=True)
class _Waiter:
    enqueued_at: float
    event: asyncio.Event = field(default_factory=asyncio.Event)
    cancelled: bool = False
    done: bool = False


@dataclass(slots=True)
class LimiterTicket:
    allowed: bool
    queued: bool
    estimated_wait: float
    retry_after: int
    _waiter: _Waiter | None = field(default=None, repr=False)


class AsyncSlidingWindowLimiter:
    """Process-wide async sliding-window rate limiter with strict FIFO queuing and max-wait fail-fast."""

    def __init__(
        self,
        rpm: int,
        max_wait_seconds: float,
        window_seconds: float = 60.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.rpm = max(1, rpm)
        self.max_wait_seconds = max(0.0, float(max_wait_seconds))
        self.window_seconds = max(0.01, float(window_seconds))
        self._clock = clock or time.monotonic
        self._timestamps: deque[float] = deque()
        self._waiters: deque[_Waiter] = deque()
        self._lock = asyncio.Lock()

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def _estimate_wait_locked(self, now: float, extra_ahead: int | None = None) -> float:
        """Project exact wait seconds for a request behind existing FIFO waiters."""
        ahead = len(self._waiters) if extra_ahead is None else extra_ahead
        sim = deque(self._timestamps)
        grant_time = now
        for _ in range(ahead + 1):
            if len(sim) < self.rpm:
                grant_time = now
            else:
                grant_time = max(now, sim.popleft() + self.window_seconds)
            sim.append(grant_time)
        return max(0.0, grant_time - now)

    def _remove_waiter_locked(self, waiter: _Waiter) -> None:
        if waiter.done:
            return
        waiter.done = True
        try:
            self._waiters.remove(waiter)
        except ValueError:
            pass
        if self._waiters:
            self._waiters[0].event.set()

    async def acquire_or_queue(self) -> LimiterTicket:
        """Acquire a slot immediately, fail fast if wait > max_wait, or reserve a FIFO queue position."""
        async with self._lock:
            now = self._clock()
            self._prune_locked(now)
            estimated_wait = self._estimate_wait_locked(now)

            if estimated_wait == 0.0 and not self._waiters and len(self._timestamps) < self.rpm:
                self._timestamps.append(now)
                return LimiterTicket(
                    allowed=True,
                    queued=False,
                    estimated_wait=0.0,
                    retry_after=0,
                )

            if estimated_wait > self.max_wait_seconds:
                retry_after = max(1, math.ceil(estimated_wait))
                return LimiterTicket(
                    allowed=False,
                    queued=False,
                    estimated_wait=estimated_wait,
                    retry_after=retry_after,
                )

            waiter = _Waiter(enqueued_at=now)
            self._waiters.append(waiter)
            return LimiterTicket(
                allowed=True,
                queued=True,
                estimated_wait=estimated_wait,
                retry_after=0,
                _waiter=waiter,
            )

    async def wait_for_ticket(self, ticket: LimiterTicket) -> int:
        """Wait in FIFO order for a queued ticket; returns wait duration in milliseconds."""
        if not ticket.queued or ticket._waiter is None:
            return 0
        waiter = ticket._waiter
        try:
            while True:
                async with self._lock:
                    if waiter.cancelled:
                        raise asyncio.CancelledError()
                    now = self._clock()
                    self._prune_locked(now)

                    if (
                        self._waiters
                        and self._waiters[0] is waiter
                        and len(self._timestamps) < self.rpm
                    ):
                        self._waiters.popleft()
                        waiter.done = True
                        self._timestamps.append(now)
                        if self._waiters:
                            self._waiters[0].event.set()
                        return int(max(0.0, now - waiter.enqueued_at) * 1000)

                    elapsed = now - waiter.enqueued_at
                    if elapsed >= self.max_wait_seconds:
                        try:
                            pos = list(self._waiters).index(waiter)
                        except ValueError:
                            pos = 0
                        remaining_wait = self._estimate_wait_locked(now, extra_ahead=pos)
                        self._remove_waiter_locked(waiter)
                        raise LimiterWaitExceeded(retry_after=max(1, math.ceil(remaining_wait)))

                    deadline = waiter.enqueued_at + self.max_wait_seconds
                    if self._waiters and self._waiters[0] is waiter and len(self._timestamps) >= self.rpm:
                        slot_ready = self._timestamps[0] + self.window_seconds
                        target = min(deadline, slot_ready)
                    else:
                        target = deadline

                    sleep_for = max(0.001, target - now)
                    waiter.event.clear()

                try:
                    await asyncio.wait_for(waiter.event.wait(), timeout=sleep_for)
                except asyncio.TimeoutError:
                    pass
        except BaseException:
            async with self._lock:
                self._remove_waiter_locked(waiter)
            raise

    async def cancel(self, ticket: LimiterTicket | None) -> None:
        """Cancel a queued ticket if not yet granted."""
        if ticket is None or not ticket.queued or ticket._waiter is None:
            return
        async with self._lock:
            ticket._waiter.cancelled = True
            self._remove_waiter_locked(ticket._waiter)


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

    def release(self, count: int = 1) -> None:
        """Roll back reserved calls when a request is rejected pre-provider."""
        if count > 0:
            self._count = max(0, self._count - count)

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
    """Coordinates per-session, per-IP rate limits, global RPM limiters, daily cap, and LLM concurrency."""

    def __init__(
        self,
        rate_limit_per_min: int,
        global_daily_cap: int,
        max_concurrent_llm_calls: int,
        gemini_rpm: int = 10,
        gemini_embed_rpm: int = 40,
        gemini_queue_max_wait_seconds: float = 20.0,
        session_factory: sessionmaker[Session] | None = None,
    ) -> None:
        self.session_limiter = TokenBucketLimiter(rate_limit_per_min)
        self.ip_limiter = TokenBucketLimiter(rate_limit_per_min)
        self.gen_limiter = AsyncSlidingWindowLimiter(
            rpm=gemini_rpm,
            max_wait_seconds=gemini_queue_max_wait_seconds,
        )
        self.embed_limiter = AsyncSlidingWindowLimiter(
            rpm=gemini_embed_rpm,
            max_wait_seconds=gemini_queue_max_wait_seconds,
        )
        self.daily_cap = DailyRequestCap(global_daily_cap, session_factory=session_factory)
        self.llm_semaphore = asyncio.Semaphore(max(1, max_concurrent_llm_calls))
