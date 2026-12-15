"""Passive, allowlist-based structured latency instrumentation for chat requests."""

from __future__ import annotations

import contextvars
import json
import logging
import time
import uuid
from datetime import datetime, timezone

from app.security import redact_secrets

latency_logger = logging.getLogger("app.latency")

ALLOWED_LATENCY_FIELDS: frozenset[str] = frozenset({
    "event",
    "correlation_id",
    "stage",
    "duration_ms",
    "total_duration_ms",
    "status",
    "timestamp",
    "error_category",
    "invocation_index",
})

ALLOWED_STAGES: frozenset[str] = frozenset({
    "embedding",
    "retrieval",
    "model_call",
    "tool_execution",
    "total_request",
})

ALLOWED_STATUSES: frozenset[str] = frozenset({"success", "failure"})

ALLOWED_ERROR_CATEGORIES: frozenset[str] = frozenset({
    "rate_limit",
    "timeout_or_network",
    "auth_error",
    "safety_blocked",
    "vector_store_locked",
    "embedding_error",
    "retrieval_error",
    "tool_timeout",
    "tool_error",
    "client_disconnected",
    "output_blocked",
    "budget_exceeded",
    "http_error",
    "queue_timeout",
    "model_error",
    "internal_error",
    "unexpected_error",
})

_latency_tracker_var: contextvars.ContextVar[LatencyTracker | None] = contextvars.ContextVar(
    "latency_tracker", default=None
)


def get_latency_tracker() -> LatencyTracker | None:
    """Return the active request's LatencyTracker, if any."""
    return _latency_tracker_var.get()


def set_latency_tracker(tracker: LatencyTracker | None) -> contextvars.Token[LatencyTracker | None]:
    """Bind a LatencyTracker to the current context."""
    return _latency_tracker_var.set(tracker)


def reset_latency_tracker(token: contextvars.Token[LatencyTracker | None]) -> None:
    """Restore the previous LatencyTracker context binding (idempotent on repeated resets)."""
    try:
        _latency_tracker_var.reset(token)
    except (ValueError, RuntimeError):
        _latency_tracker_var.set(None)


def _normalize_error_category(error_category: str | None) -> str | None:
    if error_category is None:
        return None
    if error_category in ALLOWED_ERROR_CATEGORIES:
        return error_category
    return "unexpected_error"


class LatencyTracker:
    """Collects per-stage monotonic timings for a single chat request and emits allowlisted JSON logs."""

    def __init__(self, correlation_id: str | None = None) -> None:
        self.correlation_id: str = correlation_id or str(uuid.uuid4())
        self.request_start: float = time.perf_counter()
        self._records: list[dict[str, object]] = []
        self._tool_counter: int = 0
        self._flushed: bool = False

    def next_tool_index(self) -> int:
        """Return a 0-based invocation index for tool executions within this request."""
        idx = self._tool_counter
        self._tool_counter += 1
        return idx

    def record_stage(
        self,
        *,
        stage: str,
        duration_ms: float,
        status: str,
        error_category: str | None = None,
        invocation_index: int | None = None,
    ) -> None:
        """Record one completed or failed stage measurement."""
        if stage not in ALLOWED_STAGES:
            raise ValueError(f"Unsupported latency stage: {stage!r}")
        if status not in ALLOWED_STATUSES:
            raise ValueError(f"Unsupported latency status: {status!r}")

        safe_duration = round(max(0.0, float(duration_ms)), 3)
        safe_err = _normalize_error_category(error_category)
        entry: dict[str, object] = {
            "stage": stage,
            "duration_ms": safe_duration,
            "status": status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error_category": safe_err,
        }
        if invocation_index is not None:
            entry["invocation_index"] = int(invocation_index)
        self._records.append(entry)

    def flush(self, *, status: str, error_category: str | None = None) -> float:
        """Finalize total request duration and emit allowlisted structured timing logs."""
        if self._flushed:
            return 0.0
        self._flushed = True

        safe_status = status if status in ALLOWED_STATUSES else "failure"
        total_duration_ms = round(max(0.0, (time.perf_counter() - self.request_start) * 1000.0), 3)
        safe_err = _normalize_error_category(error_category)

        all_entries = list(self._records)
        all_entries.append(
            {
                "stage": "total_request",
                "duration_ms": total_duration_ms,
                "status": safe_status,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "error_category": safe_err,
            }
        )

        for entry in all_entries:
            raw_payload: dict[str, object] = {
                "event": "chat_latency",
                "correlation_id": self.correlation_id,
                "stage": entry["stage"],
                "duration_ms": entry["duration_ms"],
                "total_duration_ms": total_duration_ms,
                "status": entry["status"],
                "timestamp": entry["timestamp"],
                "error_category": entry["error_category"],
            }
            if "invocation_index" in entry:
                raw_payload["invocation_index"] = entry["invocation_index"]

            sanitized = {k: v for k, v in raw_payload.items() if k in ALLOWED_LATENCY_FIELDS}
            serialized = redact_secrets(json.dumps(sanitized, ensure_ascii=False, sort_keys=True))
            latency_logger.info(serialized)

        return total_duration_ms
