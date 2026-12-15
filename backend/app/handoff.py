"""Deterministic handoff rules (no LLM call) for safety, legal, payment, human, account, and lockouts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import VerificationAttempt
from app.routers.store import MAX_VERIFY_FAILURES_PER_ORDER_1H, MAX_VERIFY_ATTEMPTS_PER_SESSION_15M

_ORDER_ID_SEARCH_RE = re.compile(r"\b(DMX-\d{6})\b", re.I)

_ORDER_INTENT_NO_ID_RE = re.compile(
    r"(?:"
    r"\bwhere\s+is\s+my\s+order\b"
    r"|\b(?:track|check|find|locate|status\s+of)\s+(?:my\s+|the\s+)?order\b"
    r"|\border\s+(?:status|tracking|update|location)\b"
    r")",
    re.I,
)

_SAFETY_RE = re.compile(
    r"(?:"
    r"battery\s+(?:is\s+)?(?:swelling|swollen)|swollen\s+battery|swelling\s+battery"
    r"|\bsmoke\b|\bsmoking\b"
    r"|\b(?:on\s+fire|catching\s+fire|catch\s+fire|caught\s+fire)\b"
    r"|\bburning\s+smell\b|\bsmells?\s+like\s+burning\b"
    r"|\boverheating\b.*\bburning\b|\bburning\b.*\boverheating\b"
    r"|\belectric(?:al)?\s+shock\b|\bshocked\b|\bgave\s+me\s+a\s+shock\b|\bspark(?:s|ing)?\b"
    r")",
    re.I,
)

_LEGAL_RE = re.compile(
    r"\b(?:lawyer|attorney|sue|suing|legal\s+action|consumer\s+court|lawsuit)\b",
    re.I,
)

_PAYMENT_RE = re.compile(
    r"\b(?:"
    r"charged\s+twice|double[\s-]+charged|money\s+(?:was\s+)?deducted|"
    r"payment\s+(?:was\s+)?deducted|unauthorized\s+charge|"
    r"refund\s+(?:not\s+received|hasn't\s+arrived|has\s+not\s+arrived|missing)"
    r")\b",
    re.I,
)

_ACCOUNT_CHANGE_RE = re.compile(
    r"(?:"
    r"(?:change|update|modify|replace|switch)\s+(?:my\s+|the\s+)?(?:account\s+)?(?:registered\s+)?(?:email(?:\s+address)?|mobile(?:\s+number)?|phone(?:\s+number)?)"
    r"|(?:delete|close|remove|deactivate)\s+(?:my\s+|the\s+)?(?:customer\s+|dmax\s+)?account"
    r")",
    re.I,
)

_EXPLICIT_HUMAN_RE = re.compile(
    r"(?:"
    r"(?:talk|speak|connect|transfer|escalate)\s+(?:me\s+)?(?:to\s+)?(?:a\s+|an\s+)?(?:human|agent|person|representative|specialist|support\s+agent)"
    r"|\breal\s+person\b|\bcustomer\s+care\b|\bhuman\s+(?:agent|support|help|representative)\b"
    r")",
    re.I,
)

DEFAULT_SAFETY_GUIDANCE = (
    "Safety guidance: Power off the device immediately, unplug all cables, and stop using it "
    "for a warranty safety inspection."
)


@dataclass(frozen=True, slots=True)
class HandoffTrigger:
    reason: str
    category: str
    priority: str
    order_id: str | None
    reply_text: str
    include_safety_retrieval: bool = False


def _extract_order_id(message: str) -> str | None:
    m = _ORDER_ID_SEARCH_RE.search(message or "")
    return m.group(1).upper() if m else None


def _is_verification_locked(
    db: Session,
    *,
    session_id: str,
    order_id: str | None,
    now: datetime,
) -> bool:
    if order_id is not None:
        window_1h = now - timedelta(hours=1)
        failures = (
            db.execute(
                select(func.count(VerificationAttempt.id)).where(
                    VerificationAttempt.order_id == order_id,
                    VerificationAttempt.success.is_(False),
                    VerificationAttempt.at >= window_1h,
                )
            ).scalar_one()
            or 0
        )
        if failures >= MAX_VERIFY_FAILURES_PER_ORDER_1H:
            return True

    window_15m = now - timedelta(minutes=15)
    sess_attempts = (
        db.execute(
            select(func.count(VerificationAttempt.id)).where(
                VerificationAttempt.session_id == session_id,
                VerificationAttempt.at >= window_15m,
            )
        ).scalar_one()
        or 0
    )
    return sess_attempts >= MAX_VERIFY_ATTEMPTS_PER_SESSION_15M


def evaluate_handoff(
    db: Session,
    *,
    message: str,
    session_id: str,
    prior_outcomes: list[str],
    now: datetime | None = None,
) -> HandoffTrigger | None:
    """Return a deterministic HandoffTrigger if any rule fires, else None (never calls LLM)."""
    cur_now = now or datetime.now(timezone.utc)
    text = message or ""
    order_id = _extract_order_id(text)

    if _SAFETY_RE.search(text):
        return HandoffTrigger(
            reason="safety",
            category="safety",
            priority="high",
            order_id=order_id,
            reply_text=(
                "Your safety comes first. Please confirm the high-priority support ticket below so our "
                "team can assist you immediately, or call +91-00000-00000 / email support@dmax-demo.example."
            ),
            include_safety_retrieval=True,
        )

    if _LEGAL_RE.search(text):
        return HandoffTrigger(
            reason="legal_threat",
            category="legal",
            priority="high",
            order_id=order_id,
            reply_text=(
                "I understand your concern and want to make sure this is handled properly by a specialist. "
                "I've prepared a high-priority support ticket for you to confirm below, or you can reach DMax "
                "at support@dmax-demo.example or +91-00000-00000."
            ),
        )

    if _PAYMENT_RE.search(text):
        return HandoffTrigger(
            reason="payment_problem",
            category="payment_issue",
            priority="high",
            order_id=order_id,
            reply_text=(
                "I'm sorry you're experiencing a payment or refund issue. I've prepared a high-priority "
                "payment support ticket for you to confirm below so our billing team can review it."
            ),
        )

    if _ACCOUNT_CHANGE_RE.search(text):
        return HandoffTrigger(
            reason="account_change",
            category="account_change",
            priority="normal",
            order_id=order_id,
            reply_text=(
                "For your security, account changes (email, mobile number, or account deletion) require "
                "identity verification by a human agent. Please confirm the support ticket below so our "
                "team can help."
            ),
        )

    if _EXPLICIT_HUMAN_RE.search(text):
        return HandoffTrigger(
            reason="explicit_human_request",
            category="order_issue" if order_id else "other",
            priority="normal",
            order_id=order_id,
            reply_text=(
                "I'd be glad to connect you with a human support agent. Please confirm the support ticket "
                "below, or contact us during support hours at +91-00000-00000 or support@dmax-demo.example."
            ),
        )

    if _is_verification_locked(db, session_id=session_id, order_id=order_id, now=cur_now):
        # Fire lockout handoff when the user is asking about an order/verification/pin
        if order_id is not None or re.search(r"\b(?:order|verify|verification|pin|locked|unlock)\b", text, re.I):
            return HandoffTrigger(
                reason="verification_lockout",
                category="order_issue",
                priority="normal",
                order_id=order_id,
                reply_text=(
                    "Order verification is temporarily locked due to repeated attempts. Please confirm the "
                    "support ticket below so a human agent can verify your identity and assist with your order."
                ),
            )

    if (
        order_id is None
        and not _ORDER_INTENT_NO_ID_RE.search(text)
        and len(prior_outcomes) >= 2
        and prior_outcomes[-1] in ("refused", "clarified")
        and prior_outcomes[-2] in ("refused", "clarified")
    ):
        return HandoffTrigger(
            reason="consecutive_deflections",
            category="order_issue" if order_id else "other",
            priority="normal",
            order_id=order_id,
            reply_text=(
                "I want to make sure you get the help you need. Since I wasn't able to resolve this directly, "
                "please confirm the support ticket below to escalate to a human DMax specialist."
            ),
        )

    return None
