"""Order PIN verification and signed pending-action confirmation/cancellation endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from app.auth import require_active_session
from app.models import (
    ACTIVE_TICKET_CLOSED_STATUSES,
    Order,
    OrderVerification,
    PendingAction,
    Ticket,
    VerificationAttempt,
)
from app.security import (
    ActionTokenError,
    hash_ip,
    hash_pin,
    redact_pii,
    verify_action_token,
    verify_pin,
)
from app.store_tools import MAX_TICKETS_PER_SESSION_PER_HOUR, has_active_order_verification

logger = logging.getLogger(__name__)
router = APIRouter()

_ORDER_ID_RE = re.compile(r"^DMX-\d{6}$")
_PIN_RE = re.compile(r"^\d{6}$")

# Precomputed dummy scrypt target so nonexistent-order checks match real-order timing.
_DUMMY_PIN_HASH, _DUMMY_PIN_SALT = hash_pin("000000", salt_hex="00" * 16)

MAX_VERIFY_ATTEMPTS_PER_SESSION_15M = 5
MAX_VERIFY_FAILURES_PER_ORDER_1H = 10
ORDER_VERIFICATION_TTL_MINUTES = 30
VERIFY_FAILURE_JITTER_RANGE: tuple[float, float] = (0.05, 0.15)


class OrderVerifyRequest(BaseModel):
    order_id: str = Field(..., min_length=1, max_length=32)
    pin: str = Field(..., min_length=1, max_length=16)


class ActionTokenRequest(BaseModel):
    token: str = Field(..., min_length=1, max_length=512)


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def _lockout_response(detail: str, retry_after: int) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"detail": detail, "retry_after": retry_after},
        headers={"Retry-After": str(retry_after)},
    )


@router.post("/api/orders/verify")
async def verify_order(request: Request, body: OrderVerifyRequest):
    session_id, _ = require_active_session(request)
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    client_ip = request.client.host if request.client else "unknown"
    ip_hashed = hash_ip(client_ip, settings.SESSION_SECRET)

    normalized_order_id = body.order_id.strip().lstrip("#").upper()
    pin_candidate = body.pin.strip()
    now = datetime.now(timezone.utc)

    with session_factory() as db:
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
        if sess_attempts >= MAX_VERIFY_ATTEMPTS_PER_SESSION_15M:
            logger.warning("Order verification per-session limit reached: session_id=%s", session_id)
            return _lockout_response(
                "Too many verification attempts. Please wait before trying again.",
                retry_after=900,
            )

        window_1h = now - timedelta(hours=1)
        order_failures = (
            db.execute(
                select(func.count(VerificationAttempt.id)).where(
                    VerificationAttempt.order_id == normalized_order_id,
                    VerificationAttempt.success.is_(False),
                    VerificationAttempt.at >= window_1h,
                )
            ).scalar_one()
            or 0
        )
        if order_failures >= MAX_VERIFY_FAILURES_PER_ORDER_1H:
            logger.warning("Order verification locked out: order_id=%s", normalized_order_id)
            return _lockout_response(
                "Verification is temporarily locked for this order. Please contact support.",
                retry_after=3600,
            )

        format_ok = bool(_ORDER_ID_RE.match(normalized_order_id) and _PIN_RE.match(pin_candidate))
        order = db.get(Order, normalized_order_id) if format_ok else None

        if order is not None:
            verified = verify_pin(pin_candidate, order.pin_hash, order.pin_salt)
        else:
            # Constant-time dummy scrypt to prevent timing-based order enumeration
            verify_pin(pin_candidate or "000000", _DUMMY_PIN_HASH, _DUMMY_PIN_SALT)
            verified = False

        db.add(
            VerificationAttempt(
                session_id=session_id,
                order_id=normalized_order_id[:32],
                ip_hash=ip_hashed,
                success=verified,
                at=now,
            )
        )

        if verified and order is not None:
            expires_at = now + timedelta(minutes=ORDER_VERIFICATION_TTL_MINUTES)
            db.add(
                OrderVerification(
                    session_id=session_id,
                    order_id=order.order_id,
                    verified_at=now,
                    expires_at=expires_at,
                )
            )
            db.commit()
            logger.info("Order verification succeeded: session_id=%s order_id=%s", session_id, order.order_id)
            return {
                "verified": True,
                "order_id": order.order_id,
                "expires_at": expires_at.isoformat(),
            }

        db.commit()

    # Small random jitter on failure to obscure timing differences
    low_j, high_j = VERIFY_FAILURE_JITTER_RANGE
    if high_j > 0:
        await asyncio.sleep(random.uniform(low_j, high_j))
    logger.info("Order verification failed: session_id=%s", session_id)
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid order ID or PIN.",
    )


def _next_ticket_id(db) -> str:
    last_id = (
        db.execute(select(Ticket.ticket_id).order_by(Ticket.ticket_id.desc()).limit(1))
        .scalar_one_or_none()
    )
    if last_id and last_id.startswith("DMX-T-"):
        try:
            num = int(last_id.removeprefix("DMX-T-")) + 1
            return f"DMX-T-{num:06d}"
        except ValueError:
            pass
    count = db.execute(select(func.count(Ticket.ticket_id))).scalar_one() or 0
    return f"DMX-T-{count + 1:06d}"


def _find_active_duplicate_ticket(db, *, order_id: str, category: str) -> Ticket | None:
    return (
        db.execute(
            select(Ticket)
            .where(
                Ticket.order_id == order_id,
                Ticket.category == category,
                Ticket.status.notin_(ACTIVE_TICKET_CLOSED_STATUSES),
            )
            .order_by(Ticket.created_at.asc())
            .limit(1)
        )
        .scalar_one_or_none()
    )


def _duplicate_ticket_response(existing_open: Ticket) -> dict[str, object]:
    return {
        "status": "duplicate",
        "ticket_id": existing_open.ticket_id,
        "existing_ticket_id": existing_open.ticket_id,
        "category": existing_open.category,
        "priority": existing_open.priority,
        "order_id": existing_open.order_id,
        "summary": existing_open.summary_redacted,
        "message": (
            f"An open {existing_open.category} ticket ({existing_open.ticket_id}) "
            f"already exists for order {existing_open.order_id}."
        ),
    }


@router.post("/api/actions/confirm")
def confirm_action(request: Request, body: ActionTokenRequest):
    session_id, _ = require_active_session(request)
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    now = datetime.now(timezone.utc)

    try:
        claims = verify_action_token(
            body.token.strip(),
            expected_session_id=session_id,
            secret=settings.SESSION_SECRET,
            now=now,
        )
    except ActionTokenError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    with session_factory() as db:
        pending = db.get(PendingAction, claims.token_id)
        if pending is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Pending action not found.")
        if pending.session_id != session_id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Action belongs to another session.")
        if _as_utc(pending.expires_at) <= now:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Action token expired.")

        one_hour_ago = now - timedelta(hours=1)
        recent_tickets = (
            db.execute(
                select(func.count(Ticket.ticket_id)).where(
                    Ticket.session_id == session_id,
                    Ticket.created_at >= one_hour_ago,
                )
            ).scalar_one()
            or 0
        )
        if recent_tickets >= MAX_TICKETS_PER_SESSION_PER_HOUR:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Ticket creation limit reached (maximum 3 tickets per session per hour).",
                headers={"Retry-After": "3600"},
            )

        # Atomic single-use claim to prevent replay races
        upd = db.execute(
            update(PendingAction)
            .where(
                PendingAction.token_id == claims.token_id,
                PendingAction.session_id == session_id,
                PendingAction.used_at.is_(None),
            )
            .values(used_at=now)
        )
        if upd.rowcount != 1:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Action token has already been used or cancelled.",
            )

        if pending.action != "create_support_ticket":
            db.rollback()
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported action.")

        payload = json.loads(pending.payload_json)
        category = str(payload.get("category", "other"))
        order_id = payload.get("order_id")
        if order_id is not None:
            if not has_active_order_verification(
                db, session_id=session_id, order_id=str(order_id), now=now
            ):
                db.rollback()
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Order verification required for this order.",
                )
            existing_open = _find_active_duplicate_ticket(
                db, order_id=str(order_id), category=category
            )
            if existing_open is not None:
                db.commit()
                logger.info(
                    "Duplicate active ticket prevented: existing_ticket_id=%s category=%s order_id=%s",
                    existing_open.ticket_id,
                    existing_open.category,
                    existing_open.order_id,
                )
                return _duplicate_ticket_response(existing_open)

        summary_clean = redact_pii(str(payload.get("summary_redacted", ""))).strip()
        priority = str(payload.get("priority", "normal"))
        ticket: Ticket | None = None
        for attempt in range(3):
            candidate = Ticket(
                ticket_id=_next_ticket_id(db),
                session_id=session_id,
                category=category,
                priority=priority,
                summary_redacted=summary_clean,
                order_id=order_id,
                status="open",
                created_at=now,
            )
            db.add(candidate)
            try:
                db.commit()
                ticket = candidate
                break
            except IntegrityError:
                db.rollback()
                if order_id is not None:
                    existing_open = _find_active_duplicate_ticket(
                        db, order_id=str(order_id), category=category
                    )
                    if existing_open is not None:
                        db.execute(
                            update(PendingAction)
                            .where(
                                PendingAction.token_id == claims.token_id,
                                PendingAction.session_id == session_id,
                                PendingAction.used_at.is_(None),
                            )
                            .values(used_at=now)
                        )
                        db.commit()
                        logger.info(
                            "Duplicate active ticket prevented on constraint conflict: existing_ticket_id=%s category=%s order_id=%s",
                            existing_open.ticket_id,
                            existing_open.category,
                            existing_open.order_id,
                        )
                        return _duplicate_ticket_response(existing_open)
                if attempt == 2:
                    raise
                # Re-claim PendingAction before retrying ticket_id generation
                db.execute(
                    update(PendingAction)
                    .where(
                        PendingAction.token_id == claims.token_id,
                        PendingAction.session_id == session_id,
                        PendingAction.used_at.is_(None),
                    )
                    .values(used_at=now)
                )
        assert ticket is not None
        logger.info(
            "Support ticket confirmed: ticket_id=%s category=%s priority=%s",
            ticket.ticket_id,
            ticket.category,
            ticket.priority,
        )
        return {
            "status": "confirmed",
            "ticket_id": ticket.ticket_id,
            "category": ticket.category,
            "priority": ticket.priority,
            "order_id": ticket.order_id,
            "summary": ticket.summary_redacted,
        }


@router.post("/api/actions/cancel")
def cancel_action(request: Request, body: ActionTokenRequest):
    session_id, _ = require_active_session(request)
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    now = datetime.now(timezone.utc)

    try:
        claims = verify_action_token(
            body.token.strip(),
            expected_session_id=session_id,
            secret=settings.SESSION_SECRET,
            now=now,
        )
    except ActionTokenError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    with session_factory() as db:
        pending = db.get(PendingAction, claims.token_id)
        if pending is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Pending action not found.")
        if pending.session_id != session_id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Action belongs to another session.")

        upd = db.execute(
            update(PendingAction)
            .where(
                PendingAction.token_id == claims.token_id,
                PendingAction.session_id == session_id,
                PendingAction.used_at.is_(None),
            )
            .values(used_at=now)
        )
        if upd.rowcount != 1:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Action token has already been used or cancelled.",
            )
        db.commit()
        logger.info("Pending action cancelled: token_id=%s action=%s", claims.token_id, pending.action)
        return {"status": "cancelled", "action": pending.action}
