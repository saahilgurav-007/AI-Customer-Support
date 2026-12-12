"""Staff authentication, ticket management, and admin audit endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import uuid
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select, update

from app.auth import StaffPrincipal, require_staff_role
from app.models import StaffAuditLog, StaffLoginAttempt, StaffSession, StaffUser, Ticket
from app.security import (
    generate_staff_token,
    hash_ip,
    hash_password,
    hash_staff_token,
    verify_password,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/staff", tags=["staff"])

STAFF_SESSION_TTL_HOURS = 8
MAX_LOGIN_FAILURES_PER_ACCOUNT_15M = 5
MAX_LOGIN_FAILURES_PER_IP_15M = 10
LOGIN_LOCKOUT_SECONDS = 900
LOGIN_FAILURE_JITTER_RANGE: tuple[float, float] = (0.05, 0.15)

# Precomputed dummy scrypt target so nonexistent/disabled-user checks match real-user timing.
_DUMMY_PW_HASH, _DUMMY_PW_SALT = hash_password("dummy-staff-password-00", salt_hex="00" * 16)


class StaffLoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=256)


class TicketStatusUpdateRequest(BaseModel):
    status: Literal["open", "in_progress", "resolved", "closed"]


def _lockout_response(detail: str, retry_after: int) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"detail": detail, "retry_after": retry_after},
        headers={"Retry-After": str(retry_after)},
    )


def _record_audit(
    db,
    *,
    staff_user_id: str | None,
    username: str | None,
    event_type: str,
    ip_hash: str,
    target_type: str | None = None,
    target_id: str | None = None,
    detail: dict[str, str] | None = None,
    now: datetime | None = None,
) -> None:
    db.add(
        StaffAuditLog(
            staff_user_id=staff_user_id,
            username=username,
            event_type=event_type,
            target_type=target_type,
            target_id=target_id,
            detail_json=json.dumps(detail, sort_keys=True) if detail is not None else None,
            ip_hash=ip_hash,
            created_at=now or datetime.now(timezone.utc),
        )
    )


def _serialize_ticket(ticket: Ticket) -> dict[str, object]:
    return {
        "ticket_id": ticket.ticket_id,
        "category": ticket.category,
        "priority": ticket.priority,
        "summary_redacted": ticket.summary_redacted,
        "order_id": ticket.order_id,
        "status": ticket.status,
        "created_at": ticket.created_at.isoformat(),
    }


@router.post("/login")
async def staff_login(request: Request, body: StaffLoginRequest):
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    client_ip = request.client.host if request.client else "unknown"
    ip_hashed = hash_ip(client_ip, settings.SESSION_SECRET)

    username_norm = body.username.strip().lower()[:64]
    now = datetime.now(timezone.utc)
    window_15m = now - timedelta(minutes=15)

    with session_factory() as db:
        account_failures = (
            db.execute(
                select(func.count(StaffLoginAttempt.id)).where(
                    StaffLoginAttempt.username == username_norm,
                    StaffLoginAttempt.success.is_(False),
                    StaffLoginAttempt.at >= window_15m,
                )
            ).scalar_one()
            or 0
        )
        if account_failures >= MAX_LOGIN_FAILURES_PER_ACCOUNT_15M:
            _record_audit(
                db,
                staff_user_id=None,
                username=username_norm,
                event_type="login_failure",
                ip_hash=ip_hashed,
                detail={"reason": "account_locked"},
                now=now,
            )
            db.commit()
            logger.warning("Staff login account lockout triggered")
            return _lockout_response(
                "Too many login attempts. Please try again later.",
                retry_after=LOGIN_LOCKOUT_SECONDS,
            )

        ip_failures = (
            db.execute(
                select(func.count(StaffLoginAttempt.id)).where(
                    StaffLoginAttempt.ip_hash == ip_hashed,
                    StaffLoginAttempt.success.is_(False),
                    StaffLoginAttempt.at >= window_15m,
                )
            ).scalar_one()
            or 0
        )
        if ip_failures >= MAX_LOGIN_FAILURES_PER_IP_15M:
            _record_audit(
                db,
                staff_user_id=None,
                username=username_norm,
                event_type="login_failure",
                ip_hash=ip_hashed,
                detail={"reason": "ip_locked"},
                now=now,
            )
            db.commit()
            logger.warning("Staff login IP lockout triggered")
            return _lockout_response(
                "Too many login attempts. Please try again later.",
                retry_after=LOGIN_LOCKOUT_SECONDS,
            )

        user = db.execute(
            select(StaffUser).where(StaffUser.username == username_norm)
        ).scalar_one_or_none()

        if user is not None and user.is_active:
            verified = verify_password(body.password, user.password_hash, user.password_salt)
        else:
            verify_password(body.password or "x", _DUMMY_PW_HASH, _DUMMY_PW_SALT)
            verified = False

        db.add(
            StaffLoginAttempt(
                username=username_norm,
                ip_hash=ip_hashed,
                success=verified,
                at=now,
            )
        )

        if verified and user is not None:
            raw_token = generate_staff_token()
            token_hash = hash_staff_token(raw_token)
            expires_at = now + timedelta(hours=STAFF_SESSION_TTL_HOURS)
            db.add(
                StaffSession(
                    id=str(uuid.uuid4()),
                    staff_user_id=user.id,
                    token_hash=token_hash,
                    created_at=now,
                    expires_at=expires_at,
                    revoked_at=None,
                )
            )
            _record_audit(
                db,
                staff_user_id=user.id,
                username=user.username,
                event_type="login_success",
                ip_hash=ip_hashed,
                now=now,
            )
            db.commit()
            logger.info("Staff login succeeded: user_id=%s role=%s", user.id, user.role)
            return {
                "token": raw_token,
                "expires_at": expires_at.isoformat(),
                "user": {
                    "id": user.id,
                    "username": user.username,
                    "role": user.role,
                },
            }

        _record_audit(
            db,
            staff_user_id=user.id if user is not None else None,
            username=username_norm,
            event_type="login_failure",
            ip_hash=ip_hashed,
            detail={"reason": "invalid_credentials"},
            now=now,
        )
        db.commit()

    low_j, high_j = LOGIN_FAILURE_JITTER_RANGE
    if high_j > 0:
        await asyncio.sleep(random.uniform(low_j, high_j))
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid credentials.",
    )


@router.post("/logout")
def staff_logout(
    request: Request,
    principal: StaffPrincipal = Depends(require_staff_role("agent", "admin")),
):
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    client_ip = request.client.host if request.client else "unknown"
    ip_hashed = hash_ip(client_ip, settings.SESSION_SECRET)
    now = datetime.now(timezone.utc)

    with session_factory() as db:
        db.execute(
            update(StaffSession)
            .where(StaffSession.id == principal.session_id, StaffSession.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        _record_audit(
            db,
            staff_user_id=principal.user_id,
            username=principal.username,
            event_type="logout",
            ip_hash=ip_hashed,
            now=now,
        )
        db.commit()
    return {"status": "logged_out"}


@router.get("/me")
def staff_me(
    principal: StaffPrincipal = Depends(require_staff_role("agent", "admin")),
):
    return {
        "id": principal.user_id,
        "username": principal.username,
        "role": principal.role,
    }


@router.get("/tickets")
def staff_list_tickets(
    request: Request,
    status_filter: Literal["open", "in_progress", "resolved", "closed"] | None = Query(
        default=None, alias="status"
    ),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _principal: StaffPrincipal = Depends(require_staff_role("agent", "admin")),
):
    session_factory = request.app.state.session_factory
    with session_factory() as db:
        count_stmt = select(func.count(Ticket.ticket_id))
        list_stmt = select(Ticket).order_by(Ticket.created_at.desc(), Ticket.ticket_id.desc())
        if status_filter is not None:
            count_stmt = count_stmt.where(Ticket.status == status_filter)
            list_stmt = list_stmt.where(Ticket.status == status_filter)

        total = db.execute(count_stmt).scalar_one() or 0
        rows = db.execute(list_stmt.limit(limit).offset(offset)).scalars().all()
        return {
            "tickets": [_serialize_ticket(t) for t in rows],
            "total": total,
        }


@router.get("/tickets/{ticket_id}")
def staff_get_ticket(
    request: Request,
    ticket_id: str,
    principal: StaffPrincipal = Depends(require_staff_role("agent", "admin")),
):
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    client_ip = request.client.host if request.client else "unknown"
    ip_hashed = hash_ip(client_ip, settings.SESSION_SECRET)
    norm_id = ticket_id.strip().upper()
    now = datetime.now(timezone.utc)

    with session_factory() as db:
        ticket = db.get(Ticket, norm_id)
        if ticket is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found.")
        _record_audit(
            db,
            staff_user_id=principal.user_id,
            username=principal.username,
            event_type="ticket_view",
            ip_hash=ip_hashed,
            target_type="ticket",
            target_id=ticket.ticket_id,
            now=now,
        )
        db.commit()
        return _serialize_ticket(ticket)


@router.patch("/tickets/{ticket_id}/status")
def staff_update_ticket_status(
    request: Request,
    ticket_id: str,
    body: TicketStatusUpdateRequest,
    principal: StaffPrincipal = Depends(require_staff_role("agent", "admin")),
):
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    client_ip = request.client.host if request.client else "unknown"
    ip_hashed = hash_ip(client_ip, settings.SESSION_SECRET)
    norm_id = ticket_id.strip().upper()
    now = datetime.now(timezone.utc)

    with session_factory() as db:
        ticket = db.get(Ticket, norm_id)
        if ticket is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found.")
        old_status = ticket.status
        ticket.status = body.status
        _record_audit(
            db,
            staff_user_id=principal.user_id,
            username=principal.username,
            event_type="ticket_status_change",
            ip_hash=ip_hashed,
            target_type="ticket",
            target_id=ticket.ticket_id,
            detail={"from": old_status, "to": body.status},
            now=now,
        )
        db.commit()
        return _serialize_ticket(ticket)


@router.get("/audit")
def staff_list_audit_log(
    request: Request,
    event_type: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _principal: StaffPrincipal = Depends(require_staff_role("admin")),
):
    session_factory = request.app.state.session_factory
    with session_factory() as db:
        count_stmt = select(func.count(StaffAuditLog.id))
        list_stmt = select(StaffAuditLog).order_by(StaffAuditLog.created_at.desc(), StaffAuditLog.id.desc())
        if event_type is not None:
            count_stmt = count_stmt.where(StaffAuditLog.event_type == event_type)
            list_stmt = list_stmt.where(StaffAuditLog.event_type == event_type)

        total = db.execute(count_stmt).scalar_one() or 0
        rows = db.execute(list_stmt.limit(limit).offset(offset)).scalars().all()
        return {
            "entries": [
                {
                    "id": row.id,
                    "staff_user_id": row.staff_user_id,
                    "username": row.username,
                    "event_type": row.event_type,
                    "target_type": row.target_type,
                    "target_id": row.target_id,
                    "detail": json.loads(row.detail_json) if row.detail_json else None,
                    "created_at": row.created_at.isoformat(),
                }
                for row in rows
            ],
            "total": total,
        }
