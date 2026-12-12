"""Shared Bearer session authentication helper for FastAPI endpoints."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from fastapi import HTTPException, Request, status
from sqlalchemy import select

from app.models import SessionRecord, StaffSession, StaffUser
from app.security import SessionTokenError, hash_staff_token, verify_session_token


def extract_bearer_token(request: Request) -> str:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def require_active_session(request: Request) -> tuple[str, int]:
    """Verify Bearer token and DB session expiry; returns (session_id, tokens_used)."""
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    token = extract_bearer_token(request)
    try:
        claims = verify_session_token(token, settings.SESSION_SECRET)
    except SessionTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc

    with session_factory() as db:
        session_record = db.get(SessionRecord, claims.session_id)
        if session_record is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Session not found",
            )
        exp = session_record.expires_at
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) >= exp:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Session expired",
            )
        return claims.session_id, session_record.tokens_used


@dataclass(frozen=True, slots=True)
class StaffPrincipal:
    user_id: str
    username: str
    role: str
    session_id: str


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def require_staff_user(request: Request) -> StaffPrincipal:
    """Verify opaque staff Bearer token against staff_sessions and active staff_users."""
    token = extract_bearer_token(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing staff authentication token",
        )

    token_hash = hash_staff_token(token)
    session_factory = request.app.state.session_factory
    now = datetime.now(timezone.utc)

    with session_factory() as db:
        staff_session = db.execute(
            select(StaffSession).where(StaffSession.token_hash == token_hash)
        ).scalar_one_or_none()
        if staff_session is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid staff session token",
            )
        if staff_session.revoked_at is not None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Staff session revoked",
            )
        if now >= _as_utc(staff_session.expires_at):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Staff session expired",
            )

        user = db.get(StaffUser, staff_session.staff_user_id)
        if user is None or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Staff account disabled",
            )

        return StaffPrincipal(
            user_id=user.id,
            username=user.username,
            role=user.role,
            session_id=staff_session.id,
        )


def require_staff_role(*allowed_roles: str):
    """Return a FastAPI dependency enforcing server-side staff role membership."""

    def _require_role(request: Request) -> StaffPrincipal:
        principal = require_staff_user(request)
        if principal.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions",
            )
        return principal

    return _require_role
