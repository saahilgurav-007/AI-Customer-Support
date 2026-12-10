"""Shared Bearer session authentication helper for FastAPI endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import HTTPException, Request, status

from app.models import SessionRecord
from app.security import SessionTokenError, verify_session_token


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
