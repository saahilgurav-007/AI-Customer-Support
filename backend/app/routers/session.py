"""Anonymous signed session token endpoint."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Request
from pydantic import BaseModel

from app.models import SessionRecord
from app.security import issue_session_token

router = APIRouter()


class SessionResponse(BaseModel):
    token: str
    expires_at: str


@router.post("/api/session", response_model=SessionResponse)
def create_session(request: Request) -> SessionResponse:
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory

    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=settings.SESSION_TTL_MINUTES)
    session_id = str(uuid.uuid4())

    with session_factory() as db:
        record = SessionRecord(
            id=session_id,
            created_at=now,
            expires_at=expires_at,
            tokens_used=0,
        )
        db.add(record)
        db.commit()

    token = issue_session_token(session_id, expires_at, settings.SESSION_SECRET)
    return SessionResponse(token=token, expires_at=expires_at.isoformat())
