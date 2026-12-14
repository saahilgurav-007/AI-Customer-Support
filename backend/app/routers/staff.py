"""Staff authentication, ticket management, and admin audit endpoints."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import re
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from app.auth import StaffPrincipal, require_staff_role
from app.models import (
    ACTIVE_TICKET_CLOSED_STATUSES,
    DocumentRecord,
    StaffAuditLog,
    StaffLoginAttempt,
    StaffSession,
    StaffUser,
    Ticket,
    UploadedDocument,
)
from app.rag.chunker import (
    DocumentMeta,
    ParsedDocument,
    chunk_document,
    format_chunk_for_embedding,
    parse_front_matter,
)
from app.rag.ingest import DEFAULT_CORPUS_DIR
from app.security import (
    generate_staff_token,
    hash_ip,
    hash_password,
    hash_staff_token,
    sanitize_error_text,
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


class DocumentUploadRequest(BaseModel):
    title: str
    content: str


MAX_UPLOAD_CONTENT_BYTES = 100 * 1024
MAX_UPLOAD_TITLE_LEN = 200
_CITATION_LOOKALIKE_RE = re.compile(r"\[\s*S\d+", re.IGNORECASE)
_DOC_OP_GUARD = threading.Lock()
_DOC_IN_FLIGHT: set[str] = set()


@contextmanager
def _acquire_doc_op(doc_id: str):
    """Non-blocking per-document in-process lock shared by approve/reject/revoke."""
    with _DOC_OP_GUARD:
        if doc_id in _DOC_IN_FLIGHT:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Document operation already in progress.",
            )
        _DOC_IN_FLIGHT.add(doc_id)
    try:
        yield
    finally:
        with _DOC_OP_GUARD:
            _DOC_IN_FLIGHT.discard(doc_id)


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


def _as_utc_iso(dt: datetime) -> str:
    """Serialize naive (SQLite) or aware datetimes as explicit UTC ISO-8601 strings."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).isoformat()
    return dt.astimezone(timezone.utc).isoformat()


def _serialize_ticket(ticket: Ticket) -> dict[str, object]:
    return {
        "ticket_id": ticket.ticket_id,
        "category": ticket.category,
        "priority": ticket.priority,
        "summary_redacted": ticket.summary_redacted,
        "order_id": ticket.order_id,
        "status": ticket.status,
        "created_at": _as_utc_iso(ticket.created_at),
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


def _find_conflicting_active_ticket(db, *, ticket: Ticket) -> Ticket | None:
    if ticket.order_id is None:
        return None
    return (
        db.execute(
            select(Ticket)
            .where(
                Ticket.order_id == ticket.order_id,
                Ticket.category == ticket.category,
                Ticket.ticket_id != ticket.ticket_id,
                Ticket.status.notin_(ACTIVE_TICKET_CLOSED_STATUSES),
            )
            .order_by(Ticket.created_at.asc())
            .limit(1)
        )
        .scalar_one_or_none()
    )


def _active_ticket_conflict_detail(conflict: Ticket, target_status: str) -> str:
    return (
        f"Cannot set ticket to {target_status}: active ticket {conflict.ticket_id} "
        f"already exists for order {conflict.order_id} ({conflict.category})."
    )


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
        if body.status not in ACTIVE_TICKET_CLOSED_STATUSES:
            conflict = _find_conflicting_active_ticket(db, ticket=ticket)
            if conflict is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=_active_ticket_conflict_detail(conflict, body.status),
                )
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
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            conflict = _find_conflicting_active_ticket(db, ticket=ticket)
            if conflict is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=_active_ticket_conflict_detail(conflict, body.status),
                ) from exc
            raise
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
                    "created_at": _as_utc_iso(row.created_at),
                }
                for row in rows
            ],
            "total": total,
        }


def _validate_upload_title(raw_title: str) -> str:
    if "\x00" in raw_title or "\ufffd" in raw_title:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Title contains invalid characters.",
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_title):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Title must not contain control characters or newlines.",
        )
    clean_title = raw_title.strip()
    if not clean_title:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Title cannot be empty.",
        )
    if len(clean_title) > MAX_UPLOAD_TITLE_LEN:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Title cannot exceed {MAX_UPLOAD_TITLE_LEN} characters.",
        )
    if "<" in clean_title or ">" in clean_title or _CITATION_LOOKALIKE_RE.search(clean_title):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Title must not contain angle brackets or citation-like markers.",
        )
    return clean_title


def _validate_upload_content(raw_content: str) -> tuple[str, str]:
    if "\x00" in raw_content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Content must not contain null bytes.",
        )
    if "\ufffd" in raw_content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Content contains invalid replacement character (U+FFFD).",
        )
    content_bytes = raw_content.encode("utf-8")
    if len(content_bytes) > MAX_UPLOAD_CONTENT_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Content exceeds maximum size of 100 KB UTF-8.",
        )
    if not raw_content.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Content cannot be empty.",
        )
    content_hash = hashlib.sha256(content_bytes).hexdigest()
    return raw_content, content_hash


def _builtin_titles_and_hashes(db) -> tuple[set[str], set[str]]:
    titles: set[str] = set()
    hashes: set[str] = set()
    for row in db.execute(select(DocumentRecord.title, DocumentRecord.content_hash)).all():
        if row[0]:
            titles.add(row[0].strip().lower())
        if row[1]:
            hashes.add(row[1])
    if DEFAULT_CORPUS_DIR.is_dir():
        for md_path in sorted(DEFAULT_CORPUS_DIR.glob("*.md")):
            try:
                parsed = parse_front_matter(md_path.read_text(encoding="utf-8"), path=md_path.name)
            except Exception:
                continue
            titles.add(parsed.meta.title.strip().lower())
            hashes.add(parsed.content_hash)
            hashes.add(hashlib.sha256(parsed.body.encode("utf-8")).hexdigest())
            hashes.add(hashlib.sha256(parsed.body.strip().encode("utf-8")).hexdigest())
    return titles, hashes


def _serialize_uploaded_doc(doc: UploadedDocument, *, include_content: bool = False) -> dict[str, object]:
    data: dict[str, object] = {
        "id": doc.id,
        "title": doc.title,
        "content_hash": doc.content_hash,
        "status": doc.status,
        "chunk_count": doc.chunk_count,
        "uploaded_by": doc.uploaded_by,
        "uploaded_by_username": doc.uploaded_by_username,
        "created_at": _as_utc_iso(doc.created_at),
        "reviewed_by": doc.reviewed_by,
        "reviewed_by_username": doc.reviewed_by_username,
        "reviewed_at": _as_utc_iso(doc.reviewed_at) if doc.reviewed_at else None,
        "revoked_by": doc.revoked_by,
        "revoked_by_username": doc.revoked_by_username,
        "revoked_at": _as_utc_iso(doc.revoked_at) if doc.revoked_at else None,
    }
    if include_content:
        data["content"] = doc.content
    return data


@router.post("/documents", status_code=status.HTTP_201_CREATED)
def staff_upload_document(
    request: Request,
    body: DocumentUploadRequest,
    principal: StaffPrincipal = Depends(require_staff_role("admin")),
):
    clean_title = _validate_upload_title(body.title)
    content, content_hash = _validate_upload_content(body.content)

    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    client_ip = request.client.host if request.client else "unknown"
    ip_hashed = hash_ip(client_ip, settings.SESSION_SECRET)
    now = datetime.now(timezone.utc)

    with session_factory() as db:
        builtin_titles, builtin_hashes = _builtin_titles_and_hashes(db)
        if clean_title.lower() in builtin_titles:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A built-in document with this title already exists.",
            )
        if content_hash in builtin_hashes:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A built-in document with identical content already exists.",
            )

        existing_title = db.execute(
            select(UploadedDocument.id).where(
                func.lower(func.trim(UploadedDocument.title)) == clean_title.lower()
            )
        ).scalar_one_or_none()
        if existing_title is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A document with this title already exists.",
            )

        existing_hash = db.execute(
            select(UploadedDocument.id).where(UploadedDocument.content_hash == content_hash)
        ).scalar_one_or_none()
        if existing_hash is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A document with identical content already exists.",
            )

        doc = UploadedDocument(
            id=f"upl_{uuid.uuid4().hex[:16]}",
            title=clean_title,
            content=content,
            content_hash=content_hash,
            status="pending",
            chunk_count=0,
            uploaded_by=principal.user_id,
            uploaded_by_username=principal.username,
            created_at=now,
        )
        db.add(doc)
        _record_audit(
            db,
            staff_user_id=principal.user_id,
            username=principal.username,
            event_type="doc_upload",
            ip_hash=ip_hashed,
            target_type="uploaded_document",
            target_id=doc.id,
            detail={"title": doc.title},
            now=now,
        )
        db.commit()
        return _serialize_uploaded_doc(doc, include_content=False)


@router.get("/documents")
def staff_list_documents(
    request: Request,
    status_filter: Literal["pending", "approved", "rejected", "revoked"] | None = Query(
        default=None, alias="status"
    ),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _principal: StaffPrincipal = Depends(require_staff_role("admin")),
):
    session_factory = request.app.state.session_factory
    with session_factory() as db:
        count_stmt = select(func.count(UploadedDocument.id))
        list_stmt = select(UploadedDocument).order_by(
            UploadedDocument.created_at.desc(), UploadedDocument.id.desc()
        )
        if status_filter is not None:
            count_stmt = count_stmt.where(UploadedDocument.status == status_filter)
            list_stmt = list_stmt.where(UploadedDocument.status == status_filter)

        total = db.execute(count_stmt).scalar_one() or 0
        rows = db.execute(list_stmt.limit(limit).offset(offset)).scalars().all()
        return {
            "documents": [_serialize_uploaded_doc(d, include_content=False) for d in rows],
            "total": total,
        }


@router.get("/documents/{doc_id}")
def staff_get_document(
    request: Request,
    doc_id: str,
    _principal: StaffPrincipal = Depends(require_staff_role("admin")),
):
    session_factory = request.app.state.session_factory
    with session_factory() as db:
        doc = db.get(UploadedDocument, doc_id.strip())
        if doc is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        return _serialize_uploaded_doc(doc, include_content=True)


@router.post("/documents/{doc_id}/approve")
def staff_approve_document(
    request: Request,
    doc_id: str,
    principal: StaffPrincipal = Depends(require_staff_role("admin")),
):
    norm_id = doc_id.strip()

    with _acquire_doc_op(norm_id):
        return _approve_document_impl(request, norm_id, principal)


def _approve_document_impl(request: Request, norm_id: str, principal: StaffPrincipal):
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    client_ip = request.client.host if request.client else "unknown"
    ip_hashed = hash_ip(client_ip, settings.SESSION_SECRET)

    rag_pipeline = getattr(request.app.state, "rag_pipeline", None)
    embedder = rag_pipeline.embedder if rag_pipeline is not None else None
    vector_store = rag_pipeline.vector_store if rag_pipeline is not None else None

    with session_factory() as db:
        doc = db.get(UploadedDocument, norm_id)
        if doc is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        if doc.status != "pending":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Cannot approve document with status '{doc.status}'.",
            )
        if embedder is None or vector_store is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Embedding or vector store service unavailable.",
            )
        doc_title = doc.title
        doc_content = doc.content
        doc_hash = doc.content_hash
        doc_created_date = doc.created_at.date().isoformat()

    parsed = ParsedDocument(
        meta=DocumentMeta(
            title=doc_title,
            doc_id=norm_id,
            version=1,
            updated=doc_created_date,
            superseded=False,
        ),
        body=doc_content,
        path=f"uploaded:{norm_id}",
        content_hash=doc_hash,
    )
    chunks = chunk_document(parsed)
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document produced no indexable chunks.",
        )

    texts = [format_chunk_for_embedding(c) for c in chunks]
    try:
        batch_res = embedder.embed_documents(texts)
        if len(batch_res.vectors) != len(chunks) or batch_res.vector_size <= 0:
            raise RuntimeError("Invalid embedding response")
    except Exception as exc:
        logger.warning(
            "Document approval embedding failed for doc_id=%s: %s",
            norm_id,
            sanitize_error_text(str(exc)),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embedding service failed; document remains pending.",
        ) from None

    try:
        vector_store.ensure_collection(vector_size=batch_res.vector_size, recreate=False)
        vector_store.upsert_chunks(chunks, batch_res.vectors, version=1)
    except Exception as exc:
        logger.warning(
            "Document approval vector upsert failed for doc_id=%s: %s",
            norm_id,
            sanitize_error_text(str(exc)),
        )
        try:
            vector_store.delete_by_doc_id(norm_id)
        except Exception:
            pass
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Vector indexing failed; document remains pending.",
        ) from None

    now = datetime.now(timezone.utc)
    with session_factory() as db:
        res = db.execute(
            update(UploadedDocument)
            .where(UploadedDocument.id == norm_id, UploadedDocument.status == "pending")
            .values(
                status="approved",
                chunk_count=len(chunks),
                reviewed_by=principal.user_id,
                reviewed_by_username=principal.username,
                reviewed_at=now,
            )
        )
        if res.rowcount != 1:
            db.rollback()
            current = db.get(UploadedDocument, norm_id)
            curr_status = current.status if current is not None else "unknown"
            if curr_status != "approved":
                try:
                    vector_store.delete_by_doc_id(norm_id)
                except Exception:
                    pass
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Cannot approve document with status '{curr_status}'.",
            )
        _record_audit(
            db,
            staff_user_id=principal.user_id,
            username=principal.username,
            event_type="doc_approve",
            ip_hash=ip_hashed,
            target_type="uploaded_document",
            target_id=norm_id,
            detail={"title": doc_title, "chunks": str(len(chunks))},
            now=now,
        )
        db.commit()
        updated_doc = db.get(UploadedDocument, norm_id)
        assert updated_doc is not None
        return _serialize_uploaded_doc(updated_doc, include_content=False)


@router.post("/documents/{doc_id}/reject")
def staff_reject_document(
    request: Request,
    doc_id: str,
    principal: StaffPrincipal = Depends(require_staff_role("admin")),
):
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    client_ip = request.client.host if request.client else "unknown"
    ip_hashed = hash_ip(client_ip, settings.SESSION_SECRET)
    now = datetime.now(timezone.utc)
    norm_id = doc_id.strip()

    with _acquire_doc_op(norm_id):
        with session_factory() as db:
            doc = db.get(UploadedDocument, norm_id)
            if doc is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
            res = db.execute(
                update(UploadedDocument)
                .where(UploadedDocument.id == norm_id, UploadedDocument.status == "pending")
                .values(
                    status="rejected",
                    reviewed_by=principal.user_id,
                    reviewed_by_username=principal.username,
                    reviewed_at=now,
                )
            )
            if res.rowcount != 1:
                db.rollback()
                current = db.get(UploadedDocument, norm_id)
                curr_status = current.status if current is not None else doc.status
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Cannot reject document with status '{curr_status}'.",
                )
            _record_audit(
                db,
                staff_user_id=principal.user_id,
                username=principal.username,
                event_type="doc_reject",
                ip_hash=ip_hashed,
                target_type="uploaded_document",
                target_id=norm_id,
                detail={"title": doc.title},
                now=now,
            )
            db.commit()
            updated_doc = db.get(UploadedDocument, norm_id)
            assert updated_doc is not None
            return _serialize_uploaded_doc(updated_doc, include_content=False)


@router.post("/documents/{doc_id}/revoke")
def staff_revoke_document(
    request: Request,
    doc_id: str,
    principal: StaffPrincipal = Depends(require_staff_role("admin")),
):
    settings = request.app.state.settings
    session_factory = request.app.state.session_factory
    client_ip = request.client.host if request.client else "unknown"
    ip_hashed = hash_ip(client_ip, settings.SESSION_SECRET)
    now = datetime.now(timezone.utc)
    norm_id = doc_id.strip()

    rag_pipeline = getattr(request.app.state, "rag_pipeline", None)
    vector_store = rag_pipeline.vector_store if rag_pipeline is not None else None

    with _acquire_doc_op(norm_id):
        with session_factory() as db:
            doc = db.get(UploadedDocument, norm_id)
            if doc is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
            res = db.execute(
                update(UploadedDocument)
                .where(UploadedDocument.id == norm_id, UploadedDocument.status == "approved")
                .values(
                    status="revoked",
                    revoked_by=principal.user_id,
                    revoked_by_username=principal.username,
                    revoked_at=now,
                    chunk_count=0,
                )
            )
            if res.rowcount != 1:
                db.rollback()
                current = db.get(UploadedDocument, norm_id)
                curr_status = current.status if current is not None else doc.status
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Cannot revoke document with status '{curr_status}'.",
                )
            _record_audit(
                db,
                staff_user_id=principal.user_id,
                username=principal.username,
                event_type="doc_revoke",
                ip_hash=ip_hashed,
                target_type="uploaded_document",
                target_id=norm_id,
                detail={"title": doc.title},
                now=now,
            )
            db.commit()
            updated_doc = db.get(UploadedDocument, norm_id)
            assert updated_doc is not None
            serialized = _serialize_uploaded_doc(updated_doc, include_content=False)

        if vector_store is not None:
            try:
                vector_store.delete_by_doc_id(norm_id)
            except Exception as exc:
                logger.warning(
                    "Failed to delete vectors for revoked doc_id=%s: %s",
                    norm_id,
                    sanitize_error_text(str(exc)),
                )

        return serialized
