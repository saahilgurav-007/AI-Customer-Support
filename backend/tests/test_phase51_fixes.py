"""Phase 5.1 regression tests: citations deduplication/filtering, false ticket guard, and UTC timestamps."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.models import (
    Conversation,
    Message,
    PendingAction,
    SessionRecord,
    StaffAuditLog,
    StaffUser,
    Ticket,
    UploadedDocument,
    UsageLog,
)
from app.rag.pipeline import RagPipeline, format_retrieved_context
from app.rag.vector_store import SearchHit
from app.security import hash_password
from tests.conftest import MockLLMProvider, make_test_settings
from tests.test_phase2b import _StubEmbedder, _StubVectorStore


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        ev_data = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_name = line[7:].strip()
            elif line.startswith("data: "):
                ev_data = line[6:].strip()
        if ev_name and ev_data:
            events.append((ev_name, json.loads(ev_data)))
    return events


def _make_rag_app(tmp_path: Path, db_name: str, chunks: list[str], hits: list[SearchHit]):
    db_path = tmp_path / db_name
    cfg = make_test_settings(db_path)
    provider = MockLLMProvider()
    provider.chunks_to_emit = chunks
    pipe = RagPipeline(
        embedder=_StubEmbedder(),
        vector_store=_StubVectorStore(hits),
        context_system_prompt="CTX",
        no_context_system_prompt="NO_CTX",
        floor_score=0.65,
    )
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=pipe)
    return app, TestClient(app)


# ---------------------------------------------------------------------------
# 1. CITATIONS
# ---------------------------------------------------------------------------


def test_format_retrieved_context_deduplicates_same_doc_section() -> None:
    hits = [
        SearchHit(score=0.92, doc_id="shipping", title="Shipping Policy", section="Fees", chunk_index=0, text="Chunk A."),
        SearchHit(score=0.89, doc_id="shipping", title="Shipping Policy", section="Fees", chunk_index=1, text="Chunk B."),
        SearchHit(score=0.85, doc_id="warranty", title="Warranty Policy", section="Terms", chunk_index=0, text="Chunk C."),
    ]
    block, sources = format_retrieved_context(hits)
    assert len(sources) == 2
    assert sources[0].n == 1 and sources[0].doc_id == "shipping"
    assert sources[1].n == 2 and sources[1].doc_id == "warranty"
    assert "Chunk A." in block and "Chunk B." in block and "Chunk C." in block
    assert '<source id="S3"' not in block


def test_sse_sources_excludes_unused_and_preserves_matching_markers(tmp_path: Path) -> None:
    hits = [
        SearchHit(score=0.95, doc_id="doc_unused", title="Unused Doc", section="Intro", chunk_index=0, text="Unused."),
        SearchHit(score=0.90, doc_id="doc_used", title="Used Doc", section="Main", chunk_index=0, text="Used 1."),
        SearchHit(score=0.88, doc_id="doc_used", title="Used Doc", section="Main", chunk_index=1, text="Used 2."),
    ]
    app, client = _make_rag_app(
        tmp_path,
        "cit_used.db",
        ["Here is the answer [S2]."],
        hits,
    )
    token = client.post("/api/session").json()["token"]
    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"client_message_id": "cit-1", "message": "Tell me about used doc"},
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    source_events = [d for name, d in events if name == "sources"]
    assert len(source_events) == 1
    assert source_events[0]["sources"] == [
        {"n": 2, "doc_id": "doc_used", "title": "Used Doc", "section": "Main"}
    ]
    done_ev = [d for name, d in events if name == "done"][0]
    assert done_ev["cited"] == [2]


def test_sse_sources_omitted_when_reply_cites_nothing(tmp_path: Path) -> None:
    hits = [
        SearchHit(score=0.90, doc_id="doc_a", title="Doc A", section="Main", chunk_index=0, text="Fact."),
    ]
    app, client = _make_rag_app(
        tmp_path,
        "cit_none.db",
        ["I do not have that detail in our policy."],
        hits,
    )
    token = client.post("/api/session").json()["token"]
    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"client_message_id": "cit-0", "message": "Anything?"},
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    assert not any(name == "sources" for name, _ in events)
    done_ev = [d for name, d in events if name == "done"][0]
    assert done_ev["cited"] == []


# ---------------------------------------------------------------------------
# 2. FALSE TICKETS
# ---------------------------------------------------------------------------


def test_false_ticket_blocked_when_split_across_chunks(tmp_path: Path) -> None:
    app, client = _make_rag_app(
        tmp_path,
        "ft_split.db",
        ["Sure, I opened ", "DMX-", "T-000", "999 for you."],
        [],
    )
    token = client.post("/api/session").json()["token"]
    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"client_message_id": "ft-1", "message": "Create a ticket please"},
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    deltas = "".join(d["text"] for name, d in events if name == "delta")
    assert "DMX-T-000999" not in deltas
    assert "DMX-" not in deltas

    err_evs = [d for name, d in events if name == "error"]
    assert len(err_evs) == 1
    assert err_evs[0]["code"] == "output_blocked"
    assert "DMX-T-" not in err_evs[0]["message"]

    with app.state.session_factory() as db:
        msg = db.query(Message).filter(Message.role == "assistant").one()
        assert "DMX-T-000999" not in msg.content
        assert msg.content == err_evs[0]["message"]
        log = db.query(UsageLog).one()
        assert log.flagged is True
        assert log.outcome == "blocked"


def test_legitimate_session_and_user_typed_tickets_allowed(tmp_path: Path) -> None:
    db_path = tmp_path / "ft_allow.db"
    cfg = make_test_settings(db_path)
    provider = MockLLMProvider()
    pipe = RagPipeline(
        embedder=_StubEmbedder(),
        vector_store=_StubVectorStore([]),
        context_system_prompt="CTX",
        no_context_system_prompt="NO_CTX",
        floor_score=0.65,
    )
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=pipe)
    client = TestClient(app)

    sess_resp = client.post("/api/session").json()
    token = sess_resp["token"]

    # Seed: (a) ticket issued in this session, (b) duplicate ticket from another session via used PendingAction
    with app.state.session_factory() as db:
        now = datetime.now(timezone.utc)
        session_id = db.query(SessionRecord).one().id
        db.add(SessionRecord(id="other-session", created_at=now, expires_at=now))
        db.flush()
        db.add(
            Ticket(
                ticket_id="DMX-T-000111",
                session_id=session_id,
                category="delivery_issue",
                priority="normal",
                summary_redacted="Issued in session",
                order_id="DMX-100001",
                status="open",
                created_at=now,
            )
        )
        db.add(
            Ticket(
                ticket_id="DMX-T-000222",
                session_id="other-session",
                category="damaged_item",
                priority="high",
                summary_redacted="Earlier session ticket",
                order_id="DMX-100002",
                status="open",
                created_at=now,
            )
        )
        db.add(
            PendingAction(
                token_id="pa-dup-1",
                session_id=session_id,
                action="create_support_ticket",
                payload_json=json.dumps({"category": "damaged_item", "order_id": "DMX-100002"}),
                expires_at=now,
                used_at=now,
            )
        )
        db.commit()

    # User also types DMX-T-000333 and an order ID DMX-100001 is mentioned in reply
    provider.chunks_to_emit = [
        "Session ticket DMX-",
        "T-000111, duplicate DMX-T-000222, user-typed DMX-T-000333, order DMX-",
        "100001.",
    ]
    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"client_message_id": "ft-ok", "message": "Check DMX-T-000333 please"},
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    assert not any(name == "error" for name, _ in events)
    deltas = "".join(d["text"] for name, d in events if name == "delta")
    assert "DMX-T-000111" in deltas
    assert "DMX-T-000222" in deltas
    assert "DMX-T-000333" in deltas
    assert "DMX-100001" in deltas


# ---------------------------------------------------------------------------
# 3. TIMES (UTC ISO OFFSET IN STAFF API)
# ---------------------------------------------------------------------------


def test_staff_api_returns_utc_aware_iso_timestamps(tmp_path: Path) -> None:
    db_path = tmp_path / "staff_times.db"
    cfg = make_test_settings(db_path)
    app = create_app(settings=cfg, llm_provider=MockLLMProvider())
    client = TestClient(app)

    utc_ts = datetime(2026, 12, 13, 8, 37, 0, tzinfo=timezone.utc)
    pw_hash, pw_salt = hash_password("AdminPass123!")
    with app.state.session_factory() as db:
        db.add(SessionRecord(id="sess-time", created_at=utc_ts, expires_at=utc_ts))
        db.add(
            StaffUser(
                id="admin-u1",
                username="admin1",
                role="admin",
                password_hash=pw_hash,
                password_salt=pw_salt,
                is_active=True,
                created_at=utc_ts,
            )
        )
        db.flush()
        db.add(
            Ticket(
                ticket_id="DMX-T-000501",
                session_id="sess-time",
                category="delivery_issue",
                priority="normal",
                summary_redacted="Time test ticket",
                order_id="DMX-100001",
                status="open",
                created_at=utc_ts,
            )
        )
        db.add(
            StaffAuditLog(
                staff_user_id="admin-u1",
                username="admin1",
                event_type="login_success",
                target_type="staff_user",
                target_id="admin-u1",
                ip_hash="test-ip-hash",
                created_at=utc_ts,
            )
        )
        db.add(
            UploadedDocument(
                id="doc-time-1",
                title="Time Doc",
                content="Hello world",
                content_hash=hashlib.sha256(b"Hello world").hexdigest(),
                status="revoked",
                chunk_count=0,
                uploaded_by="admin-u1",
                uploaded_by_username="admin1",
                created_at=utc_ts,
                reviewed_by="admin-u1",
                reviewed_by_username="admin1",
                reviewed_at=utc_ts,
                revoked_by="admin-u1",
                revoked_by_username="admin1",
                revoked_at=utc_ts,
            )
        )
        db.commit()

    login_resp = client.post("/api/staff/login", json={"username": "admin1", "password": "AdminPass123!"})
    assert login_resp.status_code == 200
    headers = {"Authorization": f"Bearer {login_resp.json()['token']}"}

    def _assert_utc_iso(val: str, *, expected: datetime | None = utc_ts) -> None:
        assert val.endswith("+00:00") or val.endswith("Z"), f"Expected UTC offset in {val!r}"
        parsed = datetime.fromisoformat(val)
        assert parsed.tzinfo is not None
        assert parsed.utcoffset().total_seconds() == 0
        if expected is not None:
            assert parsed == expected

    tickets_resp = client.get("/api/staff/tickets", headers=headers)
    assert tickets_resp.status_code == 200
    _assert_utc_iso(tickets_resp.json()["tickets"][0]["created_at"])

    ticket_detail = client.get("/api/staff/tickets/DMX-T-000501", headers=headers)
    assert ticket_detail.status_code == 200
    _assert_utc_iso(ticket_detail.json()["created_at"])

    audit_resp = client.get("/api/staff/audit", headers=headers)
    assert audit_resp.status_code == 200
    entries = audit_resp.json()["entries"]
    assert len(entries) >= 1
    for entry in entries:
        _assert_utc_iso(entry["created_at"], expected=None)
    _assert_utc_iso(entries[-1]["created_at"], expected=utc_ts)

    docs_resp = client.get("/api/staff/documents", headers=headers)
    assert docs_resp.status_code == 200
    doc = docs_resp.json()["documents"][0]
    _assert_utc_iso(doc["created_at"])
    _assert_utc_iso(doc["reviewed_at"])
    _assert_utc_iso(doc["revoked_at"])

    doc_detail = client.get("/api/staff/documents/doc-time-1", headers=headers)
    assert doc_detail.status_code == 200
    _assert_utc_iso(doc_detail.json()["created_at"])
    _assert_utc_iso(doc_detail.json()["reviewed_at"])
    _assert_utc_iso(doc_detail.json()["revoked_at"])
