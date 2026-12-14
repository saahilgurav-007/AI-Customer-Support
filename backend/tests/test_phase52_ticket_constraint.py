"""Phase 5.2 tests: DB partial unique index for active tickets and concurrent confirm conflict handling."""

from __future__ import annotations

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

import app.routers.store as store_router
from app.models import OrderVerification, PendingAction, StaffAuditLog, StaffUser, Ticket
from app.security import hash_password, issue_action_token, verify_session_token


def _seed_pending_tickets(app, client, *, count: int, order_id: str | None, category: str) -> tuple[str, list[str]]:
    cust_token = client.post("/api/session").json()["token"]
    claims = verify_session_token(cust_token, app.state.settings.SESSION_SECRET)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=10)
    signed_tokens: list[str] = []

    with app.state.session_factory() as db:
        if order_id is not None:
            db.add(
                OrderVerification(
                    session_id=claims.session_id,
                    order_id=order_id,
                    verified_at=now,
                    expires_at=now + timedelta(minutes=30),
                )
            )
        for idx in range(count):
            tid = str(uuid.uuid4())
            db.add(
                PendingAction(
                    token_id=tid,
                    session_id=claims.session_id,
                    action="create_support_ticket",
                    payload_json=json.dumps(
                        {
                            "category": category,
                            "priority": "normal",
                            "summary_redacted": f"Issue #{idx + 1}",
                            "order_id": order_id,
                        }
                    ),
                    expires_at=expires_at,
                    used_at=None,
                )
            )
            signed_tokens.append(
                issue_action_token(
                    token_id=tid,
                    session_id=claims.session_id,
                    action="create_support_ticket",
                    expires_at=expires_at,
                    secret=app.state.settings.SESSION_SECRET,
                )
            )
        db.commit()

    return cust_token, signed_tokens


def test_db_partial_unique_index_enforced_and_null_order_id_allowed(make_client) -> None:
    client, app, _ = make_client()
    cust_token = client.post("/api/session").json()["token"]
    claims = verify_session_token(cust_token, app.state.settings.SESSION_SECRET)
    now = datetime.now(timezone.utc)

    with app.state.session_factory() as db:
        # Two active tickets with order_id=None and same category are allowed
        db.add(
            Ticket(
                ticket_id="DMX-T-000001",
                session_id=claims.session_id,
                category="general_question",
                priority="normal",
                summary_redacted="No order question 1",
                order_id=None,
                status="open",
                created_at=now,
            )
        )
        db.add(
            Ticket(
                ticket_id="DMX-T-000002",
                session_id=claims.session_id,
                category="general_question",
                priority="normal",
                summary_redacted="No order question 2",
                order_id=None,
                status="open",
                created_at=now,
            )
        )
        db.commit()

        # Two active tickets with same (order_id, category) are blocked by DB constraint
        db.add(
            Ticket(
                ticket_id="DMX-T-000003",
                session_id=claims.session_id,
                category="delivery_issue",
                priority="normal",
                summary_redacted="Order ticket 1",
                order_id="DMX-100001",
                status="open",
                created_at=now,
            )
        )
        db.commit()

        db.add(
            Ticket(
                ticket_id="DMX-T-000004",
                session_id=claims.session_id,
                category="delivery_issue",
                priority="normal",
                summary_redacted="Order ticket duplicate",
                order_id="DMX-100001",
                status="in_progress",
                created_at=now,
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Closing the existing ticket allows a new active ticket for the same (order_id, category)
        t3 = db.get(Ticket, "DMX-T-000003")
        assert t3 is not None
        t3.status = "closed"
        db.add(
            Ticket(
                ticket_id="DMX-T-000005",
                session_id=claims.session_id,
                category="delivery_issue",
                priority="normal",
                summary_redacted="Order ticket after close",
                order_id="DMX-100001",
                status="open",
                created_at=now,
            )
        )
        db.commit()


def test_concurrent_confirms_return_duplicate_without_500(make_client) -> None:
    client, app, _ = make_client()
    cust_token, tokens = _seed_pending_tickets(
        app, client, count=2, order_id="DMX-100001", category="delivery_issue"
    )

    def confirm_one(tok: str):
        return client.post(
            "/api/actions/confirm",
            headers={"Authorization": f"Bearer {cust_token}"},
            json={"token": tok},
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(confirm_one, tokens[0])
        f2 = pool.submit(confirm_one, tokens[1])
        r1 = f1.result(timeout=10)
        r2 = f2.result(timeout=10)

    assert r1.status_code == 200
    assert r2.status_code == 200
    bodies = [r1.json(), r2.json()]
    statuses = sorted(b["status"] for b in bodies)
    assert statuses == ["confirmed", "duplicate"]

    confirmed = next(b for b in bodies if b["status"] == "confirmed")
    dup = next(b for b in bodies if b["status"] == "duplicate")
    assert dup["ticket_id"] == confirmed["ticket_id"]
    assert dup["existing_ticket_id"] == confirmed["ticket_id"]
    assert confirmed["ticket_id"] in dup["message"]

    with app.state.session_factory() as db:
        rows = db.execute(select(Ticket).where(Ticket.order_id == "DMX-100001")).scalars().all()
        assert len(rows) == 1


def test_constraint_conflict_on_commit_returns_duplicate_not_500(make_client, monkeypatch) -> None:
    client, app, _ = make_client()
    cust_token, tokens = _seed_pending_tickets(
        app, client, count=2, order_id="DMX-100003", category="delivery_issue"
    )

    r1 = client.post(
        "/api/actions/confirm",
        headers={"Authorization": f"Bearer {cust_token}"},
        json={"token": tokens[0]},
    )
    assert r1.status_code == 200
    assert r1.json()["status"] == "confirmed"
    first_id = r1.json()["ticket_id"]

    # Force the pre-check to return None once so the second confirm reaches db.commit()
    # and hits the DB partial unique index IntegrityError.
    orig_find = store_router._find_active_duplicate_ticket
    calls = 0

    def miss_once(db, *, order_id: str, category: str):
        nonlocal calls
        calls += 1
        if calls == 1:
            return None
        return orig_find(db, order_id=order_id, category=category)

    monkeypatch.setattr(store_router, "_find_active_duplicate_ticket", miss_once)

    r2 = client.post(
        "/api/actions/confirm",
        headers={"Authorization": f"Bearer {cust_token}"},
        json={"token": tokens[1]},
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["status"] == "duplicate"
    assert body2["ticket_id"] == first_id
    assert body2["existing_ticket_id"] == first_id


def test_new_ticket_allowed_after_old_ticket_closed(make_client) -> None:
    client, app, _ = make_client()
    cust_token, tokens = _seed_pending_tickets(
        app, client, count=2, order_id="DMX-100002", category="refund_request"
    )

    r1 = client.post(
        "/api/actions/confirm",
        headers={"Authorization": f"Bearer {cust_token}"},
        json={"token": tokens[0]},
    )
    assert r1.status_code == 200
    first_id = r1.json()["ticket_id"]
    assert r1.json()["status"] == "confirmed"

    with app.state.session_factory() as db:
        t = db.get(Ticket, first_id)
        assert t is not None
        t.status = "closed"
        db.commit()

    r2 = client.post(
        "/api/actions/confirm",
        headers={"Authorization": f"Bearer {cust_token}"},
        json={"token": tokens[1]},
    )
    assert r2.status_code == 200
    assert r2.json()["status"] == "confirmed"
    assert r2.json()["ticket_id"] != first_id


def test_staff_reopen_resolved_ticket_conflict_returns_409(make_client) -> None:
    client, app, _ = make_client()
    cust_token = client.post("/api/session").json()["token"]
    claims = verify_session_token(cust_token, app.state.settings.SESSION_SECRET)
    now = datetime.now(timezone.utc)
    pw_hash, pw_salt = hash_password("StaffPass123!")

    with app.state.session_factory() as db:
        db.add(
            StaffUser(
                id=str(uuid.uuid4()),
                username="agent1",
                role="agent",
                password_hash=pw_hash,
                password_salt=pw_salt,
                is_active=True,
                created_at=now,
            )
        )
        db.add(
            Ticket(
                ticket_id="DMX-T-000101",
                session_id=claims.session_id,
                category="delivery_issue",
                priority="normal",
                summary_redacted="Resolved ticket",
                order_id="DMX-100009",
                status="resolved",
                created_at=now,
            )
        )
        db.add(
            Ticket(
                ticket_id="DMX-T-000102",
                session_id=claims.session_id,
                category="delivery_issue",
                priority="normal",
                summary_redacted="Active ticket",
                order_id="DMX-100009",
                status="open",
                created_at=now,
            )
        )
        db.commit()

    login = client.post("/api/staff/login", json={"username": "agent1", "password": "StaffPass123!"})
    assert login.status_code == 200
    staff_token = login.json()["token"]

    resp = client.patch(
        "/api/staff/tickets/DMX-T-000101/status",
        headers={"Authorization": f"Bearer {staff_token}"},
        json={"status": "in_progress"},
    )
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert "DMX-T-000102" in detail

    with app.state.session_factory() as db:
        t1 = db.get(Ticket, "DMX-T-000101")
        t2 = db.get(Ticket, "DMX-T-000102")
        assert t1 is not None and t1.status == "resolved"
        assert t2 is not None and t2.status == "open"
        audits = db.execute(
            select(StaffAuditLog).where(StaffAuditLog.event_type == "ticket_status_change")
        ).scalars().all()
        assert audits == []
