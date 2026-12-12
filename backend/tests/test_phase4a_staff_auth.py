"""Phase 4A tests: staff auth, RBAC, audit, CLI, duplicate ticket dedup, sanitizer drop, DB migration."""

from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import select

from app.models import Order, PendingAction, StaffAuditLog, StaffSession, StaffUser, Ticket
from app.security import (
    InternalMarkupSanitizer,
    hash_password,
    hash_pin,
    hash_staff_token,
    issue_action_token,
    strip_internal_markup,
)
from app.tools import staff as staff_cli
from tests.conftest import run_migrations


def _create_staff_user(app, *, username: str, password: str, role: str, is_active: bool = True) -> StaffUser:
    pw_hash, pw_salt = hash_password(password)
    user = StaffUser(
        id=str(uuid.uuid4()),
        username=username,
        role=role,
        password_hash=pw_hash,
        password_salt=pw_salt,
        is_active=is_active,
        created_at=datetime.now(timezone.utc),
        disabled_at=None if is_active else datetime.now(timezone.utc),
    )
    with app.state.session_factory() as db:
        db.add(user)
        db.commit()
    return user


def _seed_ticket(app, client, *, order_id: str | None = "DMX-100001", category: str = "delivery_issue") -> tuple[str, str]:
    sess_resp = client.post("/api/session")
    assert sess_resp.status_code == 200
    cust_token = sess_resp.json()["token"]
    from app.security import verify_session_token

    claims = verify_session_token(cust_token, app.state.settings.SESSION_SECRET)
    ticket_id = f"DMX-T-{uuid.uuid4().hex[:6].upper()}"
    with app.state.session_factory() as db:
        db.add(
            Ticket(
                ticket_id=ticket_id,
                session_id=claims.session_id,
                category=category,
                priority="normal",
                summary_redacted="Package delayed past ETA.",
                order_id=order_id,
                status="open",
                created_at=datetime.now(timezone.utc),
            )
        )
        db.commit()
    return cust_token, ticket_id


def test_staff_endpoints_rbac_and_token_isolation(make_client):
    client, app, _ = make_client()
    _create_staff_user(app, username="agent1", password="AgentPassword123!", role="agent")
    _create_staff_user(app, username="admin1", password="AdminPassword123!", role="admin")
    cust_token, ticket_id = _seed_ticket(app, client)

    agent_login = client.post("/api/staff/login", json={"username": "agent1", "password": "AgentPassword123!"})
    assert agent_login.status_code == 200
    agent_data = agent_login.json()
    agent_token = agent_data["token"]
    assert "." not in agent_token
    assert agent_data["user"]["role"] == "agent"

    admin_login = client.post("/api/staff/login", json={"username": "admin1", "password": "AdminPassword123!"})
    assert admin_login.status_code == 200
    admin_token = admin_login.json()["token"]

    # Staff token must NEVER work on customer endpoints
    for method, path, kwargs in [
        ("POST", "/api/chat", {"json": {"message": "hello", "client_message_id": "m1"}}),
        ("POST", "/api/orders/verify", {"json": {"order_id": "DMX-100001", "pin": "123456"}}),
        ("POST", "/api/actions/confirm", {"json": {"token": "fake"}}),
        ("POST", "/api/actions/cancel", {"json": {"token": "fake"}}),
    ]:
        r = client.request(method, path, headers={"Authorization": f"Bearer {agent_token}"}, **kwargs)
        assert r.status_code == 401, f"Expected 401 for staff token on {path}, got {r.status_code}"

    # Matrix: every staff endpoint x (no token, customer token, agent, admin)
    matrix = [
        ("GET", "/api/staff/me", {}, 401, 401, 200, 200),
        ("GET", "/api/staff/tickets", {}, 401, 401, 200, 200),
        ("GET", f"/api/staff/tickets/{ticket_id}", {}, 401, 401, 200, 200),
        ("PATCH", f"/api/staff/tickets/{ticket_id}/status", {"json": {"status": "closed"}}, 401, 401, 200, 200),
        ("GET", "/api/staff/audit", {}, 401, 401, 403, 200),
        ("POST", "/api/staff/logout", {}, 401, 401, 200, 200),
    ]
    for method, path, kwargs, exp_none, exp_cust, exp_agent, exp_admin in matrix:
        r_none = client.request(method, path, **kwargs)
        assert r_none.status_code == exp_none, f"{method} {path} (no token)"

        r_cust = client.request(method, path, headers={"Authorization": f"Bearer {cust_token}"}, **kwargs)
        assert r_cust.status_code == exp_cust, f"{method} {path} (customer token)"

        r_agent = client.request(method, path, headers={"Authorization": f"Bearer {agent_token}"}, **kwargs)
        assert r_agent.status_code == exp_agent, f"{method} {path} (agent token)"

        r_admin = client.request(method, path, headers={"Authorization": f"Bearer {admin_token}"}, **kwargs)
        assert r_admin.status_code == exp_admin, f"{method} {path} (admin token)"


def test_staff_session_hash_storage_expiry_and_revocation(make_client):
    client, app, _ = make_client()
    _create_staff_user(app, username="agent_exp", password="AgentPassword123!", role="agent")

    login = client.post("/api/staff/login", json={"username": "agent_exp", "password": "AgentPassword123!"})
    assert login.status_code == 200
    token = login.json()["token"]
    expires_at = datetime.fromisoformat(login.json()["expires_at"])
    now = datetime.now(timezone.utc)
    # 8h expiry check (within 7h59m .. 8h01m)
    delta_s = (expires_at - now).total_seconds()
    assert 7 * 3600 + 3500 <= delta_s <= 8 * 3600 + 60

    # Token is stored hashed, never in plaintext
    with app.state.session_factory() as db:
        sess = db.execute(
            select(StaffSession).where(StaffSession.token_hash == hash_staff_token(token))
        ).scalar_one_or_none()
        assert sess is not None
        assert sess.token_hash != token

        # Force-expire the session
        sess.expires_at = datetime.now(timezone.utc) - timedelta(seconds=5)
        db.commit()

    r_exp = client.get("/api/staff/me", headers={"Authorization": f"Bearer {token}"})
    assert r_exp.status_code == 401

    # Fresh login, then logout revokes token
    login2 = client.post("/api/staff/login", json={"username": "agent_exp", "password": "AgentPassword123!"})
    token2 = login2.json()["token"]
    assert client.get("/api/staff/me", headers={"Authorization": f"Bearer {token2}"}).status_code == 200
    assert client.post("/api/staff/logout", headers={"Authorization": f"Bearer {token2}"}).status_code == 200
    assert client.get("/api/staff/me", headers={"Authorization": f"Bearer {token2}"}).status_code == 401


def test_staff_login_generic_error_lockout_and_disabled_user(make_client):
    client, app, _ = make_client()
    _create_staff_user(app, username="agent_lock", password="CorrectPassword1!", role="agent")
    _create_staff_user(app, username="agent_off", password="CorrectPassword1!", role="agent", is_active=False)

    # Disabled user gets the exact same generic error as nonexistent/wrong password
    r_off = client.post("/api/staff/login", json={"username": "agent_off", "password": "CorrectPassword1!"})
    r_bad = client.post("/api/staff/login", json={"username": "agent_lock", "password": "WrongPassword!"})
    r_missing = client.post("/api/staff/login", json={"username": "no_such_user", "password": "WrongPassword!"})
    assert r_off.status_code == 401
    assert r_bad.status_code == 401
    assert r_missing.status_code == 401
    assert r_off.json()["detail"] == r_bad.json()["detail"] == r_missing.json()["detail"] == "Invalid credentials."

    # 4 more wrong attempts on agent_lock -> total 5 failures -> 6th attempt returns 429 lockout
    for _ in range(4):
        r = client.post("/api/staff/login", json={"username": "agent_lock", "password": "WrongPassword!"})
        assert r.status_code == 401

    r_locked = client.post("/api/staff/login", json={"username": "agent_lock", "password": "CorrectPassword1!"})
    assert r_locked.status_code == 429
    assert "Retry-After" in r_locked.headers

    # IP lockout across distinct usernames (7 failures so far + 3 more = 10 failures from same IP)
    for idx in range(3):
        r = client.post("/api/staff/login", json={"username": f"probe_{idx}", "password": "WrongPassword!"})
        assert r.status_code == 401

    r_ip_locked = client.post("/api/staff/login", json={"username": "probe_next", "password": "WrongPassword!"})
    assert r_ip_locked.status_code == 429
    assert "Retry-After" in r_ip_locked.headers


def test_staff_audit_log_events_and_no_secret_leakage(make_client):
    client, app, _ = make_client()
    _create_staff_user(app, username="audit_admin", password="SecretAdminPassword99!", role="admin")
    _, ticket_id = _seed_ticket(app, client)

    # 1. Failed login
    client.post("/api/staff/login", json={"username": "audit_admin", "password": "WrongSecretPassword!"})
    # 2. Successful login
    login = client.post("/api/staff/login", json={"username": "audit_admin", "password": "SecretAdminPassword99!"})
    token = login.json()["token"]
    # 3. Ticket view
    assert client.get(f"/api/staff/tickets/{ticket_id}", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    # 4. Ticket status change
    assert (
        client.patch(
            f"/api/staff/tickets/{ticket_id}/status",
            headers={"Authorization": f"Bearer {token}"},
            json={"status": "closed"},
        ).status_code
        == 200
    )
    # 5. View audit log before logout
    audit_resp = client.get("/api/staff/audit", headers={"Authorization": f"Bearer {token}"})
    assert audit_resp.status_code == 200
    events = [e["event_type"] for e in audit_resp.json()["entries"]]
    assert "login_failure" in events
    assert "login_success" in events
    assert "ticket_view" in events
    assert "ticket_status_change" in events

    # 6. Logout
    assert client.post("/api/staff/logout", headers={"Authorization": f"Bearer {token}"}).status_code == 200

    # Verify DB audit rows contain zero passwords, tokens, PINs, or ticket message text
    with app.state.session_factory() as db:
        rows = db.execute(select(StaffAuditLog)).scalars().all()
        assert any(r.event_type == "logout" for r in rows)
        serialized = json.dumps(
            [{"event": r.event_type, "detail": r.detail_json, "target": r.target_id} for r in rows]
        )
        assert "SecretAdminPassword99!" not in serialized
        assert "WrongSecretPassword!" not in serialized
        assert token not in serialized
        assert "Package delayed past ETA." not in serialized


def test_staff_cli_create_getpass_and_disable_revokes_sessions(make_client, monkeypatch):
    client, app, cfg = make_client()
    monkeypatch.setenv("DATABASE_URL", cfg.DATABASE_URL)

    # CLI must reject --password argument
    with pytest.raises(SystemExit):
        staff_cli.main(["create", "--username", "cli_agent", "--role", "agent", "--password", "nope"])

    # Mock getpass for interactive create
    prompts = iter(["CliSecretPass123!", "CliSecretPass123!"])
    monkeypatch.setattr(staff_cli.getpass, "getpass", lambda _prompt="": next(prompts))
    rc = staff_cli.main(["create", "--username", "cli_agent", "--role", "agent"])
    assert rc == 0

    login = client.post("/api/staff/login", json={"username": "cli_agent", "password": "CliSecretPass123!"})
    assert login.status_code == 200
    token = login.json()["token"]
    assert client.get("/api/staff/me", headers={"Authorization": f"Bearer {token}"}).status_code == 200

    # Disable via CLI -> revokes active session immediately
    assert staff_cli.main(["disable", "--username", "cli_agent"]) == 0
    assert client.get("/api/staff/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    assert client.post("/api/staff/login", json={"username": "cli_agent", "password": "CliSecretPass123!"}).status_code == 401


def test_duplicate_open_ticket_enforced_at_confirm(make_client):
    client, app, _ = make_client()
    cust_token, existing_ticket_id = _seed_ticket(app, client, order_id="DMX-100001", category="delivery_issue")
    from app.security import verify_session_token

    claims = verify_session_token(cust_token, app.state.settings.SESSION_SECRET)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=10)
    token_id = str(uuid.uuid4())
    with app.state.session_factory() as db:
        db.add(
            PendingAction(
                token_id=token_id,
                session_id=claims.session_id,
                action="create_support_ticket",
                payload_json=json.dumps(
                    {
                        "category": "delivery_issue",
                        "priority": "normal",
                        "summary_redacted": "Still waiting on delivery.",
                        "order_id": "DMX-100001",
                    }
                ),
                expires_at=expires_at,
                used_at=None,
            )
        )
        db.commit()

    signed = issue_action_token(
        token_id=token_id,
        session_id=claims.session_id,
        action="create_support_ticket",
        expires_at=expires_at,
        secret=app.state.settings.SESSION_SECRET,
    )
    resp = client.post(
        "/api/actions/confirm",
        headers={"Authorization": f"Bearer {cust_token}"},
        json={"token": signed},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "duplicate"
    assert body["ticket_id"] == existing_ticket_id
    assert body["existing_ticket_id"] == existing_ticket_id
    assert existing_ticket_id in body["message"]

    with app.state.session_factory() as db:
        tickets = db.execute(select(Ticket).where(Ticket.order_id == "DMX-100001")).scalars().all()
        assert len(tickets) == 1


def test_internal_markup_sanitizer_drops_unclosed_and_oversized_blocks():
    # Unclosed block in streaming mode must be dropped, not printed
    s1 = InternalMarkupSanitizer()
    out1 = s1.feed("Visible prefix. <retrieved_context>SECRET PROMPT DATA")
    out1 += s1.flush()
    assert out1 == "Visible prefix. "
    assert "SECRET PROMPT DATA" not in out1

    # Unclosed block in non-streaming strip_internal_markup
    out2 = strip_internal_markup("Hello <source id='1'>leaked internal chunk")
    assert out2 == "Hello "
    assert "leaked internal chunk" not in out2

    # Oversized internal block (> max_block_buffer) must be dropped, not printed
    s3 = InternalMarkupSanitizer(max_block_buffer=50)
    out3 = s3.feed("Before ")
    out3 += s3.feed("<retrieved_context>" + ("X" * 200))
    out3 += s3.feed("</retrieved_context> After")
    out3 += s3.flush()
    assert out3 == "Before After"
    assert "X" not in out3

    # Oversized AND unclosed block must also be dropped completely
    s4 = InternalMarkupSanitizer(max_block_buffer=50)
    out4 = s4.feed("Start <contact_card>" + ("Y" * 200))
    out4 += s4.flush()
    assert out4 == "Start "
    assert "Y" not in out4


def test_migration_on_copy_of_existing_database(tmp_path: Path):
    src_db = Path(__file__).resolve().parent.parent / "data" / "dmax_support.db"
    if not src_db.exists():
        pytest.skip("No existing backend/data/dmax_support.db to test migration against")

    copy_db = tmp_path / "dmax_support_copy.db"
    shutil.copy2(src_db, copy_db)

    with sqlite3.connect(copy_db) as conn:
        before_orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        before_products = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]

    run_migrations(f"sqlite:///{copy_db.as_posix()}")

    with sqlite3.connect(copy_db) as conn:
        after_orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        after_products = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert after_orders == before_orders
        assert after_products == before_products
        assert {"staff_users", "staff_sessions", "staff_login_attempts", "staff_audit_log"}.issubset(tables)
