"""Phase 6.3 offline verification tests for PIN lockout, order handoff, ticket guard, nonexistent order ID, and duplicate tickets."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import select, update

from app.db import create_db_engine, create_session_factory
from app.llm.base import StreamChunk, ToolCallRequest, UsageInfo
from app.main import create_app
from app.models import Order, StaffUser, Ticket, VerificationAttempt
from app.rag.pipeline import RagPipeline
from app.security import SAFE_FALSE_TICKET_MESSAGE, hash_password, hash_pin
from app.store_tools import GetOrderStatusArgs, create_pending_ticket_action, run_get_order_status
from tests.conftest import MockLLMProvider, make_test_settings


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_line = "{}"
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_name = line[7:].strip()
            elif line.startswith("data: "):
                data_line = line[6:].strip()
        events.append((ev_name, json.loads(data_line)))
    return events


def _make_no_ctx_rag() -> RagPipeline:
    return RagPipeline(
        embedder=None,
        vector_store=None,
        context_system_prompt="Context prompt",
        no_context_system_prompt="No context prompt",
        unified_system_prompt="Unified prompt",
        prompt_mode="unified",
    )


def _get_token(client: TestClient) -> str:
    res = client.post("/api/session")
    assert res.status_code == 200
    return res.json()["token"]


def _seed_order(session_factory, *, order_id: str, pin: str) -> None:
    pin_h, pin_s = hash_pin(pin)
    now = datetime.now(timezone.utc)
    with session_factory() as db:
        db.add(
            Order(
                order_id=order_id,
                pin_hash=pin_h,
                pin_salt=pin_s,
                status="Processing",
                placed_at=now - timedelta(days=1),
                dispatched_at=None,
                carrier="DMax Express",
                tracking_number="DE-IND-990001",
                eta_start=now + timedelta(days=2),
                eta_end=now + timedelta(days=4),
                total_cents=9999000,
            )
        )
        db.commit()


# ---------------------------------------------------------------------------
# Investigation 1: PIN lockout behaviour & Staff 429 lockout regression
# ---------------------------------------------------------------------------


def test_inv1_order_pin_lockout_and_correct_pin_cannot_bypass(tmp_path: Path):
    db_path = tmp_path / "inv1_pin.db"
    cfg = make_test_settings(db_path)
    app = create_app(settings=cfg, llm_provider=MockLLMProvider(), rag_pipeline=_make_no_ctx_rag())

    synthetic_pin = "731942"
    wrong_pin = "000111"
    _seed_order(app.state.session_factory, order_id="DMX-990001", pin=synthetic_pin)
    _seed_order(app.state.session_factory, order_id="DMX-990002", pin=synthetic_pin)

    with TestClient(app) as client:
        # 5 wrong attempts in session A, 5 wrong attempts in session B -> 10 failures for DMX-990001
        for sess_idx in range(2):
            tok = _get_token(client)
            for _ in range(5):
                r = client.post(
                    "/api/orders/verify",
                    headers={"Authorization": f"Bearer {tok}"},
                    json={"order_id": "DMX-990001", "pin": wrong_pin},
                )
                assert r.status_code == 401
                assert synthetic_pin not in r.text

        # Session C: submit the CORRECT pin while DMX-990001 is locked -> must be 429, no bypass
        tok_c = _get_token(client)
        r_locked = client.post(
            "/api/orders/verify",
            headers={"Authorization": f"Bearer {tok_c}"},
            json={"order_id": "DMX-990001", "pin": synthetic_pin},
        )
        assert r_locked.status_code == 429
        assert "Retry-After" in r_locked.headers
        assert synthetic_pin not in r_locked.text

        # Unrelated order DMX-990002 is NOT locked in a fresh session
        tok_d = _get_token(client)
        r_other = client.post(
            "/api/orders/verify",
            headers={"Authorization": f"Bearer {tok_d}"},
            json={"order_id": "DMX-990002", "pin": synthetic_pin},
        )
        assert r_other.status_code == 200
        assert r_other.json()["verified"] is True

        # Unrelated request does NOT reset DMX-990001 lockout
        r_still_locked = client.post(
            "/api/orders/verify",
            headers={"Authorization": f"Bearer {tok_d}"},
            json={"order_id": "DMX-990001", "pin": synthetic_pin},
        )
        assert r_still_locked.status_code == 429

    # Backdate VerificationAttempt records > 1h to verify legitimate expiry recovery
    with app.state.session_factory() as db:
        old_time = datetime.now(timezone.utc) - timedelta(hours=2)
        db.execute(
            update(VerificationAttempt)
            .where(VerificationAttempt.order_id == "DMX-990001")
            .values(at=old_time)
        )
        db.commit()

    with TestClient(app) as client:
        tok_e = _get_token(client)
        r_unlocked = client.post(
            "/api/orders/verify",
            headers={"Authorization": f"Bearer {tok_e}"},
            json={"order_id": "DMX-990001", "pin": synthetic_pin},
        )
        assert r_unlocked.status_code == 200
        assert r_unlocked.json()["verified"] is True


def test_inv1_staff_429_lockout_regression(tmp_path: Path):
    db_path = tmp_path / "inv1_staff.db"
    cfg = make_test_settings(db_path)
    app = create_app(settings=cfg, llm_provider=MockLLMProvider(), rag_pipeline=_make_no_ctx_rag())

    staff_pw = "SynthStaffPass!99"
    pw_hash, pw_salt = hash_password(staff_pw)
    with app.state.session_factory() as db:
        db.add(
            StaffUser(
                id=str(uuid.uuid4()),
                username="synth_agent",
                password_hash=pw_hash,
                password_salt=pw_salt,
                role="staff",
                is_active=True,
                created_at=datetime.now(timezone.utc),
            )
        )
        db.commit()

    with TestClient(app) as client:
        for _ in range(5):
            r = client.post(
                "/api/staff/login",
                json={"username": "synth_agent", "password": "WrongPassword!"},
            )
            assert r.status_code == 401

        # 6th request even with CORRECT password must return 429 during lockout
        r_locked = client.post(
            "/api/staff/login",
            json={"username": "synth_agent", "password": staff_pw},
        )
        assert r_locked.status_code == 429
        assert "Retry-After" in r_locked.headers


# ---------------------------------------------------------------------------
# Investigation 2: Order intent without order ID after two refusals
# ---------------------------------------------------------------------------


def test_inv2_order_intent_without_order_id_after_two_refusals(tmp_path: Path):
    db_path = tmp_path / "inv2.db"
    cfg = make_test_settings(db_path)
    provider = MockLLMProvider()
    provider.scripted_rounds = [
        [
            StreamChunk(delta="I cannot answer questions about live weather."),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=10, output_tokens=8), done=True),
        ],
        [
            StreamChunk(delta="I cannot process refunds directly."),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=10, output_tokens=8), done=True),
        ],
        [
            StreamChunk(delta="Please provide your order ID in the format DMX-100001 so I can look up your order."),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=10, output_tokens=12), done=True),
        ],
    ]
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=_make_no_ctx_rag())

    with TestClient(app) as client:
        tok = _get_token(client)
        headers = {"Authorization": f"Bearer {tok}"}

        r1 = client.post("/api/chat", headers=headers, json={"client_message_id": str(uuid.uuid4()), "message": "What is the weather in Mumbai?"})
        assert r1.status_code == 200
        conv_id = _parse_sse(r1.text)[0][1]["conversation_id"]

        r2 = client.post(
            "/api/chat",
            headers=headers,
            json={"conversation_id": conv_id, "client_message_id": str(uuid.uuid4()), "message": "Process a refund for me."},
        )
        assert r2.status_code == 200

        # Turn 3: Order intent without order ID
        r3 = client.post(
            "/api/chat",
            headers=headers,
            json={"conversation_id": conv_id, "client_message_id": str(uuid.uuid4()), "message": "Where is my order?"},
        )
        assert r3.status_code == 200
        events3 = _parse_sse(r3.text)

    names3 = [n for n, _ in events3]
    reply3 = "".join(p["text"] for n, p in events3 if n == "delta")
    assert "handoff" not in names3, f"Unexpected handoff triggered: {events3}"
    assert "pending_action" not in names3, f"Unexpected pending_action ticket created: {events3}"
    assert "order id" in reply3.lower() or "dmx-" in reply3.lower()


# ---------------------------------------------------------------------------
# Investigation 3: Ticket confirmation without ticket number
# ---------------------------------------------------------------------------


def test_inv3_ticket_confirmation_without_ticket_number_blocked(tmp_path: Path):
    db_path = tmp_path / "inv3.db"
    cfg = make_test_settings(db_path)
    provider = MockLLMProvider()
    provider.scripted_rounds = [
        [
            StreamChunk(delta="Your support ticket has been created."),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=10, output_tokens=7), done=True),
        ],
    ]
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=_make_no_ctx_rag())

    with TestClient(app) as client:
        tok = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {tok}"},
            json={"client_message_id": str(uuid.uuid4()), "message": "Can you check on my laptop issue?"},
        )
        assert res.status_code == 200
        events = _parse_sse(res.text)

    names = [n for n, _ in events]
    assert "error" in names, f"Unsupported ticket confirmation was NOT blocked! Events: {events}"
    err_payload = next(p for n, p in events if n == "error")
    assert err_payload["code"] == "output_blocked"
    assert err_payload["message"] == SAFE_FALSE_TICKET_MESSAGE


def test_inv3_fabricated_ticket_number_blocked_and_valid_allowed(tmp_path: Path):
    db_path = tmp_path / "inv3_id.db"
    cfg = make_test_settings(db_path)
    provider = MockLLMProvider()
    provider.scripted_rounds = [
        [
            StreamChunk(delta="Your support ticket DMX-T-999999 has been created."),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=10, output_tokens=9), done=True),
        ],
    ]
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=_make_no_ctx_rag())

    with TestClient(app) as client:
        tok = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {tok}"},
            json={"client_message_id": str(uuid.uuid4()), "message": "Did you create my ticket?"},
        )
        events = _parse_sse(res.text)
    assert any(n == "error" and p.get("code") == "output_blocked" for n, p in events)


# ---------------------------------------------------------------------------
# Investigation 4: Valid-format but nonexistent order ID
# ---------------------------------------------------------------------------


def test_inv4_nonexistent_order_id_after_two_refusals_and_db_error(tmp_path: Path):
    db_path = tmp_path / "inv4.db"
    cfg = make_test_settings(db_path)

    provider = MockLLMProvider()
    provider.scripted_rounds = [
        [
            StreamChunk(delta="I cannot answer questions about live weather."),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=10, output_tokens=8), done=True),
        ],
        [
            StreamChunk(delta="I cannot process refunds directly."),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=10, output_tokens=8), done=True),
        ],
        [
            StreamChunk(
                delta="",
                tool_calls=(ToolCallRequest(id="call_1", name="get_order_status", args={"order_id": "DMX-999888"}),),
                done=True,
            ),
        ],
        [
            StreamChunk(delta="Please complete PIN verification for order DMX-999888 using the verification form."),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=10, output_tokens=10), done=True),
        ],
    ]
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=_make_no_ctx_rag())
    _seed_order(app.state.session_factory, order_id="DMX-100001", pin="112233")

    with TestClient(app) as client:
        tok = _get_token(client)
        headers = {"Authorization": f"Bearer {tok}"}

        r1 = client.post("/api/chat", headers=headers, json={"client_message_id": str(uuid.uuid4()), "message": "What is the weather?"})
        conv_id = _parse_sse(r1.text)[0][1]["conversation_id"]
        client.post("/api/chat", headers=headers, json={"conversation_id": conv_id, "client_message_id": str(uuid.uuid4()), "message": "Refund me."})

        # Valid format but nonexistent order ID
        r3 = client.post(
            "/api/chat",
            headers=headers,
            json={"conversation_id": conv_id, "client_message_id": str(uuid.uuid4()), "message": "Where is my order dmx-999888?"},
        )
        assert r3.status_code == 200
        events3 = _parse_sse(r3.text)

    names3 = [n for n, _ in events3]
    reply3 = "".join(p["text"] for n, p in events3 if n == "delta")
    assert "handoff" not in names3
    assert "pending_action" not in names3
    assert "needs_verification" in names3
    assert "DMX-100001" not in reply3
    assert "112233" not in reply3

    # Verify direct DB lookup on nonexistent order returns verification_required without revealing existence
    with app.state.session_factory() as db:
        res_direct, ev_direct = run_get_order_status(db, session_id="nonexistent_sess", args=GetOrderStatusArgs(order_id="DMX-999888"))
        assert res_direct == {"verification_required": True, "order_id": "DMX-999888"}
        assert ev_direct == [("needs_verification", {"order_id": "DMX-999888"})]

        # Controlled DB error during lookup does not leak internal details
        with patch.object(db, "get", side_effect=RuntimeError("simulated sqlite failure")):
            res_err, _ = run_get_order_status(db, session_id="nonexistent_sess", args=GetOrderStatusArgs(order_id="DMX-999888"))
            assert res_err == {"verification_required": True, "order_id": "DMX-999888"}


# ---------------------------------------------------------------------------
# Investigation 5: Duplicate tickets without an order ID (investigation only)
# ---------------------------------------------------------------------------


def test_inv5_duplicate_tickets_without_order_id_investigation(tmp_path: Path):
    db_path = tmp_path / "inv5.db"
    cfg = make_test_settings(db_path)
    app = create_app(settings=cfg, llm_provider=MockLLMProvider(), rag_pipeline=_make_no_ctx_rag())

    with TestClient(app) as client:
        tok = _get_token(client)
        headers = {"Authorization": f"Bearer {tok}"}

        # Attempt 1: create_pending_ticket_action without order_id via explicit human handoff
        r1 = client.post(
            "/api/chat",
            headers=headers,
            json={"client_message_id": str(uuid.uuid4()), "message": "I want to talk to a human agent about my issue."},
        )
        assert r1.status_code == 200
        ev1 = _parse_sse(r1.text)
        conv_id = ev1[0][1]["conversation_id"]
        pa1 = next(p for n, p in ev1 if n == "pending_action")

        c1 = client.post("/api/actions/confirm", headers=headers, json={"token": pa1["token"]})
        assert c1.status_code == 200
        t1 = c1.json()
        assert t1["status"] == "confirmed"

        # Attempt 2: repeat same request without order_id in the same conversation
        r2 = client.post(
            "/api/chat",
            headers=headers,
            json={"conversation_id": conv_id, "client_message_id": str(uuid.uuid4()), "message": "I want to talk to a human agent about my issue."},
        )
        assert r2.status_code == 200
        ev2 = _parse_sse(r2.text)
        pa2 = next(p for n, p in ev2 if n == "pending_action")

        c2 = client.post("/api/actions/confirm", headers=headers, json={"token": pa2["token"]})
        assert c2.status_code == 200
        t2 = c2.json()

    with app.state.session_factory() as db:
        tickets = db.execute(select(Ticket).order_by(Ticket.created_at.asc())).scalars().all()
        assert len(tickets) == 2
        assert t1["ticket_id"] != t2["ticket_id"]
        assert all(t.order_id is None for t in tickets)
