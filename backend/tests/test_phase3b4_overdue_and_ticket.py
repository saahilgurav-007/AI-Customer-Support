"""Phase 3B.4 tests: overdue reply guidance, 'is it here yet' follow-up, and 'yes'/'yes please' ticket confirm card."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.llm.base import StreamChunk, ToolCallRequest
from app.main import create_app
from app.models import Order, OrderVerification, Ticket
from app.prompts import load_system_prompt
from app.security import generate_canary
from app.store_tools import GetOrderStatusArgs, run_get_order_status, should_attach_tools
from app.tools.seed_data import seed_store
from tests.conftest import MockLLMProvider, make_test_settings, run_migrations
from tests.test_phase3a_security import _get_seeded_pin_for_test, _parse_sse


def _seeded_app(tmp_path: Path):
    db_path = tmp_path / "p3b4.db"
    cfg = make_test_settings(db_path)
    run_migrations(cfg.DATABASE_URL)
    provider = MockLLMProvider()
    app = create_app(settings=cfg, llm_provider=provider)
    seed_store(app.state.session_factory, demo_docs_path=None)
    return TestClient(app), app, provider, cfg


@pytest.mark.parametrize("msg", ["is it here yet", "Is it here yet?", "is it here"])
def test_should_attach_tools_is_it_here_yet(msg: str) -> None:
    assert should_attach_tools(msg, has_verified_order=False) is False
    assert should_attach_tools(msg, has_verified_order=True) is True


@pytest.mark.parametrize("reply", ["yes", "yes please", "Yes, please"])
def test_should_attach_tools_yes_after_ticket_offer(reply: str) -> None:
    assert should_attach_tools(reply, has_verified_order=True) is False
    assert (
        should_attach_tools(
            reply,
            prior_assistant_text="Our return window is 30 days.",
            has_verified_order=True,
        )
        is False
    )
    assert (
        should_attach_tools(
            reply,
            prior_assistant_text=(
                "Your order DMX-100001 is still confirmed. The original estimated delivery window "
                "has passed. Would you like me to create a support ticket?"
            ),
            has_verified_order=True,
        )
        is True
    )


def test_overdue_note_guides_status_past_window_and_variation(tmp_path: Path) -> None:
    client, app, _, _ = _seeded_app(tmp_path)
    tok = client.post("/api/session").json()["token"]
    headers = {"Authorization": f"Bearer {tok}"}
    pin_01 = _get_seeded_pin_for_test("DMX-100001")
    assert (
        client.post(
            "/api/orders/verify",
            headers=headers,
            json={"order_id": "DMX-100001", "pin": pin_01},
        ).status_code
        == 200
    )

    now = datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
    with app.state.session_factory() as db:
        order = db.get(Order, "DMX-100001")
        assert order is not None
        order.status = "confirmed"
        order.eta_end = now - timedelta(days=3)
        order.eta_start = order.eta_end - timedelta(days=2)
        db.commit()

        sess_id = db.execute(select(OrderVerification.session_id)).scalar_one()
        res, _ = run_get_order_status(
            db,
            session_id=sess_id,
            args=GetOrderStatusArgs(order_id="DMX-100001"),
            now=now,
        )

    order_data = res["order"]
    assert order_data["overdue"] is True
    note = order_data["overdue_note"].lower()
    assert "passed" in note
    assert "past" in note
    assert "status" in note
    assert "specific question" in note
    assert "do not invent" in note
    assert "repeat" in note
    assert "support ticket" in note


def test_overdue_is_it_here_yet_and_yes_please_produces_confirm_card_only(
    tmp_path: Path,
) -> None:
    client, app, provider, _ = _seeded_app(tmp_path)
    tok = client.post("/api/session").json()["token"]
    headers = {"Authorization": f"Bearer {tok}"}
    pin_01 = _get_seeded_pin_for_test("DMX-100001")
    assert (
        client.post(
            "/api/orders/verify",
            headers=headers,
            json={"order_id": "DMX-100001", "pin": pin_01},
        ).status_code
        == 200
    )

    with app.state.session_factory() as db:
        order = db.get(Order, "DMX-100001")
        assert order is not None
        order.status = "confirmed"
        order.eta_end = datetime.now(timezone.utc) - timedelta(days=3)
        order.eta_start = order.eta_end - timedelta(days=2)
        db.commit()

    # Turn 1: "is it here yet" attaches tools, calls get_order_status, offers support ticket
    provider.scripted_rounds = [
        [
            StreamChunk(
                tool_calls=(
                    ToolCallRequest(
                        id="t1",
                        name="get_order_status",
                        args={"order_id": "DMX-100001"},
                    ),
                ),
                done=True,
            )
        ],
        [
            StreamChunk(
                delta=(
                    "No, order DMX-100001 hasn't arrived yet — it is still confirmed and not yet dispatched. "
                    "Its original estimated delivery window has passed, and I don't have a new delivery date. "
                    "Would you like me to create a support ticket?"
                ),
                done=True,
            )
        ],
    ]
    r_t1 = client.post(
        "/api/chat",
        headers=headers,
        json={"client_message_id": "p3b4-t1", "message": "is it here yet"},
    )
    assert r_t1.status_code == 200
    assert provider.tool_calls_received[-2] is not None
    assert any(t.name == "get_order_status" for t in provider.tool_calls_received[-2])
    conv_id = _parse_sse(r_t1.text)[0][1]["conversation_id"]

    # Turn 2: "yes please" attaches tools (because prior turn offered a support ticket),
    # calls create_support_ticket -> emits pending_action (confirm card) without creating Ticket row
    provider.scripted_rounds = [
        [
            StreamChunk(
                tool_calls=(
                    ToolCallRequest(
                        id="t2",
                        name="create_support_ticket",
                        args={
                            "category": "order_issue",
                            "summary": "Verified order DMX-100001 is overdue past its original delivery window.",
                            "order_id": "DMX-100001",
                        },
                    ),
                ),
                done=True,
            )
        ],
        [
            StreamChunk(
                delta="I've prepared a pending support ticket for order DMX-100001. Please confirm it below.",
                done=True,
            )
        ],
    ]
    r_t2 = client.post(
        "/api/chat",
        headers=headers,
        json={
            "conversation_id": conv_id,
            "client_message_id": "p3b4-t2",
            "message": "yes please",
        },
    )
    assert r_t2.status_code == 200
    assert provider.tool_calls_received[-2] is not None
    assert any(t.name == "create_support_ticket" for t in provider.tool_calls_received[-2])

    events_t2 = _parse_sse(r_t2.text)
    pending_events = [data for name, data in events_t2 if name == "pending_action"]
    assert len(pending_events) == 1
    pa = pending_events[0]
    assert pa["action"] == "create_support_ticket"
    assert pa["order_id"] == "DMX-100001"
    assert pa["token"]

    # No ticket is created in DB before explicit user confirmation
    with app.state.session_factory() as db:
        ticket_count = db.execute(select(func.count(Ticket.ticket_id))).scalar_one()
        assert ticket_count == 0

    # Confirming the card creates the ticket
    r_conf = client.post(
        "/api/actions/confirm",
        headers=headers,
        json={"token": pa["token"]},
    )
    assert r_conf.status_code == 200
    conf_data = r_conf.json()
    assert conf_data["status"] == "confirmed"
    assert conf_data["order_id"] == "DMX-100001"

    with app.state.session_factory() as db:
        ticket_count = db.execute(select(func.count(Ticket.ticket_id))).scalar_one()
        assert ticket_count == 1


def test_prompt_v9_loads_with_overdue_variation_and_pending_ticket_rules() -> None:
    canary = generate_canary()
    v9 = load_system_prompt("DMax Assistant", "DMax", canary, "support_v9.md")
    assert canary in v9
    low = v9.lower()
    assert "is it here yet" in low
    assert "original estimated delivery window clearly labelled as past" in low
    assert "yes please" in low
    assert "never claim a ticket has been created" in low
