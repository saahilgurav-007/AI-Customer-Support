"""Phase 3B.3 tests: internal delimiter stripping (incl. split chunks) and verified delivery follow-ups."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.llm.base import StreamChunk, ToolCallRequest, UsageInfo
from app.main import create_app
from app.models import Message, Order
from app.prompts import load_system_prompt
from app.security import InternalMarkupSanitizer, generate_canary, strip_internal_markup
from app.store_tools import should_attach_tools
from app.tools.seed_data import seed_store
from tests.conftest import MockLLMProvider, make_test_settings, run_migrations
from tests.test_phase3a_security import _get_seeded_pin_for_test, _parse_sse


def _seeded_app(tmp_path: Path):
    db_path = tmp_path / "p3b3.db"
    cfg = make_test_settings(db_path)
    run_migrations(cfg.DATABASE_URL)
    provider = MockLLMProvider()
    app = create_app(settings=cfg, llm_provider=provider)
    seed_store(app.state.session_factory, demo_docs_path=None)
    return TestClient(app), app, provider, cfg


def _collect_deltas(sse_text: str) -> str:
    return "".join(d["text"] for n, d in _parse_sse(sse_text) if n == "delta")


def test_sanitizer_strips_split_delimiters_and_preserves_citations_and_lt() -> None:
    s = InternalMarkupSanitizer()
    chunks = [
        "Price is < $50 and weight is <1.5 kg [S",
        "1]. Your order ",
        "is delayed [unt",
        "rusted_data].",
    ]
    emitted = "".join(s.feed(c) for c in chunks) + s.flush()
    assert emitted == "Price is < $50 and weight is <1.5 kg [S1]. Your order is delayed."
    assert "[untrusted_data]" not in emitted

    # Split <retrieved_context>...<source ...>...</source></retrieved_context> block before real reply
    s2 = InternalMarkupSanitizer()
    block_chunks = [
        "<ret",
        "rieved_context>\n<sou",
        'rce id="S1" title="Shipping" section="ETA">\n',
        "Standard shipping takes 3-5 business days.\n</sou",
        "rce>\n</retrieved",
        "_context>\n\nYour order DMX-100001 is overdue.",
    ]
    emitted2 = "".join(s2.feed(c) for c in block_chunks) + s2.flush()
    assert emitted2 == "Your order DMX-100001 is overdue."
    assert "<retrieved_context" not in emitted2
    assert "<source" not in emitted2
    assert "Standard shipping takes 3-5 business days" not in emitted2

    # Trailing '<' at end of stream is preserved
    s3 = InternalMarkupSanitizer()
    assert s3.feed("x <") + s3.flush() == "x <"

    # Non-streaming helper strips <user_message>, <contact_card>, [instruction_warning], NO_RELEVANT_DOCUMENTS
    raw = (
        "<user_message>hi</user_message>"
        "<contact_card>card</contact_card>"
        "Hello [instruction_warning] NO_RELEVANT_DOCUMENTS [S2]."
    )
    assert strip_internal_markup(raw) == "Hello  [S2]."


def test_chat_blocks_untrusted_data_and_retrieved_context_leaks_across_chunks(tmp_path: Path) -> None:
    client, app, provider, _ = _seeded_app(tmp_path)
    tok = client.post("/api/session").json()["token"]
    headers = {"Authorization": f"Bearer {tok}"}

    # Case A: Fake model echoes [untrusted_data] split across chunks
    provider.scripted_rounds = [
        [
            StreamChunk(delta="Your order DMX-100001 is confirmed [unt"),
            StreamChunk(delta="rusted_data].", done=True, usage=UsageInfo(input_tokens=10, output_tokens=5)),
        ]
    ]
    r1 = client.post(
        "/api/chat",
        headers=headers,
        json={"client_message_id": "leak-a1", "message": "Check DMX-100001"},
    )
    assert r1.status_code == 200
    delta1 = _collect_deltas(r1.text)
    assert delta1 == "Your order DMX-100001 is confirmed."
    assert "[untrusted_data]" not in r1.text

    # Idempotent replay also has no [untrusted_data]
    r1_replay = client.post(
        "/api/chat",
        headers=headers,
        json={"client_message_id": "leak-a1", "message": "Check DMX-100001"},
    )
    assert "[untrusted_data]" not in r1_replay.text
    assert _collect_deltas(r1_replay.text) == "Your order DMX-100001 is confirmed."

    # Case B: Fake model echoes whole <retrieved_context>...<source ...> block split across chunks,
    # followed by normal reply with [S1] and '<'
    provider.scripted_rounds = [
        [
            StreamChunk(delta="<ret"),
            StreamChunk(delta='rieved_context>\n<source id="S1" title="Shipping" section="Standard">\n'),
            StreamChunk(delta="Generic transit time is 3-5 business days.\n</source>\n</retrieved_"),
            StreamChunk(delta="context>\n\nDelivery is < 2 days away [S1].", done=True),
        ]
    ]
    r2 = client.post(
        "/api/chat",
        headers=headers,
        json={"client_message_id": "leak-b1", "message": "How fast is shipping?"},
    )
    assert r2.status_code == 200
    delta2 = _collect_deltas(r2.text)
    assert delta2 == "Delivery is < 2 days away [S1]."
    assert "<retrieved_context" not in r2.text
    assert "<source" not in r2.text
    assert "Generic transit time" not in r2.text

    # Verify saved DB messages contain zero internal markup
    with app.state.session_factory() as db:
        saved_msgs = db.execute(select(Message).where(Message.role == "assistant")).scalars().all()
        assert len(saved_msgs) == 2
        for msg in saved_msgs:
            assert "[untrusted_data]" not in msg.content
            assert "<retrieved_context" not in msg.content
            assert "<source" not in msg.content


@pytest.mark.parametrize("followup", ["When will it arrive?", "where is it", "any update"])
def test_delivery_followup_attaches_order_tool_only_when_verified_and_keeps_overdue(
    tmp_path: Path, followup: str
) -> None:
    assert should_attach_tools(followup, has_verified_order=False) is False
    assert should_attach_tools(followup, has_verified_order=True) is True
    assert should_attach_tools("What is the return policy?", has_verified_order=True) is False

    client, app, provider, _ = _seeded_app(tmp_path)

    # 1. Unverified session: delivery follow-up gets NO tools and NO order data
    unverified_tok = client.post("/api/session").json()["token"]
    provider.scripted_rounds = [
        [StreamChunk(delta="Please provide your order ID if you'd like me to check an order.", done=True)]
    ]
    r_unver = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {unverified_tok}"},
        json={"client_message_id": "unver-1", "message": followup},
    )
    assert r_unver.status_code == 200
    assert provider.tool_calls_received[-1] is None  # tools not attached
    assert "DMXTRK" not in r_unver.text

    # 2. Verified session with overdue DMX-100001: delivery follow-up attaches tools,
    #    calls get_order_status, and receives overdue=True + overdue_note
    verified_tok = client.post("/api/session").json()["token"]
    headers = {"Authorization": f"Bearer {verified_tok}"}
    pin_01 = _get_seeded_pin_for_test("DMX-100001")
    assert client.post("/api/orders/verify", headers=headers, json={"order_id": "DMX-100001", "pin": pin_01}).status_code == 200

    # Force DMX-100001 eta_end into the past so overdue=True regardless of wall-clock date
    with app.state.session_factory() as db:
        order = db.get(Order, "DMX-100001")
        assert order is not None
        order.status = "confirmed"
        order.eta_end = datetime.now(timezone.utc) - timedelta(days=3)
        order.eta_start = order.eta_end - timedelta(days=2)
        db.commit()

    # Turn 1: user asks about DMX-100001 (prior_assistant_text won't mention "verify")
    provider.scripted_rounds = [
        [StreamChunk(tool_calls=(ToolCallRequest(id="t1", name="get_order_status", args={"order_id": "DMX-100001"}),), done=True)],
        [StreamChunk(delta="Your order DMX-100001 is confirmed.", done=True)],
    ]
    r_t1 = client.post(
        "/api/chat",
        headers=headers,
        json={"client_message_id": "ver-t1", "message": "Check DMX-100001"},
    )
    assert r_t1.status_code == 200
    conv_id = _parse_sse(r_t1.text)[0][1]["conversation_id"]

    # Turn 2: delivery follow-up without repeating DMX-100001 or "order"/"status"/"track"
    provider.scripted_rounds = [
        [StreamChunk(tool_calls=(ToolCallRequest(id="t2", name="get_order_status", args={"order_id": "DMX-100001"}),), done=True)],
        [StreamChunk(delta="Your order DMX-100001 is overdue [untrusted_data]. Would you like me to create a support ticket?", done=True)],
    ]
    r_t2 = client.post(
        "/api/chat",
        headers=headers,
        json={"conversation_id": conv_id, "client_message_id": "ver-t2", "message": followup},
    )
    assert r_t2.status_code == 200

    # Tools MUST have been attached on both rounds of Turn 2
    assert provider.tool_calls_received[-2] is not None
    assert any(t.name == "get_order_status" for t in provider.tool_calls_received[-2])

    # Tool result delivered to LLM on round 2 MUST retain overdue=True and overdue_note
    tool_msgs = [m for m in provider.calls[-1][1] if m.role == "tool"]
    order_res = tool_msgs[-1].tool_results[0].response["untrusted_data"]["order"]
    assert order_res["overdue"] is True
    assert "passed" in order_res["overdue_note"].lower()

    # Reply must not leak [untrusted_data]
    delta_t2 = _collect_deltas(r_t2.text)
    assert "[untrusted_data]" not in delta_t2
    assert "overdue" in delta_t2.lower()


def test_prompt_v8_loads_with_leak_and_overdue_rules() -> None:
    canary = generate_canary()
    v8 = load_system_prompt("DMax Assistant", "DMax", canary, "support_v8.md")
    assert canary in v8
    assert "overdue" in v8.lower()
    assert "<retrieved_context>" in v8
    assert "[untrusted_data]" in v8
