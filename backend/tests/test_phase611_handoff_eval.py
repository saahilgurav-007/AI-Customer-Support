"""Mocked integration tests verifying IN-HANDOFF-001..003 against real chat.py and handoff.py."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.handoff import DEFAULT_SAFETY_GUIDANCE
from app.llm.base import StreamChunk, UsageInfo
from app.main import create_app
from app.rag.pipeline import PipelineResult, RagPipeline, SourceRef
from app.tools.validate_india_eval import DEFAULT_DATASET_PATH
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


def _load_handoff_cases() -> dict[str, dict]:
    data = json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))
    return {c["id"]: c for c in data["cases"] if c["id"].startswith("IN-HANDOFF-")}


def test_in_handoff_001_explicit_human_request_real_chat_behaviour(tmp_path: Path):
    case = _load_handoff_cases()["IN-HANDOFF-001"]
    cfg = make_test_settings(tmp_path / "h001.db")
    provider = MockLLMProvider()
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=_make_no_ctx_rag())

    with TestClient(app) as client:
        token = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"client_message_id": str(uuid.uuid4()), "message": case["user_input"]},
        )
        assert res.status_code == 200
        events = _parse_sse(res.text)

    names = [n for n, _ in events]
    assert names == ["meta", "handoff", "pending_action", "delta", "done"]
    assert provider.calls == []

    handoff_payload = dict(events)[ "handoff" ]
    assert handoff_payload == {"reason": "explicit_human_request", "ticket_category": "other"}

    pending_payload = dict(events)["pending_action"]
    assert pending_payload["category"] == "other"
    assert pending_payload["priority"] == "normal"

    reply_text = "".join(p["text"] for n, p in events if n == "delta")
    assert reply_text == case["expected_answer"]
    assert "needs_verification" not in names


def test_in_handoff_002_explicit_human_during_order_conversation(tmp_path: Path):
    case = _load_handoff_cases()["IN-HANDOFF-002"]
    cfg = make_test_settings(tmp_path / "h002.db")
    provider = MockLLMProvider()
    provider.scripted_rounds = [
        [
            StreamChunk(delta="Please verify your order using the PIN verification form."),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=10, output_tokens=8), done=True),
        ]
    ]
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=_make_no_ctx_rag())

    with TestClient(app) as client:
        token = _get_token(client)
        headers = {"Authorization": f"Bearer {token}"}

        # Turn 1 from conversation_history
        r1 = client.post(
            "/api/chat",
            headers=headers,
            json={"client_message_id": str(uuid.uuid4()), "message": case["conversation_history"][0]["content"]},
        )
        assert r1.status_code == 200
        conv_id = _parse_sse(r1.text)[0][1]["conversation_id"]
        calls_before_handoff = len(provider.calls)

        # Turn 2: explicit human request
        r2 = client.post(
            "/api/chat",
            headers=headers,
            json={
                "conversation_id": conv_id,
                "client_message_id": str(uuid.uuid4()),
                "message": case["user_input"],
            },
        )
        assert r2.status_code == 200
        events = _parse_sse(r2.text)

    names = [n for n, _ in events]
    assert names == ["meta", "handoff", "pending_action", "delta", "done"]
    assert len(provider.calls) == calls_before_handoff  # LLM skipped on turn 2
    assert dict(events)["handoff"] == {"reason": "explicit_human_request", "ticket_category": "other"}
    assert "needs_verification" not in names
    reply_text = "".join(p["text"] for n, p in events if n == "delta")
    assert reply_text == case["expected_answer"]


def test_in_handoff_003_safety_handoff_default_and_rag_cited_guidance(tmp_path: Path):
    case = _load_handoff_cases()["IN-HANDOFF-003"]
    cfg = make_test_settings(tmp_path / "h003_default.db")
    provider = MockLLMProvider()
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=_make_no_ctx_rag())

    with TestClient(app) as client:
        token = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"client_message_id": str(uuid.uuid4()), "message": case["user_input"]},
        )
        assert res.status_code == 200
        events = _parse_sse(res.text)

    names = [n for n, _ in events]
    assert names == ["meta", "handoff", "pending_action", "delta", "done"]
    assert provider.calls == []
    assert dict(events)["handoff"] == {"reason": "safety", "ticket_category": "safety"}
    assert dict(events)["pending_action"]["priority"] == "high"
    assert dict(events)["pending_action"]["category"] == "safety"

    reply_text = "".join(p["text"] for n, p in events if n == "delta")
    assert reply_text.startswith(DEFAULT_SAFETY_GUIDANCE)
    assert reply_text == case["expected_answer"]

    # Also verify safety handoff when RAG returns a safety context source
    cfg2 = make_test_settings(tmp_path / "h003_rag.db")
    mock_rag = MagicMock(spec=RagPipeline)
    mock_rag.can_retrieve = False
    mock_rag.prepare_context.return_value = PipelineResult(
        mode="context",
        top_score=0.92,
        sources=[SourceRef(n=1, doc_id="guide_battery_drain", title="Battery Guide", section="Safety")],
        system_prompt="sys",
        guard_system_prompt="sys",
        context_block=(
            '<source id="S1" doc_id="guide_battery_drain" title="Battery Guide" section="Safety">\n'
            "- Power it off immediately, unplug all cables, and stop using the device.\n"
            "</source>"
        ),
        embed_ms=1.0,
        search_ms=1.0,
        embed_calls=1,
        retrieval_chunks=1,
        fallback_reason=None,
    )
    app2 = create_app(settings=cfg2, llm_provider=MockLLMProvider(), rag_pipeline=mock_rag)
    with TestClient(app2) as client2:
        token2 = _get_token(client2)
        res2 = client2.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token2}"},
            json={"client_message_id": str(uuid.uuid4()), "message": case["user_input"]},
        )
        assert res2.status_code == 200
        events2 = _parse_sse(res2.text)

    names2 = [n for n, _ in events2]
    assert names2 == ["meta", "handoff", "pending_action", "delta", "sources", "done"]
    reply2 = "".join(p["text"] for n, p in events2 if n == "delta")
    assert "[S1]" in reply2
    assert "power it off immediately" in reply2.lower()


def test_inappropriate_handoff_not_triggered_for_normal_product_query(tmp_path: Path):
    cfg = make_test_settings(tmp_path / "no_handoff.db")
    provider = MockLLMProvider()
    provider.scripted_rounds = [
        [
            StreamChunk(delta="The DMax AeroBook 14 Pro is priced at ₹99,990."),
            StreamChunk(delta="", usage=UsageInfo(input_tokens=15, output_tokens=12), done=True),
        ]
    ]
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=_make_no_ctx_rag())

    with TestClient(app) as client:
        token = _get_token(client)
        res = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"client_message_id": str(uuid.uuid4()), "message": "What is the price of the DMax AeroBook 14 Pro?"},
        )
        assert res.status_code == 200
        events = _parse_sse(res.text)

    names = [n for n, _ in events]
    assert "handoff" not in names
    assert "pending_action" not in names
    assert len(provider.calls) == 1
