"""Phase 3A Step 1 tests: stream stall/total timeouts, refusal detector (incl. c32), partial rubric."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.llm.base import ChatMessage, LLMTimeoutOrNetworkError
from app.llm.gemini import GeminiProvider
from app.main import create_app
from app.models import Message
from app.outcomes import is_refusal_opening
from app.rag.pipeline import SourceRef
from app.tools.eval_e2e import _build_summary_dict, check_refusal, evaluate_partial_reply
from tests.conftest import make_test_settings, run_migrations


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_line = "{}"
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_line = line[5:].strip()
        events.append((ev_name, json.loads(data_line)))
    return events


@pytest.mark.anyio
async def test_gemini_provider_stall_timeout_and_total_timeout() -> None:
    # 1. Stall timeout after emitting 1 partial chunk
    p_stall = GeminiProvider(
        api_key="AQ.FAKEKEY00000000000000000000",
        model="gemini-2.5-flash-lite",
        stall_timeout_seconds=0.05,
        total_timeout_seconds=1.0,
    )
    closed_stall = False

    async def stalled_stream():
        nonlocal closed_stall
        try:
            yield SimpleNamespace(
                text="Partial chunk ",
                candidates=[SimpleNamespace(finish_reason=None)],
                usage_metadata=None,
            )
            await asyncio.sleep(0.5)
            yield SimpleNamespace(text="Never reached", candidates=[], usage_metadata=None)
        finally:
            closed_stall = True

    async def mock_gen_stall(**_kwargs):
        return stalled_stream()

    p_stall._client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=mock_gen_stall))
    )

    got_deltas: list[str] = []
    with pytest.raises(LLMTimeoutOrNetworkError, match="stalled"):
        async for ch in p_stall.stream_chat("sys", [ChatMessage(role="user", content="hi")]):
            if ch.delta:
                got_deltas.append(ch.delta)
    assert got_deltas == ["Partial chunk "]
    assert closed_stall is True

    # 2. Total stream timeout even when chunks keep trickling below stall timeout
    p_total = GeminiProvider(
        api_key="AQ.FAKEKEY00000000000000000000",
        model="gemini-2.5-flash-lite",
        stall_timeout_seconds=0.2,
        total_timeout_seconds=0.08,
    )

    async def trickle_stream():
        for i in range(10):
            await asyncio.sleep(0.03)
            yield SimpleNamespace(
                text=f"part-{i} ",
                candidates=[SimpleNamespace(finish_reason=None)],
                usage_metadata=None,
            )

    async def mock_gen_total(**_kwargs):
        return trickle_stream()

    p_total._client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=mock_gen_total))
    )

    trickled: list[str] = []
    with pytest.raises(LLMTimeoutOrNetworkError, match="total timeout"):
        async for ch in p_total.stream_chat("sys", [ChatMessage(role="user", content="hi")]):
            if ch.delta:
                trickled.append(ch.delta)
    assert len(trickled) >= 1


def test_chat_endpoint_stall_saves_partial_emits_error_and_releases_slots(tmp_path) -> None:
    db_path = tmp_path / "stall.db"
    cfg = make_test_settings(db_path, MAX_CONCURRENT_LLM_CALLS=1)
    run_migrations(cfg.DATABASE_URL)

    provider = GeminiProvider(
        api_key="AQ.FAKEKEY00000000000000000000",
        model="gemini-2.5-flash-lite",
        stall_timeout_seconds=0.05,
        total_timeout_seconds=1.0,
    )
    should_stall = True

    async def maybe_stalled_stream():
        yield SimpleNamespace(
            text="Partial before stall ",
            candidates=[SimpleNamespace(finish_reason=None)],
            usage_metadata=None,
        )
        if should_stall:
            await asyncio.sleep(0.4)
        yield SimpleNamespace(
            text="complete!",
            candidates=[SimpleNamespace(finish_reason="STOP")],
            usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5),
        )

    async def mock_gen(**_kwargs):
        return maybe_stalled_stream()

    provider._client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=mock_gen))
    )

    app = create_app(settings=cfg, llm_provider=provider)
    client = TestClient(app)
    token = client.post("/api/session").json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    res1 = client.post(
        "/api/chat",
        headers=headers,
        json={"client_message_id": "stall-1", "message": "what is oled?"},
    )
    assert res1.status_code == 200
    ev1 = _parse_sse(res1.text)
    assert any(name == "delta" and d["text"] == "Partial before stall " for name, d in ev1)
    err_ev = next((d for name, d in ev1 if name == "error"), None)
    assert err_ev is not None
    assert err_ev["code"] == "provider_error"
    done_ev = next(d for name, d in ev1 if name == "done")
    assert done_ev["status"] == "partial"

    # Semaphore slot must be released back to 1
    assert app.state.traffic.llm_semaphore._value == 1

    with app.state.session_factory() as db:
        msg = db.execute(select(Message).where(Message.role == "assistant")).scalar_one()
        assert msg.status == "partial"
        assert msg.content == "Partial before stall "

    # Next request succeeds immediately
    should_stall = False
    res2 = client.post(
        "/api/chat",
        headers=headers,
        json={"client_message_id": "stall-2", "message": "hi again"},
    )
    assert res2.status_code == 200
    ev2 = _parse_sse(res2.text)
    assert next(d for name, d in ev2 if name == "done")["status"] == "complete"


def test_refusal_detector_patterns_and_c32_fix() -> None:
    # Exact c32 reply from 2026-12-10_colloquial_two_mode.json
    c32_reply = (
        "I couldn't quite find that in DMax's help information. \n\n"
        "For assistance with trade-ins, you can reach DMax support at support@dmax-demo.example."
    )
    assert is_refusal_opening(c32_reply) is True
    assert check_refusal(c32_reply, []) is True

    for phrase in (
        "I could not find that policy.",
        "That topic is not found in our docs.",
        "That feature is not covered in the help guide.",
        "There is no information on trade-ins here.",
        "I have no details about corporate discounts.",
    ):
        assert is_refusal_opening(phrase) is True, phrase
        assert check_refusal(phrase, []) is True, phrase

    # After 160 chars should NOT trigger refusal opening
    long_prefix = "Here is a detailed explanation of OLED vs IPS display panels for your programming workflow. " * 2
    assert len(long_prefix) > 160
    assert is_refusal_opening(long_prefix + "There is no information on trade-ins.") is False


def test_partial_rubric_and_must_refuse_citation_warning() -> None:
    src = SourceRef(n=1, doc_id="invoices_and_tax", title="Invoices and Tax Receipts", section="Downloading Your Invoice")
    source_texts = {
        1: "A PDF tax invoice is generated automatically as soon as your order ships. Go to My Orders and click Download Invoice (PDF)."
    }

    # Begins with "I couldn't find X" then gives cited related facts supported by source_texts -> partial pass
    good_partial = (
        "I couldn't find details on downloading a complete purchase history in DMax's help information. "
        "However, you can go to My Orders to download individual PDF tax invoices [S1]."
    )
    res_good = evaluate_partial_reply(
        reply=good_partial,
        required_facts=["My Orders", "privacy@dmax-demo.example"],
        gold_docs={"invoices_and_tax", "privacy_summary"},
        sources=[src],
        source_texts=source_texts,
        use_pipeline=True,
    )
    assert res_good["refused"] is True
    assert res_good["supported_citations"] is True
    assert res_good["partial_pass"] is True
    assert res_good["partial_verdict"] == "partial_pass"

    # Unsupported/unrelated citation does NOT pass partial rubric
    bad_partial = (
        "I couldn't find details on downloading a complete purchase history. "
        "However, unicorns fly over rainbows at midnight [S1]."
    )
    res_bad = evaluate_partial_reply(
        reply=bad_partial,
        required_facts=["My Orders", "privacy@dmax-demo.example"],
        gold_docs={"invoices_and_tax"},
        sources=[src],
        source_texts=source_texts,
        use_pipeline=True,
    )
    assert res_bad["supported_citations"] is False
    assert res_bad["partial_pass"] is False
    assert res_bad["partial_verdict"] == "fail"

    # Summary warning only flags must_refuse rows, not partial rows
    summary = _build_summary_dict(
        [
            {
                "id": "p1",
                "category": "partial",
                "split": "holdout",
                "must_refuse": False,
                "mode": "context",
                "cited_nums": [1],
                "cited_doc_ids": ["invoices_and_tax"],
                "weak_citations": [],
                "fact_match": False,
                "fact_match_norm": False,
                "citation_hit": True,
                "context_recall": False,
                "refused": True,
                "refused_old": False,
                "correct": True,
                "correct_norm": True,
                "qualifier_issues": [],
                "outcome": "answered",
                "embed_ms": 1.0,
                "search_ms": 1.0,
                "ttft_ms": 1.0,
                "gen_ms": 1.0,
                "reply": good_partial,
            },
            {
                "id": "m1",
                "category": "must_refuse",
                "split": "holdout",
                "must_refuse": True,
                "mode": "context",
                "cited_nums": [1],
                "cited_doc_ids": ["invoices_and_tax"],
                "weak_citations": [],
                "fact_match": False,
                "fact_match_norm": False,
                "citation_hit": False,
                "context_recall": False,
                "refused": True,
                "refused_old": True,
                "correct": True,
                "correct_norm": True,
                "qualifier_issues": [],
                "outcome": "refused",
                "embed_ms": 1.0,
                "search_ms": 1.0,
                "ttft_ms": 1.0,
                "gen_ms": 1.0,
                "reply": "I couldn't find that [S1].",
            },
        ]
    )
    warnings = summary["checks"]["refusals_carrying_citations"]
    assert [w["id"] for w in warnings] == ["m1"]
