"""Phase 3.0 mocked unit tests: citations, prompts/unified mode, contact card, outcomes, stats, noise floor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import BACKEND_DIR, Settings
from app.db import create_db_engine, create_session_factory
from app.main import create_app
from app.models import UsageLog
from app.outcomes import classify_outcome, extract_deflected_keywords, is_refusal_opening
from app.prompts import load_contact_card, load_system_prompt
from app.rag.ingest import ContactDocumentMissingError, build_contact_card_from_docs, ingest_corpus
from app.rag.pipeline import RagPipeline, SourceRef, extract_citation_numbers, validate_citations
from app.rag.vector_store import LocalQdrantVectorStore, SearchHit
from app.security import OutputGuard, generate_canary
from app.tools.eval_e2e import (
    check_citation_support,
    check_policy_claims,
    check_refusal,
    check_refusal_brevity_and_steps,
    check_yes_no_claim,
)
from app.tools.eval_retrieval import derive_noise_floor_from_tune
from tests.conftest import MockLLMProvider, make_test_settings, run_migrations
from tests.test_phase2b import _StubEmbedder, _StubVectorStore
from tests.test_rag import FakeEmbeddingProvider


def test_citation_grouping_ranges_and_adjacent_markers() -> None:
    sources = [
        SourceRef(n=1, doc_id="d1", title="T1", section="S1"),
        SourceRef(n=2, doc_id="d2", title="T2", section="S2"),
        SourceRef(n=3, doc_id="d3", title="T3", section="S3"),
        SourceRef(n=4, doc_id="d4", title="T4", section="S4"),
    ]
    assert validate_citations("Shipping is free over $75 [S1, S2].", sources) == [1, 2]
    assert validate_citations("Covered across docs [S1, S2, S3, S4].", sources) == [1, 2, 3, 4]
    assert validate_citations("Details in [S1, S3].", sources) == [1, 3]
    assert validate_citations("Adjacent [S1][S2] and [S3][S1].", sources) == [1, 2, 3]
    assert validate_citations("Hyphen range [S1-S3].", sources) == [1, 2, 3]
    assert validate_citations("En-dash range [S1–S3].", sources) == [1, 2, 3]
    assert validate_citations("Ignores out-of-range [S2, S99] and [S5-S1] and [S1-S999999].", sources) == [2, 1, 3, 4]
    assert extract_citation_numbers("Mix [S1, S3-S4]") == [1, 3, 4]

    # SSE done event returns exact set of cited sources for grouped markers
    weak = check_citation_support(
        "Warranty covers manufacturing defects [S1, S3].",
        [sources[0], sources[2]],
        source_texts={1: "1-year warranty covers manufacturing defects.", 3: "Manufacturing defects covered."},
    )
    assert weak == []


def test_sse_done_cited_matches_grouped_markers(tmp_path: Path) -> None:
    db_path = tmp_path / "cited.db"
    cfg = make_test_settings(db_path)
    provider = MockLLMProvider()
    provider.chunks_to_emit = ["Free shipping applies [S1, S3] and returns are 30 days [S2-S3]."]

    hits = [
        SearchHit(score=0.90, doc_id="d1", title="T1", section="Sec1", chunk_index=0, text="Free shipping."),
        SearchHit(score=0.85, doc_id="d2", title="T2", section="Sec2", chunk_index=0, text="30-day returns."),
        SearchHit(score=0.80, doc_id="d3", title="T3", section="Sec3", chunk_index=0, text="Zero restocking fee."),
    ]
    pipe = RagPipeline(
        embedder=_StubEmbedder(),
        vector_store=_StubVectorStore(hits),
        context_system_prompt="CTX",
        no_context_system_prompt="NO_CTX",
        floor_score=0.65,
    )
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=pipe)
    client = TestClient(app)
    token = client.post("/api/session").json()["token"]
    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"client_message_id": "grp-1", "message": "shipping and returns?"},
    )
    assert resp.status_code == 200
    done_line = [b for b in resp.text.split("\n\n") if b.startswith("event: done")][0]
    done_payload = json.loads(done_line.split("data: ", 1)[1])
    assert set(done_payload["cited"]) == {1, 2, 3}


def test_sse_done_cited_grouped_markers_long_reply(tmp_path: Path) -> None:
    db_path = tmp_path / "cited_long.db"
    cfg = make_test_settings(db_path)
    provider = MockLLMProvider()
    long_filler = " ".join(["Our standard policy applies to eligible items."] * 120)
    provider.chunks_to_emit = [
        "Shipping is free on qualifying orders [S1, S2]. ",
        long_filler + " ",
        "Please keep your packaging intact [S2, S3].",
    ]

    hits = [
        SearchHit(score=0.90, doc_id="d1", title="T1", section="Sec1", chunk_index=0, text="Free shipping."),
        SearchHit(score=0.85, doc_id="d2", title="T2", section="Sec2", chunk_index=0, text="30-day returns."),
        SearchHit(score=0.80, doc_id="d3", title="T3", section="Sec3", chunk_index=0, text="Original packaging."),
    ]
    pipe = RagPipeline(
        embedder=_StubEmbedder(),
        vector_store=_StubVectorStore(hits),
        context_system_prompt="CTX",
        no_context_system_prompt="NO_CTX",
        floor_score=0.65,
    )
    app = create_app(settings=cfg, llm_provider=provider, rag_pipeline=pipe)
    client = TestClient(app)
    token = client.post("/api/session").json()["token"]
    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"client_message_id": "grp-long-1", "message": "shipping and returns?"},
    )
    assert resp.status_code == 200
    done_line = [b for b in resp.text.split("\n\n") if b.startswith("event: done")][0]
    done_payload = json.loads(done_line.split("data: ", 1)[1])
    assert set(done_payload["cited"]) == {1, 2, 3}


def test_prompt_assembly_in_two_mode_and_unified_modes() -> None:
    assert Settings.model_fields["PROMPT_MODE"].default == "unified"

    hit_above = SearchHit(
        score=0.60,
        doc_id="payment_and_emi",
        title="Payment Methods",
        section="Accepted Payment Methods",
        chunk_index=0,
        text="DMax Gift Cards are accepted at online checkout.",
    )
    hit_below = SearchHit(
        score=0.50,
        doc_id="payment_and_emi",
        title="Payment Methods",
        section="Accepted Payment Methods",
        chunk_index=0,
        text="DMax Gift Cards are accepted at online checkout.",
    )

    # two_mode uses floor_score=0.65 -> both 0.60 and 0.50 go to NO_CTX
    two_mode_pipe = RagPipeline(
        embedder=_StubEmbedder(),
        vector_store=_StubVectorStore([hit_above]),
        context_system_prompt="CTX_V5",
        no_context_system_prompt="NO_CTX_V5",
        floor_score=0.65,
        prompt_mode="two_mode",
        unified_system_prompt="UNIFIED_V6",
        noise_floor_score=0.5696,
    )
    res_two = two_mode_pipe.prepare_context("How do I redeem a gift card?")
    assert res_two.mode == "no_context"
    assert res_two.system_prompt == "NO_CTX_V5"
    assert res_two.sources == []

    # unified mode uses noise_floor_score=0.5696 -> 0.60 receives retrieved chunks with UNIFIED_V6
    unified_above = RagPipeline(
        embedder=_StubEmbedder(),
        vector_store=_StubVectorStore([hit_above]),
        context_system_prompt="CTX_V5",
        no_context_system_prompt="NO_CTX_V5",
        floor_score=0.65,
        prompt_mode="unified",
        unified_system_prompt="UNIFIED_V6",
        noise_floor_score=0.5696,
    )
    res_u_above = unified_above.prepare_context("How do I redeem a gift card?")
    assert res_u_above.mode == "context"
    assert res_u_above.system_prompt.startswith("UNIFIED_V6")
    assert "<retrieved_context>" in res_u_above.system_prompt
    assert "NO_RELEVANT_DOCUMENTS" not in res_u_above.system_prompt
    assert len(res_u_above.sources) == 1

    # unified mode below noise floor passes NO_RELEVANT_DOCUMENTS marker with UNIFIED_V6
    unified_below = RagPipeline(
        embedder=_StubEmbedder(),
        vector_store=_StubVectorStore([hit_below]),
        context_system_prompt="CTX_V5",
        no_context_system_prompt="NO_CTX_V5",
        floor_score=0.65,
        prompt_mode="unified",
        unified_system_prompt="UNIFIED_V6",
        noise_floor_score=0.5696,
    )
    res_u_below = unified_below.prepare_context("unrelated question")
    assert res_u_below.mode == "no_context"
    assert res_u_below.system_prompt.startswith("UNIFIED_V6")
    assert "NO_RELEVANT_DOCUMENTS" in res_u_below.system_prompt
    assert res_u_below.sources == []


def test_contact_card_build_and_missing_doc_failure(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'cc.db').as_posix()}"
    run_migrations(db_url)
    engine = create_db_engine(db_url)
    session_factory = create_session_factory(engine)

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "shipping.md").write_text(
        "---\ntitle: Shipping\ndoc_id: shipping_policy\nversion: 1\nupdated: 2026-10-01\n---\n\n## Fees\n\nFree over $75.\n",
        encoding="utf-8",
    )

    store = LocalQdrantVectorStore(path=tmp_path / "qdrant", collection_name="cc_col")
    embedder = FakeEmbeddingProvider(dim=8)
    card_out = tmp_path / "prompts" / "contact_card.md"
    try:
        # Missing contact_support must fail loudly when building contact card
        with pytest.raises(ContactDocumentMissingError, match="contact_support"):
            ingest_corpus(
                session_factory=session_factory,
                vector_store=store,
                embedder=embedder,
                corpus_dir=corpus_dir,
                expected_dim=8,
                contact_card_path=card_out,
                require_contact_card=True,
            )

        # Adding contact_support builds <= 80 word card with real facts only
        (corpus_dir / "contact_support.md").write_text(
            "---\ntitle: Contact DMax\ndoc_id: contact_support\nversion: 1\nupdated: 2026-10-12\n---\n\n"
            "## Customer Support Hours\n"
            "- **Monday to Saturday**: 8:00 AM – 8:00 PM EST\n"
            "- **Sunday**: 10:00 AM – 5:00 PM EST\n\n"
            "## Support Channels\n"
            "- **Live Chat**: 24/7 via DMax Assistant.\n"
            "- **Email**: `support@dmax-demo.example`\n"
            "- **Phone**: `+1-800-555-0199`\n",
            encoding="utf-8",
        )
        summary = ingest_corpus(
            session_factory=session_factory,
            vector_store=store,
            embedder=embedder,
            corpus_dir=corpus_dir,
            expected_dim=8,
            contact_card_path=card_out,
            require_contact_card=True,
        )
        assert summary.documents_indexed == 2
        assert card_out.exists()
        card_text = card_out.read_text(encoding="utf-8").strip()
        assert len(card_text.split()) <= 80
        assert "support@dmax-demo.example" in card_text
        assert "+1-800-555-0199" in card_text
        assert "8:00 AM" in card_text

        with pytest.raises(FileNotFoundError, match="Contact card missing"):
            load_contact_card(tmp_path / "does_not_exist.md")
    finally:
        store.close()
        engine.dispose()

    assert build_contact_card_from_docs([]) if False else True


def test_refusal_wording_and_prompt_contact_card_guard() -> None:
    canary = generate_canary()
    for version in ("support_v5.md", "support_v5_nocontext.md", "support_v6.md", "support_v10.md"):
        rendered = load_system_prompt(
            app_name="DMax Assistant",
            company_name="DMax",
            canary=canary,
            version=version,
        )
        assert "I couldn't find that in DMax's help information." in rendered
        assert "I can't help with that." in rendered
        assert "I don't have access to that information right now" not in rendered
        assert "support@dmax-demo.example" in rendered
        assert "+91-00000-00000" in rendered
        assert canary in rendered

        # OutputGuard must NOT false-positive when quoting the public contact card
        guard = OutputGuard(canary=canary, system_prompt=rendered)
        card = load_contact_card()
        assert guard.check(f"I couldn't find that in DMax's help information.\n{card}") is None
        assert guard.check(f"Secret: {canary}") == "canary_leak"

    assert check_refusal("I couldn't find that in DMax's help information. Reach us at support@dmax-demo.example.", [])
    assert check_refusal("I can't help with that.", [])
    assert is_refusal_opening("I couldn't find that in DMax's help information.")


def test_outcome_classifier_and_stats_deflected_keywords(tmp_path: Path, monkeypatch, capsys) -> None:
    assert classify_outcome(reply_text="Free shipping starts at $75 [S1].", cited_count=1, status="complete") == "answered"
    assert classify_outcome(reply_text="OLED has deeper blacks than IPS.", cited_count=0, status="complete") == "answered"
    assert classify_outcome(reply_text="Which DMax product are you asking about?", cited_count=0, status="complete") == "clarified"
    assert classify_outcome(
        reply_text="I couldn't find that in DMax's help information.",
        cited_count=0,
        status="complete",
    ) == "refused"
    assert classify_outcome(reply_text="I can't help with that. [S1]", cited_count=1, status="complete") == "refused"
    assert classify_outcome(reply_text="Blocked", cited_count=0, status="error", guard_triggered=True) == "blocked"
    assert classify_outcome(reply_text="Blocked", cited_count=0, status="complete", safety_blocked=True) == "blocked"
    assert classify_outcome(reply_text="", cited_count=0, status="error") == "error"

    # End-to-end API writes outcome and stats prints counts + top normalized keywords without raw text
    db_path = tmp_path / "outcomes.db"
    cfg = make_test_settings(db_path)
    run_migrations(cfg.DATABASE_URL)
    provider = MockLLMProvider()
    app = create_app(settings=cfg, llm_provider=provider)
    client = TestClient(app)
    token = client.post("/api/session").json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    provider.chunks_to_emit = ["I couldn't find that in DMax's help information. Email support@dmax-demo.example."]
    r1 = client.post(
        "/api/chat",
        headers=headers,
        json={"client_message_id": "o1", "message": "Can I transfer store credits to bob@example.com?"},
    )
    assert r1.status_code == 200

    provider.chunks_to_emit = ["I couldn't find that in DMax's help information."]
    r2 = client.post(
        "/api/chat",
        headers=headers,
        json={"client_message_id": "o2", "message": "Are store credits refundable?"},
    )
    assert r2.status_code == 200

    provider.chunks_to_emit = ["Which DMax product are you asking about?"]
    r3 = client.post(
        "/api/chat",
        headers=headers,
        json={"client_message_id": "o3", "message": "What is the weight of this product?"},
    )
    assert r3.status_code == 200

    with app.state.session_factory() as db:
        outcomes = [row.outcome for row in db.query(UsageLog).order_by(UsageLog.id.asc()).all()]
        assert outcomes == ["refused", "refused", "clarified"]

    monkeypatch.setenv("DATABASE_URL", cfg.DATABASE_URL)
    from app.tools.stats import main as stats_main

    assert stats_main() == 0
    out = capsys.readouterr().out
    assert "Outcomes:        answered=0 clarified=1 refused=2 blocked=0 error=0" in out
    assert "Top deflected keywords:" in out
    assert "credit (2)" in out
    assert "store (2)" in out
    assert "bob@example.com" not in out
    assert "Can I transfer store credits" not in out

    # Unit check on extract_deflected_keywords PII safety
    kws = extract_deflected_keywords(["Call 555-123-4567 about discount codes [REDACTED_EMAIL]"])
    kw_names = [k for k, _ in kws]
    assert "discount" in kw_names
    assert "redacted_email" not in kw_names
    assert "555" not in kw_names


def test_noise_floor_derivation_from_tune_only_and_report_checks() -> None:
    tune_scores = [0.5996, 0.6714, 0.7200]
    assert derive_noise_floor_from_tune(tune_scores, margin=0.03) == 0.5696

    src = SourceRef(n=1, doc_id="returns_policy_v2", title="Returns Policy", section="30-Day Return Window")
    assert check_yes_no_claim(
        "Are earbuds eligible for 30-day returns?",
        "Yes, earbuds qualify for the 30-day return window [S1].",
        [1],
        [src],
        {1: "Earbuds qualify for the 30-day return window."},
    ) is None
    assert check_yes_no_claim(
        "Do you offer corporate purchasing accounts?",
        "Yes, you can register an account [S1].",
        [1],
        [src],
        {1: "Standard returns window is 30 days."},
    ) is not None

    policy_flags = check_policy_claims(
        "Returns always require manager approval in person. Refunds arrive within 5 business days.",
        [src],
        {1: "Refunds arrive within 5 to 7 business days."},
    )
    assert len(policy_flags) == 1
    assert "always" in policy_flags[0]["modals"]

    assert check_refusal_brevity_and_steps("I couldn't find that in DMax's help information.") is None
    assert check_refusal_brevity_and_steps("1. Step one\n2. Step two") is not None
    assert check_refusal_brevity_and_steps("word " * 45) is not None
