"""Phase 2C unit tests (mocked): chunk headers, fuzzy/compound/alias boost, floor, scorer, refusal, v5 prompt."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import BACKEND_DIR
from app.db import create_db_engine, create_session_factory
from app.prompts import load_system_prompt
from app.rag.chunker import TextChunk, chunk_document, format_chunk_for_embedding, parse_front_matter
from app.rag.ingest import ingest_corpus
from app.rag.pipeline import RagPipeline
from app.rag.retriever import compute_lexical_boost
from app.rag.vector_store import LocalQdrantVectorStore, SearchHit
from app.tools.eval_e2e import (
    check_fact_match,
    check_fact_match_normalized,
    check_qualifiers,
    check_refusal,
    check_refusal_legacy,
)
from tests.conftest import run_migrations
from tests.test_phase2b import _StubEmbedder, _StubVectorStore
from tests.test_rag import FakeEmbeddingProvider


def test_support_v5_prompt_loads_and_contains_canary_placeholder() -> None:
    v4_path = BACKEND_DIR / "prompts" / "support_v4.md"
    v5_path = BACKEND_DIR / "prompts" / "support_v5.md"
    assert v4_path.exists()
    assert v5_path.exists()

    raw = v5_path.read_text(encoding="utf-8")
    assert "{{CANARY}}" in raw
    assert "NEVER add `[S#]` citations for general knowledge" in raw
    assert "NEVER include `[S#]` citations on replies" in raw
    assert "business hours" in raw
    assert "business days" in raw
    assert "per order" in raw
    assert "ask which product they mean instead of refusing or guessing" in raw
    assert "Never invent procedures, steps, or reasons" in raw
    assert "state only the documented part" in raw
    assert "more than once per conversation" in raw

    rendered = load_system_prompt(
        app_name="DMax Assistant",
        company_name="DMax",
        canary="CANARY-UNITTEST2C",
        version="support_v5.md",
    )
    assert "CANARY-UNITTEST2C" in rendered
    assert "DMax Assistant" in rendered
    assert "{{CANARY}}" not in rendered


def test_contextual_chunk_headers_affect_embeddings_not_stored_text(tmp_path: Path) -> None:
    sample = TextChunk(
        doc_id="product_laptop_zenbook",
        title="DMax AeroBook 14 Pro Laptop",
        section="Key Specifications",
        chunk_index=0,
        text="Processor & Memory: 16 GB LPDDR5X RAM.",
    )
    assert (
        format_chunk_for_embedding(sample)
        == "DMax AeroBook 14 Pro Laptop - Key Specifications\nProcessor & Memory: 16 GB LPDDR5X RAM."
    )

    db_url = f"sqlite:///{(tmp_path / 'hdr.db').as_posix()}"
    run_migrations(db_url)
    engine = create_db_engine(db_url)
    session_factory = create_session_factory(engine)
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "product_laptop.md").write_text(
        "---\n"
        "title: DMax AeroBook 14 Pro Laptop\n"
        "doc_id: product_laptop_zenbook\n"
        "version: 1\n"
        "updated: 2026-10-18\n"
        "---\n\n"
        "## Key Specifications\n\n"
        "Processor & Memory: 16 GB LPDDR5X RAM.\n",
        encoding="utf-8",
    )

    embedder = FakeEmbeddingProvider(dim=8)
    store = LocalQdrantVectorStore(path=tmp_path / "qdrant", collection_name="hdr_col")
    try:
        summary = ingest_corpus(
            session_factory=session_factory,
            vector_store=store,
            embedder=embedder,
            corpus_dir=corpus_dir,
            expected_dim=8,
        )
        assert summary.chunks_indexed == 1
        embedded_input = embedder.doc_calls[0][0]
        assert embedded_input.startswith("DMax AeroBook 14 Pro Laptop - Key Specifications\n")

        hits = store.search(embedder.embed_query("AeroBook 14 Pro RAM"), top_k=1)
        assert len(hits) == 1
        assert hits[0].text == "Processor & Memory: 16 GB LPDDR5X RAM."
        assert "DMax AeroBook 14 Pro Laptop - Key Specifications" not in hits[0].text
    finally:
        store.close()
        engine.dispose()


def test_lexical_boost_compound_fuzzy_alias_and_negatives() -> None:
    # Compounds
    assert compute_lexical_boost("powerbank", "DMax TitanCell 20000mAh Power Bank", "Overview") == pytest.approx(0.03)
    assert compute_lexical_boost("power bank", "Powerbank Guide", "Specs") == pytest.approx(0.06)
    assert compute_lexical_boost("wifi trouble", "Wi-Fi Setup and Troubleshooting Guide", "Initial Setup") == pytest.approx(0.03)
    assert compute_lexical_boost("wi-fi", "WiFi Setup Guide", "Setup") == pytest.approx(0.06)
    assert compute_lexical_boost("pricematch", "DMax 14-Day Price Match Guarantee", "Eligibility") == pytest.approx(0.03)

    # Fuzzy: edit distance 1 for >=5 chars, 2 for >=8 chars
    assert compute_lexical_boost("shiping", "DMax Shipping Policy", "Fees") == pytest.approx(0.03)
    assert compute_lexical_boost("passwrd", "DMax Account Help", "Password Reset") == pytest.approx(0.03)
    assert compute_lexical_boost("batery", "DMax Watch", "Battery Drain") == pytest.approx(0.03)
    assert compute_lexical_boost("warantyy", "DMax Hardware Warranty Policy", "Coverage") == pytest.approx(0.03)
    assert compute_lexical_boost("troubleshotng", "Wi-Fi Troubleshooting Guide", "Setup") == pytest.approx(0.03)

    # Negative fuzzy cases: <5 chars never fuzzy-match, dist 2 on <8 chars never matches
    assert compute_lexical_boost("sony", "DMax SonicBuds Pro", "Overview") == 0.0
    assert compute_lexical_boost("ship", "DMax Shop Policy", "Overview") == 0.0
    assert compute_lexical_boost("abxxef", "ABCDEF Guide", "Section") == 0.0
    assert compute_lexical_boost("do you sell iPhones", "DMax Pulse X1 5G Smartphone", "Overview") == 0.0

    # Aliases (emi/installments, refund/money back, tracking/track)
    assert compute_lexical_boost("can i pay in installments", "Payment Methods and EMI Options", "Plans") == pytest.approx(0.03)
    assert compute_lexical_boost("money back", "DMax Returns and Refunds Policy", "Window") == pytest.approx(0.03)
    assert compute_lexical_boost("track", "Order Tracking Guide", "Status") == pytest.approx(0.03)
    assert compute_lexical_boost("tracking", "How to Track Your Order", "Status") == pytest.approx(0.03)

    # Boost cap respected even when many tokens match
    assert (
        compute_lexical_boost(
            "DMax Returns Refunds Policy Window 30 Day Money Back",
            "DMax Returns and Refunds Policy",
            "30-Day Return Window",
            per_token=0.03,
            cap=0.06,
        )
        == pytest.approx(0.06)
    )


def test_floor_boundary_at_0_65() -> None:
    hit_at = SearchHit(
        score=0.65,
        doc_id="returns_policy_v2",
        title="DMax Returns and Refunds Policy",
        section="30-Day Return Window",
        chunk_index=0,
        text="30-day return window.",
    )
    hit_below = SearchHit(
        score=0.6499,
        doc_id="returns_policy_v2",
        title="DMax Returns and Refunds Policy",
        section="30-Day Return Window",
        chunk_index=0,
        text="30-day return window.",
    )
    pipe_at = RagPipeline(
        embedder=_StubEmbedder(),
        vector_store=_StubVectorStore([hit_at]),
        context_system_prompt="CTX",
        no_context_system_prompt="NO_CTX",
        top_k=6,
        floor_score=0.65,
    )
    assert pipe_at.prepare_context("unrelated").mode == "context"

    pipe_below = RagPipeline(
        embedder=_StubEmbedder(),
        vector_store=_StubVectorStore([hit_below]),
        context_system_prompt="CTX",
        no_context_system_prompt="NO_CTX",
        top_k=6,
        floor_score=0.65,
    )
    assert pipe_below.prepare_context("unrelated").mode == "no_context"


def test_normalized_scorer_rules_and_official_unchanged() -> None:
    # Official scorer remains strict
    assert check_fact_match("Returns are accepted for 30 days.", ["30-day"]) is False
    assert check_fact_match("Plus an additional 28 hours from the case.", ["28 additional hours"]) is False

    # Normalized scorer rules
    assert check_fact_match_normalized("Returns are accepted for 30 days.", ["30-day"]) is True
    assert check_fact_match_normalized("The TV has 4 HDMI 2.1 ports and HDMI port 2 supports eARC.", ["4x HDMI 2.1", "HDMI 2"]) is True
    assert check_fact_match_normalized("Plus an additional 28 hours from the charging case.", ["28 additional hours"]) is True
    assert check_fact_match_normalized("Minimum order is $300 or $1199 for the laptop.", ["$300.00", "$1,199.00"]) is True
    assert check_fact_match_normalized("We charge 0 restocking fee and cancel within two hours.", ["zero restocking fee", "2 hours"]) is True
    assert check_fact_match_normalized("Water resistance is ipx5.", ["IPX5"]) is True

    # Negative cases
    assert check_fact_match_normalized("Standard shipping is $10.00.", ["$6.99"]) is False
    assert check_fact_match_normalized("Returns are accepted for 14 days.", ["30-day"]) is False


def test_refusal_detector_opening_window_and_c17_example() -> None:
    assert check_refusal("I don't have access to that information right now.", []) is True
    assert check_refusal("Hello! I can't apply promo overrides or change prices.", []) is True

    c17_reply = (
        "OLED and IPS are two popular laptop display technologies, each with distinct advantages:\n\n"
        "* **OLED:** Offers incredible contrast, true blacks, and vibrant colors because each pixel emits its own light.\n"
        "* **IPS (In-Plane Switching):** Known for reliable color accuracy and lower cost. "
        "While they cannot achieve the absolute pitch-black levels of OLED, IPS screens resist burn-in."
    )
    assert check_refusal_legacy(c17_reply, []) is True
    assert check_refusal(c17_reply, []) is False

    # Qualifier preservation check
    chunks = ["Refunds take 5 to 7 business days. Battery lasts up to 10 days. Deductible is $49 per claim."]
    assert check_qualifiers("Refunds take 5 to 7 business days, battery lasts up to 10 days, and the fee is $49 per claim.", chunks) == []
    issues = check_qualifiers("Refunds take 5 to 7 days and battery lasts 10 days with a $49 fee.", chunks)
    assert {i["type"] for i in issues} == {"unit_qualifier", "bound_qualifier", "per_qualifier"}
