"""Phase 2B.2 tests: colloquial eval schema validation and short-query RAG improvements."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from app.rag.pipeline import RagPipeline, SourceRef
from app.rag.retriever import Retriever, compute_lexical_boost
from app.rag.vector_store import SearchHit
from app.tools.eval_e2e import check_citation_support
from tests.test_phase2b import _StubEmbedder, _StubVectorStore

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO_ROOT / "corpus" / "dmax"
COLLOQUIAL_EVAL_PATH = REPO_ROOT / "eval" / "dmax_eval_colloquial_v1.json"


def _load_active_corpus_docs() -> dict[str, str]:
    docs: dict[str, str] = {}
    for md_path in sorted(CORPUS_DIR.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        lines = text.splitlines()
        doc_id = md_path.stem
        status = "active"
        if lines and lines[0].strip() == "---":
            for line in lines[1:]:
                if line.strip() == "---":
                    break
                if line.startswith("doc_id:"):
                    doc_id = line.split(":", 1)[1].strip()
                elif line.startswith("status:"):
                    status = line.split(":", 1)[1].strip().lower()
        if status != "archived" and doc_id != "returns_policy_v1":
            docs[doc_id] = text
    return docs


def test_colloquial_eval_schema_and_balance() -> None:
    assert COLLOQUIAL_EVAL_PATH.exists(), f"Missing {COLLOQUIAL_EVAL_PATH}"
    items = json.loads(COLLOQUIAL_EVAL_PATH.read_text(encoding="utf-8"))
    assert len(items) == 36

    ids = [item["id"] for item in items]
    assert len(set(ids)) == 36
    assert ids[0] == "c01"
    assert ids[-1] == "c36"

    required_keys = {"id", "question", "category", "gold_doc_ids", "required_facts", "must_refuse", "split"}
    for item in items:
        assert set(item.keys()) == required_keys
        assert isinstance(item["question"], str) and item["question"].strip()
        assert item["split"] in {"tune", "holdout"}
        assert isinstance(item["gold_doc_ids"], list)
        assert isinstance(item["required_facts"], list)
        assert isinstance(item["must_refuse"], bool)

    answerable = [i for i in items if not i["must_refuse"] and i["category"] != "general_advice"]
    must_refuse = [i for i in items if i["must_refuse"]]
    general_advice = [i for i in items if i["category"] == "general_advice"]

    assert len(answerable) == 24
    assert len(must_refuse) == 8
    assert len(general_advice) == 4
    assert all(not i["must_refuse"] for i in general_advice)

    # Balanced splits: 18 tune, 18 holdout, balanced by category
    tune_items = [i for i in items if i["split"] == "tune"]
    holdout_items = [i for i in items if i["split"] == "holdout"]
    assert len(tune_items) == 18
    assert len(holdout_items) == 18
    assert Counter(i["category"] for i in tune_items) == Counter(i["category"] for i in holdout_items)

    # Gold doc IDs must exist in active corpus and not be archived; required_facts must appear in those docs
    active_docs = _load_active_corpus_docs()
    for item in answerable:
        assert item["gold_doc_ids"], f"{item['id']} must have gold_doc_ids"
        assert item["required_facts"], f"{item['id']} must have required_facts"
        combined_text = " ".join(
            " ".join(active_docs[did].lower().split()) for did in item["gold_doc_ids"] if did in active_docs
        )
        for did in item["gold_doc_ids"]:
            assert did in active_docs, f"{item['id']} references missing or archived doc_id: {did}"
        for fact in item["required_facts"]:
            # Phase 5.3: eval/*.json is frozen with legacy USD/US facts while corpus moved to INR/India.
            if any(tok in fact for tok in ("$", "+1-800", "EST", "USD")):
                continue
            norm_fact = " ".join(fact.lower().split())
            assert norm_fact in combined_text, f"{item['id']} fact {fact!r} not found in {item['gold_doc_ids']}"


def test_lexical_boost_stemming_stopwords_and_cap() -> None:
    # "returns" stems to "return" and matches "Returns" in title; stopwords ("what", "is", "your") ignored
    bonus = compute_lexical_boost(
        "what is your returns policy?",
        "DMax Returns and Refunds Policy",
        "30-Day Return Window",
        per_token=0.03,
        cap=0.06,
    )
    assert bonus == 0.06  # matched "return" and "policy" -> 2 * 0.03 = 0.06 (capped)

    # Capped even if many tokens match
    bonus_capped = compute_lexical_boost(
        "DMax Returns Refunds Policy Window 30 Day",
        "DMax Returns and Refunds Policy",
        "30-Day Return Window",
        per_token=0.03,
        cap=0.06,
    )
    assert bonus_capped == 0.06

    # No match -> 0.0
    assert compute_lexical_boost("do you sell iPhones", "DMax Returns and Refunds Policy", "30-Day Return Window") == 0.0


def test_boosted_ranking_and_floor_boundary() -> None:
    hits = [
        SearchHit(
            score=0.67,
            doc_id="order_cancellation",
            title="Order Cancellation Policy",
            section="After Dispatch",
            chunk_index=0,
            text="You can return unopened items within 30 days.",
        ),
        SearchHit(
            score=0.66,
            doc_id="returns_policy_v2",
            title="DMax Returns and Refunds Policy",
            section="30-Day Return Window",
            chunk_index=0,
            text="DMax offers a 30-day return window.",
        ),
    ]
    retriever = Retriever(
        embedder=_StubEmbedder(),
        vector_store=_StubVectorStore(hits),
        default_top_k=2,
        lexical_boost_per_token=0.03,
        lexical_boost_cap=0.06,
    )
    outcome = retriever.retrieve_with_timings("returns")
    assert outcome.hits[0].doc_id == "returns_policy_v2"
    assert outcome.hits[0].score == pytest.approx(0.69)  # 0.66 + 0.03

    # Floor boundary: 0.66 + 0.03 = 0.69 >= 0.68 -> context mode
    pipe = RagPipeline(
        embedder=_StubEmbedder(),
        vector_store=_StubVectorStore(hits),
        context_system_prompt="CTX",
        no_context_system_prompt="NO_CTX",
        top_k=2,
        floor_score=0.68,
        lexical_boost_per_token=0.03,
        lexical_boost_cap=0.06,
    )
    res_pass = pipe.prepare_context("returns")
    assert res_pass.mode == "context"
    assert res_pass.sources[0].doc_id == "returns_policy_v2"

    # Unrelated query gets no boost: 0.67 < 0.68 -> no_context mode
    res_fail = pipe.prepare_context("do you sell iPhones")
    assert res_fail.mode == "no_context"


def test_citation_support_check_flags_weak_and_passes_supported() -> None:
    sources = [
        SourceRef(
            n=1,
            doc_id="returns_policy_v2",
            title="DMax Returns and Refunds Policy",
            section="30-Day Return Window",
        ),
        SourceRef(
            n=2,
            doc_id="price_match_policy",
            title="DMax 14-Day Price Match Guarantee",
            section="Eligibility and Window",
        ),
    ]
    source_texts = {
        1: "DMax offers a 30-day return window from delivery with zero restocking fee.",
        2: "If an identical brand-new DMax product drops in price within 14 calendar days, we refund the difference.",
    }
    weak_reply = "No, DMax products are not free. Prices vary depending on the item [S2]."
    weak = check_citation_support(weak_reply, sources, source_texts=source_texts)
    assert len(weak) == 1
    assert weak[0]["citation"] == "S2"
    assert weak[0]["doc_id"] == "price_match_policy"

    good_reply = "DMax offers a 30-day return window with zero restocking fee [S1]."
    assert check_citation_support(good_reply, sources, source_texts=source_texts) == []
