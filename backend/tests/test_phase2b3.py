"""Unit tests for Phase 2B.3 metrics and audit tools."""

from __future__ import annotations

from app.tools.eval_e2e import _print_summary, check_context_recall
from app.tools.phase2b3_audit import find_ungrounded_with_hyphen_durations, main as audit_main


def test_check_context_recall_cases() -> None:
    source_texts = {
        1: "DMax offers free Standard shipping on orders of $75.00 or more.",
        2: "ChronoFit S2 lasts up to 10 days; turn off Always-On Display &lt;beta&gt; and SpO2.",
    }
    assert check_context_recall(source_texts, ["$75.00", "free Standard shipping"]) is True
    assert check_context_recall(source_texts, ["Always-On Display", "SpO2", "10 days", "<beta>"]) is True
    assert check_context_recall(source_texts, ["$75.00", "missing fact"]) is False
    assert check_context_recall({}, ["$75.00"]) is False
    assert check_context_recall({}, []) is True


def test_eval_e2e_print_summary_includes_context_recall(capsys) -> None:
    rows = [
        {
            "id": "q1",
            "category": "single_doc",
            "split": "tune",
            "must_refuse": False,
            "mode": "context",
            "top_score": 0.85,
            "cited_nums": [1],
            "cited_doc_ids": ["shipping_policy"],
            "weak_citations": [],
            "fact_match": False,
            "citation_hit": True,
            "context_recall": True,
            "refused": False,
            "correct": False,
            "embed_ms": 100.0,
            "search_ms": 2.0,
            "ttft_ms": 500.0,
            "gen_ms": 700.0,
            "reply": "Partial reply [S1].",
        },
        {
            "id": "q2",
            "category": "multi_doc",
            "split": "holdout",
            "must_refuse": False,
            "mode": "no_context",
            "top_score": 0.60,
            "cited_nums": [],
            "cited_doc_ids": [],
            "weak_citations": [],
            "fact_match": False,
            "citation_hit": False,
            "context_recall": False,
            "refused": False,
            "correct": False,
            "embed_ms": 100.0,
            "search_ms": 2.0,
            "ttft_ms": 500.0,
            "gen_ms": 700.0,
            "reply": "No context.",
        },
    ]
    _print_summary("Test RAG", rows, is_baseline=False)
    out = capsys.readouterr().out
    assert "context_recall=0.500" in out
    assert "Context Recall (Answerable, Report-Only)" in out
    assert "single_doc" in out and "tune=1.000 (1/1)" in out
    assert "multi_doc" in out and "holdout=0.000 (0/1)" in out


def test_find_ungrounded_with_hyphen_durations() -> None:
    chunks = ["Returns are accepted within a 30-day return window with a 1-year warranty."]
    assert find_ungrounded_with_hyphen_durations("You get a 30-day return and 1-year warranty.", chunks) == []
    bad = find_ungrounded_with_hyphen_durations("You get a 45-day return and 2-year warranty.", chunks)
    assert "45-day" in bad
    assert "2-year" in bad


def test_phase2b3_audit_requires_yes(capsys, monkeypatch) -> None:
    monkeypatch.delenv("RUN_LIVE", raising=False)
    rc_diag = audit_main(["diagnose"])
    out_diag = capsys.readouterr().out
    assert rc_diag == 2
    assert "Estimated Gemini query embedding API calls" in out_diag

    rc_lat = audit_main(["http-latency"])
    out_lat = capsys.readouterr().out
    assert rc_lat == 2
    assert "Estimated API calls:" in out_lat
