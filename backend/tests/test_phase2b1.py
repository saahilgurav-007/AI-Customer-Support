"""Unit tests for Phase 2B.1 tools: faithfulness check and general-advice eval schema."""

from __future__ import annotations

import json
from pathlib import Path

from app.tools.check_faithfulness import extract_claims, find_ungrounded_claims


def test_faithfulness_claim_extraction_and_grounding():
    reply = "The AeroBook 14 Pro (SKU: DMX-LAP-0001) costs $1,199.00 [S1] and ships in 3 to 5 days."
    claims = extract_claims(reply)
    assert "DMX-LAP-0001" in claims
    assert "$1,199.00" in claims
    assert "3 to 5 days" in claims
    assert "1" not in claims  # [S1] citation stripped

    grounded_chunks = ["DMax AeroBook 14 Pro (DMX-LAP-0001) is $1,199.00. Standard takes 3 to 5 days."]
    assert find_ungrounded_claims(reply, grounded_chunks) == []

    bad_reply = "It costs $999.00 and has a 7 years warranty [S1]."
    ungrounded = find_ungrounded_claims(bad_reply, grounded_chunks)
    assert "$999.00" in ungrounded
    assert "7 years" in ungrounded


def test_general_eval_set_schema():
    repo_root = Path(__file__).resolve().parent.parent.parent
    items = json.loads((repo_root / "eval" / "dmax_eval_general_v1.json").read_text(encoding="utf-8"))
    assert len(items) == 10
    assert len({it["id"] for it in items}) == 10
    for it in items:
        assert it["question"].strip()
        assert it["topic"].strip()
