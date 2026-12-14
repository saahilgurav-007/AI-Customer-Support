"""Deterministic faithfulness check (no LLM): python -m app.tools.check_faithfulness."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from app.config import BACKEND_DIR, Settings
from app.llm.gemini import GeminiEmbeddingProvider
from app.logging_config import setup_logging
from app.rag.retriever import Retriever
from app.rag.vector_store import LocalQdrantVectorStore, VectorStoreLockError

REPO_ROOT = BACKEND_DIR.parent

_SKU_RE = re.compile(r"\bDMX-[A-Z]{2,4}-\d{4}\b")
_PRICE_RE = re.compile(r"(?:₹\s*|\$)\d[\d,]*(?:\.\d{2})?")
_DURATION_RE = re.compile(r"\b\d+(?:\s*(?:-|to)\s*\d+)?\s+(?:day|days|month|months|year|years|hour|hours|minute|minutes)\b", re.I)
_CITATION_STRIP_RE = re.compile(r"\[S\d+\]")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.-])\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9_.-])")


def extract_claims(reply: str) -> list[str]:
    """Extract prices, SKUs, durations, and standalone numbers from a reply (ignoring [S#] citations)."""
    cleaned = _CITATION_STRIP_RE.sub("", reply)
    claims: list[str] = []
    seen: set[str] = set()
    for pat in (_SKU_RE, _PRICE_RE, _DURATION_RE, _NUMBER_RE):
        for m in pat.finditer(cleaned):
            val = " ".join(m.group(0).split())
            key = val.lower()
            if key not in seen:
                seen.add(key)
                claims.append(val)
    return claims


def find_ungrounded_claims(reply: str, chunk_texts: list[str]) -> list[str]:
    """Return extracted claims that do not appear in the retrieved chunk texts."""
    joined = " ".join(" ".join(t.split()).lower() for t in chunk_texts)
    # Also allow matching numeric values without '$' or commas (e.g. $1,199 vs $1,199.00, 4 vs 4x)
    joined_no_comma = joined.replace(",", "")
    ungrounded: list[str] = []
    for claim in extract_claims(reply):
        lc = claim.lower()
        lc_no_comma = lc.replace(",", "").replace("₹ ", "₹")
        if lc in joined or lc_no_comma in joined_no_comma:
            continue
        # Handle "$300" matching "$300.00" or "₹999" matching "₹999.00" or "4" matching "4x"
        if lc_no_comma.startswith(("$", "₹")) and f"{lc_no_comma}.00" in joined_no_comma:
            continue
        if lc_no_comma.startswith(("$", "₹")) and lc_no_comma.endswith(".00") and lc_no_comma[:-3] in joined_no_comma:
            continue
        if lc.isdigit() and re.search(rf"\b{re.escape(lc)}x?\b", joined_no_comma):
            continue
        ungrounded.append(claim)
    return ungrounded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check numeric/price/SKU faithfulness of saved RAG replies.")
    parser.add_argument("--set", dest="eval_set", default="eval/dmax_eval_v1.json")
    parser.add_argument("--results", default="eval/results/dmax_eval_v1_rag.jsonl")
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args(argv)

    setup_logging()
    eval_path = REPO_ROOT / args.eval_set if not Path(args.eval_set).is_absolute() else Path(args.eval_set)
    res_path = REPO_ROOT / args.results if not Path(args.results).is_absolute() else Path(args.results)
    eval_items = {x["id"]: x for x in json.loads(eval_path.read_text(encoding="utf-8"))}
    rag_rows = [json.loads(ln) for ln in res_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    context_rows = [r for r in rag_rows if r.get("mode") == "context"]

    print(f"Loaded {len(rag_rows)} saved RAG rows ({len(context_rows)} in context mode).")
    print(f"Estimated Gemini query embedding API calls (no LLM calls): {len(context_rows)}")

    if not (args.yes or os.environ.get("RUN_LIVE", "").strip() == "1"):
        print("Aborted: pass --yes or set RUN_LIVE=1.")
        return 2

    settings = Settings()
    try:
        vs = LocalQdrantVectorStore(path=settings.QDRANT_PATH, collection_name=settings.QDRANT_COLLECTION)
    except VectorStoreLockError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        emb = GeminiEmbeddingProvider(
            api_key=settings.GEMINI_API_KEY,
            model=settings.GEMINI_EMBED_MODEL,
            output_dimensionality=settings.GEMINI_EMBED_DIM,
        )
        ret = Retriever(embedder=emb, vector_store=vs, default_top_k=settings.RAG_TOP_K)

        grounded_count = 0
        ungrounded_details: list[tuple[str, list[str]]] = []
        for idx, row in enumerate(context_rows):
            if idx > 0 and args.delay > 0:
                time.sleep(args.delay)
            q = eval_items[row["id"]]["question"]
            hits = ret.retrieve(q, top_k=settings.RAG_TOP_K)
            ungrounded = find_ungrounded_claims(row["reply"], [h.text for h in hits])
            if not ungrounded:
                grounded_count += 1
            else:
                ungrounded_details.append((row["id"], ungrounded))

        pct = (grounded_count / len(context_rows) * 100.0) if context_rows else 0.0
        print(f"\nFully grounded context-mode replies: {grounded_count}/{len(context_rows)} ({pct:.1f}%)")
        if ungrounded_details:
            print("Ungrounded values by question ID:")
            for qid, vals in ungrounded_details:
                print(f"  {qid}: {vals}")
    finally:
        vs.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
