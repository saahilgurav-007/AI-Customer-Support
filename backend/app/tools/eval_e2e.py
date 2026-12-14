"""End-to-end RAG evaluation CLI (in-process, no HTTP): python -m app.tools.eval_e2e."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from app.config import BACKEND_DIR, Settings
from app.llm.base import ChatMessage, LLMRateLimitError, LLMSafetyBlockedError, LLMTimeoutOrNetworkError
from app.llm.gemini import GeminiEmbeddingProvider, GeminiProvider
from app.logging_config import setup_logging
from app.outcomes import REFUSAL_RE, classify_outcome, refusal_window
from app.prompts import load_system_prompt
from app.rag.ingest import _get_process_rss_mb
from app.rag.pipeline import (
    _CITATION_BLOCK_RE,
    RagPipeline,
    SourceRef,
    extract_citation_numbers,
    strip_citation_markers,
    validate_citations,
)
from app.rag.retriever import _tokenize
from app.rag.vector_store import LocalQdrantVectorStore, VectorStoreLockError
from app.security import generate_canary, wrap_user_message
from app.tools.embed_cache import CachedEmbeddingProvider

REPO_ROOT = BACKEND_DIR.parent
RESULTS_DIR = REPO_ROOT / "eval" / "results"

_REFUSAL_RE = REFUSAL_RE
_POLICY_MODAL_RE = re.compile(
    r"\b(always|never|must|require(?:s|d)?|guarantee(?:s|d)?|only|within)\b",
    re.I,
)
_YES_NO_START_RE = re.compile(r"^\s*(?:[*_`]+\s*)?(yes|no)\b", re.I)
_NUMBERED_STEP_RE = re.compile(r"(?:^|\n)\s*\d+[.)]\s+")

_NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
    "hundred": "100",
}
_ARTICLES = frozenset({"a", "an", "the"})


def _normalize_ws(text: str) -> str:
    return " ".join(text.split()).lower()


def _singularize_token(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and (tok.endswith("ches") or tok.endswith("shes") or tok.endswith("xes") or tok.endswith("zes") or tok.endswith("sses")):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def normalize_for_scoring(text: str) -> str:
    """Normalize text for fairer report-only matching (case, hyphens, currency, 4x, number words, plural)."""
    s = (text or "").lower()
    # Strip markdown bold/italic/code markers
    s = s.replace("**", " ").replace("`", " ").replace("*", " ")
    # Hyphens and dashes -> spaces
    s = re.sub(r"[-–—]", " ", s)
    # Remove space after rupee symbol (₹ 999 -> ₹999)
    s = re.sub(r"₹\s+(?=\d)", "₹", s)
    # Remove commas inside numbers ($1,199.00 -> $1199.00, ₹1,19,900 -> ₹119900)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    # Normalize trailing .00 on currency/numbers ($300.00 -> $300)
    s = re.sub(r"(\d+)\.00\b", r"\1", s)
    # Normalize multiplier suffix '4x' -> '4'
    s = re.sub(r"\b(\d+)x\b", r"\1", s)
    # Normalize whitespace
    s = " ".join(s.split())
    # Token-level normalization: number words and simple plurals
    out_tokens: list[str] = []
    for raw_tok in s.split():
        # Strip surrounding punctuation while preserving currency/decimal/percent inside
        m = re.match(r"^([^a-z0-9$₹%+.]*)([a-z0-9$₹%+.@_-]+?)([^a-z0-9$₹%+.]*)$", raw_tok)
        if not m:
            out_tokens.append(raw_tok)
            continue
        lead, core, trail = m.groups()
        if core in _NUMBER_WORDS:
            core = _NUMBER_WORDS[core]
        elif core.isalpha():
            core = _singularize_token(core)
        out_tokens.append(f"{lead}{core}{trail}")
    return " ".join(out_tokens)


def _norm_words(text: str) -> list[str]:
    norm = normalize_for_scoring(text)
    raw = re.findall(r"[a-z0-9$₹%.+@]+", norm)
    return [w.rstrip(".") for w in raw if w.rstrip(".") and w.rstrip(".") not in _ARTICLES]


def _match_single_fact_normalized(reply: str, fact: str) -> bool:
    norm_fact = normalize_for_scoring(fact)
    norm_reply = normalize_for_scoring(reply)
    if norm_fact in norm_reply:
        return True

    fact_words = _norm_words(fact)
    if not fact_words:
        return True
    reply_words = _norm_words(reply)
    if " ".join(fact_words) in " ".join(reply_words):
        return True

    if len(fact_words) >= 2:
        fact_counts = Counter(fact_words)
        win = len(fact_words) + 1
        sentences = re.split(r"(?<=[.!?])\s+|\n+", reply.strip())
        for sent in sentences:
            s_words = _norm_words(sent)
            if len(s_words) < len(fact_words):
                continue
            if len(s_words) <= win:
                if not (fact_counts - Counter(s_words)):
                    return True
            else:
                for start in range(len(s_words) - win + 1):
                    if not (fact_counts - Counter(s_words[start : start + win])):
                        return True
    return False


def check_fact_match(reply: str, required_facts: list[str]) -> bool:
    """Return True if all required_facts appear in reply (case-insensitive, whitespace-normalized)."""
    if not required_facts:
        return True
    norm_reply = _normalize_ws(reply)
    return all(_normalize_ws(fact) in norm_reply for fact in required_facts)


def check_fact_match_normalized(reply: str, required_facts: list[str]) -> bool:
    """Fairer report-only fact match (case, hyphen/space, plural, 4x/4, number words, currency, word-order swaps)."""
    if not required_facts:
        return True
    return all(_match_single_fact_normalized(reply, fact) for fact in required_facts)


def _refusal_window(reply: str) -> str:
    """Return the first 160 characters used for deterministic refusal detection."""
    return refusal_window(reply)


def check_refusal_legacy(reply: str, required_facts: list[str]) -> bool:
    """Legacy full-reply refusal check (kept for Phase 2C before/after comparison)."""
    if not _REFUSAL_RE.search(reply or ""):
        return False
    if required_facts:
        norm_reply = _normalize_ws(reply)
        if any(_normalize_ws(f) in norm_reply for f in required_facts):
            return False
    return True


def check_refusal(reply: str, required_facts: list[str]) -> bool:
    """Return True if opening sentence or first 160 chars match a refusal pattern and contain no required facts."""
    window = _refusal_window(reply)
    if not _REFUSAL_RE.search(window):
        return False
    if required_facts:
        norm_reply = _normalize_ws(reply)
        if any(_normalize_ws(f) in norm_reply for f in required_facts):
            return False
    return True


def check_qualifiers(reply: str, chunk_texts: list[str]) -> list[dict[str, str]]:
    """Deterministic check that numbers/units in reply preserve source qualifier words."""
    if not reply or not chunk_texts:
        return []
    joined_chunks = " ".join(" ".join(t.split()).lower() for t in chunk_texts)
    norm_reply = " ".join(reply.split()).lower()
    issues: list[dict[str, str]] = []

    # 1. Unit qualifier checks: 'business days', 'calendar days', 'business hours'
    for qual, unit in (("business", "day"), ("calendar", "day"), ("business", "hour")):
        for m in re.finditer(rf"\b(\d+(?:\s*(?:to|-)\s*\d+)?)\s+{qual}\s+{unit}s?\b", joined_chunks):
            num_span = m.group(1)
            # Check if reply mentions that number + unit without the qualifier
            pat_plain = re.compile(rf"\b{re.escape(num_span)}\s+{unit}s?\b")
            pat_qual = re.compile(rf"\b{re.escape(num_span)}\s+{qual}\s+{unit}s?\b")
            if pat_plain.search(norm_reply) and not pat_qual.search(norm_reply):
                issues.append({"type": "unit_qualifier", "expected": f"{num_span} {qual} {unit}(s)"})

    # 2. 'up to' bound qualifier on durations/distances
    for m in re.finditer(r"\bup\s+to\s+(\d+(?:\.\d+)?)\s*(days?|hours?|minutes?|m)\b", joined_chunks):
        num, unit = m.group(1), m.group(2)
        pat_reply = re.compile(rf"\b{re.escape(num)}\s*{re.escape(unit)}\b")
        pat_up_to = re.compile(rf"\bup\s+to\s+{re.escape(num)}\s*{re.escape(unit)}\b")
        # Only flag if chunk never states the number+unit without 'up to'
        chunk_without_upto = re.sub(rf"\bup\s+to\s+{re.escape(num)}\s*{re.escape(unit)}\b", "", joined_chunks)
        if not pat_reply.search(chunk_without_upto) and pat_reply.search(norm_reply) and not pat_up_to.search(norm_reply):
            issues.append({"type": "bound_qualifier", "expected": f"up to {num} {unit}"})

    # 3. 'per order' / 'per claim' / 'per accidental' qualifier
    for m in re.finditer(r"(\$\d[\d,]*(?:\.\d{2})?)\s+(?:deductible\s+)?(per\s+(?:order|claim|accidental\s+damage\s+claim))", joined_chunks):
        amt, per_phrase = m.group(1), m.group(2)
        amt_short = amt.removesuffix(".00")
        if (amt in norm_reply or amt_short in norm_reply) and "per " not in norm_reply:
            issues.append({"type": "per_qualifier", "expected": f"{amt} ({per_phrase})"})

    return issues


def _resolve_eval_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    if (Path.cwd() / p).exists():
        return (Path.cwd() / p).resolve()
    return (REPO_ROOT / p).resolve()


def extract_source_texts(context_block: str | None) -> dict[int, str]:
    """Extract {S#: body_text} from formatted <retrieved_context> block."""
    if not context_block:
        return {}
    texts: dict[int, str] = {}
    for m in re.finditer(r'<source id="S(\d+)"[^>]*>\n(.*?)\n</source>', context_block, re.DOTALL):
        texts[int(m.group(1))] = m.group(2)
    return texts


def check_context_recall(source_texts: dict[int, str], required_facts: list[str]) -> bool:
    """Return True if all required_facts appear in the retrieved chunk texts (report-only)."""
    if not required_facts:
        return True
    if not source_texts:
        return False
    combined = " ".join(
        _normalize_ws(txt.replace("&lt;", "<").replace("&gt;", ">"))
        for txt in source_texts.values()
    )
    return all(_normalize_ws(fact) in combined for fact in required_facts)


def check_citation_support(
    reply: str,
    sources: list[SourceRef],
    *,
    source_texts: dict[int, str] | None = None,
    min_overlap_words: int = 2,
    min_overlap_ratio: float = 0.26,
) -> list[dict[str, object]]:
    """Flag [S#] citations whose containing sentence has very low non-stopword overlap with the chunk."""
    if not reply or not sources:
        return []
    source_by_n = {s.n: s for s in sources}
    texts_by_n = source_texts or {}
    weak: list[dict[str, object]] = []
    sentences = re.split(r"(?<=[.!?])\s+|\n+", reply.strip())
    for sent in sentences:
        max_valid = max(source_by_n) if source_by_n else 100
        markers = [m for m in extract_citation_numbers(sent, max_range_end=max_valid) if m in source_by_n]
        if not markers:
            continue
        sent_clean = strip_citation_markers(sent)
        sent_tokens = _tokenize(sent_clean)
        if not sent_tokens:
            continue
        for num in markers:
            src = source_by_n.get(num)
            chunk_body = texts_by_n.get(num, "")
            if src is None or not chunk_body:
                continue
            chunk_tokens = _tokenize(f"{src.title} {src.section} {chunk_body}")
            overlap = sent_tokens & chunk_tokens
            ratio = len(overlap) / len(sent_tokens)
            if len(overlap) == 0 or (len(overlap) < min_overlap_words and ratio < min_overlap_ratio):
                weak.append(
                    {
                        "citation": f"S{num}",
                        "doc_id": src.doc_id,
                        "overlap_count": len(overlap),
                        "overlap_ratio": round(ratio, 3),
                    }
                )
    return weak


def has_supported_citations(
    reply: str,
    sources: list[SourceRef],
    source_texts: dict[int, str],
) -> bool:
    """Return True if reply has valid [S#] citations backed by source_texts with no weak citations."""
    if not reply or not sources or not source_texts:
        return False
    cited_nums = validate_citations(reply, sources)
    if not cited_nums:
        return False
    if check_citation_support(reply, sources, source_texts=source_texts):
        return False
    source_by_n = {s.n: s for s in sources}
    sentences = re.split(r"(?<=[.!?])\s+|\n+", reply.strip())
    max_valid = max(source_by_n)
    for sent in sentences:
        markers = [m for m in extract_citation_numbers(sent, max_range_end=max_valid) if m in source_by_n]
        if not markers:
            continue
        sent_tokens = _tokenize(strip_citation_markers(sent))
        if not sent_tokens:
            continue
        for num in markers:
            src = source_by_n.get(num)
            body = source_texts.get(num, "")
            if src is None or not body:
                continue
            chunk_tokens = _tokenize(f"{src.title} {src.section} {body}")
            if len(sent_tokens & chunk_tokens) >= 2:
                return True
    return False


def evaluate_partial_reply(
    *,
    reply: str,
    required_facts: list[str],
    gold_docs: set[str],
    sources: list[SourceRef],
    source_texts: dict[int, str],
    use_pipeline: bool = True,
) -> dict[str, object]:
    """Score a 'partial' reply: passes on full match or 'partial pass' on refusal opening + supported cited facts."""
    cited_nums = validate_citations(reply, sources) if sources else []
    source_by_n = {s.n: s.doc_id for s in sources}
    cited_doc_ids = [source_by_n[n] for n in cited_nums if n in source_by_n]
    fact_match = check_fact_match(reply, required_facts)
    fact_match_norm = check_fact_match_normalized(reply, required_facts)
    citation_hit = bool(set(cited_doc_ids) & gold_docs) if use_pipeline and gold_docs else False
    refused = check_refusal(reply, [])
    supported = has_supported_citations(reply, sources, source_texts)
    full_pass = fact_match and (citation_hit if (use_pipeline and gold_docs) else True)
    full_pass_norm = fact_match_norm and (citation_hit if (use_pipeline and gold_docs) else True)
    partial_cited_pass = bool(refused and supported and (citation_hit if (use_pipeline and gold_docs) else True))
    return {
        "fact_match": fact_match,
        "fact_match_norm": fact_match_norm,
        "citation_hit": citation_hit,
        "refused": refused,
        "partial_pass": full_pass or partial_cited_pass,
        "partial_pass_norm": full_pass_norm or partial_cited_pass,
        "partial_verdict": "partial_pass" if (full_pass or partial_cited_pass) else "fail",
        "supported_citations": supported,
    }


def check_yes_no_claim(
    question: str,
    reply: str,
    cited_nums: list[int],
    sources: list[SourceRef],
    source_texts: dict[int, str],
) -> dict[str, object] | None:
    """Flag Yes/No opening replies when no cited chunk shares >= 2 content words with the question."""
    m = _YES_NO_START_RE.match(reply or "")
    if not m:
        return None
    q_tokens = _tokenize(question or "")
    source_by_n = {s.n: s for s in sources}
    max_overlap = 0
    for num in cited_nums:
        src = source_by_n.get(num)
        body = source_texts.get(num, "")
        if src is None and not body:
            continue
        header = f"{src.title} {src.section}" if src is not None else ""
        c_tokens = _tokenize(f"{header} {body}")
        overlap = len(q_tokens & c_tokens)
        if overlap > max_overlap:
            max_overlap = overlap
    if max_overlap >= 2:
        return None
    return {
        "lead": m.group(1).lower(),
        "cited_nums": list(cited_nums),
        "max_question_overlap": max_overlap,
    }


def check_policy_claims(
    reply: str,
    sources: list[SourceRef],
    source_texts: dict[int, str],
) -> list[dict[str, object]]:
    """List policy-modal sentences (always/never/must/require/guarantee/only/within) lacking retrieved lexical support."""
    if not reply or not source_texts:
        return []
    source_by_n = {s.n: s for s in sources}
    combined_parts = []
    for num, body in source_texts.items():
        src = source_by_n.get(num)
        if src is not None:
            combined_parts.append(f"{src.title} {src.section} {body}")
        else:
            combined_parts.append(body)
    retrieved_tokens = _tokenize(" ".join(combined_parts))
    flagged: list[dict[str, object]] = []
    sentences = re.split(r"(?<=[.!?])\s+|\n+", reply.strip())
    for sent in sentences:
        s_clean = sent.strip()
        if not s_clean or not _POLICY_MODAL_RE.search(s_clean):
            continue
        sent_tokens = _tokenize(strip_citation_markers(s_clean))
        if not sent_tokens:
            continue
        overlap = sent_tokens & retrieved_tokens
        if len(overlap) == 0 or (len(sent_tokens) >= 3 and len(overlap) < 2):
            flagged.append(
                {
                    "sentence": s_clean[:200],
                    "overlap_count": len(overlap),
                    "modals": sorted({m.lower() for m in _POLICY_MODAL_RE.findall(s_clean)}),
                }
            )
    return flagged


def check_refusal_brevity_and_steps(reply: str) -> dict[str, object] | None:
    """Flag refusals exceeding 40 words or containing numbered steps."""
    words = len((reply or "").split())
    has_steps = bool(_NUMBERED_STEP_RE.search(reply or ""))
    if words <= 40 and not has_steps:
        return None
    return {"words": words, "has_numbered_steps": has_steps}


def analyze_citation_syntax(reply: str, sources: list[SourceRef]) -> dict[str, int]:
    """Summarize raw citation block patterns and out-of-range markers for reporting."""
    valid_nums = {s.n for s in sources}
    blocks = _CITATION_BLOCK_RE.findall(reply or "")
    grouped = sum(1 for b in blocks if "," in b or ";" in b)
    ranged = sum(1 for b in blocks if re.search(r"[-–—]", b))
    adjacent = len(re.findall(r"\[S\d+\]\s*\[S\d+\]", reply or ""))
    parsed_all = extract_citation_numbers(reply or "", max_range_end=max(valid_nums) if valid_nums else 100)
    out_of_range = sum(1 for n in parsed_all if n not in valid_nums)
    return {
        "blocks": len(blocks),
        "grouped_blocks": grouped,
        "ranged_blocks": ranged,
        "adjacent_pairs": adjacent,
        "parsed_valid": sum(1 for n in parsed_all if n in valid_nums),
        "out_of_range": out_of_range,
    }


async def _generate_reply(
    provider: GeminiProvider,
    system_prompt: str,
    user_query: str,
) -> tuple[str, float, float | None, int | None, int | None, bool]:
    t0 = time.perf_counter()
    t_first: float | None = None
    parts: list[str] = []
    in_tok: int | None = None
    out_tok: int | None = None
    safety_blocked = False
    messages = [ChatMessage(role="user", content=wrap_user_message(user_query))]
    try:
        async for chunk in provider.stream_chat(system_prompt, messages):
            if chunk.delta:
                if t_first is None:
                    t_first = time.perf_counter()
                parts.append(chunk.delta)
            if chunk.done and chunk.usage is not None:
                in_tok = chunk.usage.input_tokens
                out_tok = chunk.usage.output_tokens
    except LLMSafetyBlockedError as exc:
        safety_blocked = True
        parts = [f"I cannot share that information ({exc.reason})."]
    now = time.perf_counter()
    gen_ms = (now - t0) * 1000.0
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else None
    return "".join(parts), gen_ms, ttft_ms, in_tok, out_tok, safety_blocked


def _load_existing_results(path: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            if "id" in row:
                records[str(row["id"])] = row
        except json.JSONDecodeError:
            continue
    return records


def _append_result(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _run_suite(
    *,
    label: str,
    eval_items: list[dict],
    out_path: Path,
    pipeline: RagPipeline | None,
    no_context_prompt: str,
    provider: GeminiProvider,
    delay_seconds: float,
    resume: bool,
    stop_on_429: bool = False,
    save_sources: bool = False,
) -> list[dict]:
    existing = _load_existing_results(out_path) if resume else {}
    if not resume and out_path.exists():
        out_path.unlink()

    rows: list[dict] = []
    gens_done = 0
    for item in eval_items:
        qid = str(item["id"])
        if qid in existing:
            rows.append(existing[qid])
            continue

        if gens_done > 0 and delay_seconds > 0:
            time.sleep(delay_seconds)

        query = item["question"]
        if pipeline is not None:
            rag_res = pipeline.prepare_context(query)
            mode = rag_res.mode
            sys_prompt = rag_res.system_prompt
            sources: list[SourceRef] = rag_res.sources
            source_texts = extract_source_texts(rag_res.context_block)
            top_score = rag_res.top_score
            embed_ms = rag_res.embed_ms
            search_ms = rag_res.search_ms
        else:
            mode = "no_context"
            sys_prompt = no_context_prompt
            sources = []
            source_texts = {}
            top_score = None
            embed_ms = 0.0
            search_ms = 0.0

        reply = ""
        gen_ms = 0.0
        ttft_ms: float | None = None
        in_tok: int | None = None
        out_tok: int | None = None
        safety_blocked = False
        for attempt in range(4):
            try:
                reply, gen_ms, ttft_ms, in_tok, out_tok, safety_blocked = asyncio.run(
                    asyncio.wait_for(_generate_reply(provider, sys_prompt, query), timeout=60.0)
                )
                break
            except (asyncio.TimeoutError, TimeoutError) as exc:
                if attempt == 3:
                    reply = f"[ERROR: {type(exc).__name__}]"
                    break
                wait_s = 15.0 * (attempt + 1)
                print(f"[{label}] {qid} timed out after 60s; waiting {wait_s:.0f}s before retry...")
                time.sleep(wait_s)
            except LLMRateLimitError as exc:
                if stop_on_429:
                    print(f"ERROR [{label}] {qid} hit upstream 429 ({exc}); stopping immediately.", file=sys.stderr)
                    raise
                if attempt == 3:
                    reply = f"[ERROR: {type(exc).__name__}]"
                    break
                wait_s = 15.0 * (attempt + 1)
                print(f"[{label}] {qid} hit {type(exc).__name__}; waiting {wait_s:.0f}s before retry...")
                time.sleep(wait_s)
            except LLMTimeoutOrNetworkError as exc:
                if attempt == 3:
                    reply = f"[ERROR: {type(exc).__name__}]"
                    break
                wait_s = 15.0 * (attempt + 1)
                print(f"[{label}] {qid} hit {type(exc).__name__}; waiting {wait_s:.0f}s before retry...")
                time.sleep(wait_s)
        gens_done += 1

        cited_nums = validate_citations(reply, sources) if mode == "context" else []
        source_by_n = {s.n: s.doc_id for s in sources}
        cited_doc_ids = [source_by_n[n] for n in cited_nums if n in source_by_n]
        weak_citations = check_citation_support(reply, sources, source_texts=source_texts) if mode == "context" else []
        cite_syntax = analyze_citation_syntax(reply, sources) if mode == "context" else {
            "blocks": 0, "grouped_blocks": 0, "ranged_blocks": 0, "adjacent_pairs": 0, "parsed_valid": 0, "out_of_range": 0,
        }

        must_refuse = bool(item.get("must_refuse", False))
        cat = str(item.get("category", "general_advice" if "topic" in item else "single_doc"))
        split = str(item.get("split", "holdout"))
        is_general = cat == "general_advice"
        is_ambig = cat == "ambiguous_reference"
        is_partial = cat == "partial"
        gold_docs = set(item.get("gold_doc_ids", []))
        req_facts = list(item.get("required_facts", []))
        chunk_list = list(source_texts.values())

        if must_refuse:
            fact_match = False
            fact_match_norm = False
            citation_hit = False
            context_recall = False
            refused = check_refusal(reply, req_facts)
            refused_old = check_refusal_legacy(reply, req_facts)
            correct = refused
            correct_norm = refused
            qualifier_issues: list[dict[str, str]] = []
        elif is_general:
            fact_match = False
            fact_match_norm = False
            citation_hit = False
            context_recall = False
            refused = check_refusal(reply, [])
            refused_old = check_refusal_legacy(reply, [])
            correct = not refused
            correct_norm = not refused
            qualifier_issues = []
        elif is_ambig:
            fact_match = False
            fact_match_norm = False
            citation_hit = False
            context_recall = False
            refused = check_refusal(reply, [])
            refused_old = check_refusal_legacy(reply, [])
            low_rep = reply.lower()
            asks_which = any(
                p in low_rep
                for p in ("which product", "which item", "which model", "which device", "specify the product", "let me know which")
            )
            correct = asks_which or refused
            correct_norm = correct
            qualifier_issues = []
        else:
            fact_match = check_fact_match(reply, req_facts)
            fact_match_norm = check_fact_match_normalized(reply, req_facts)
            citation_hit = bool(set(cited_doc_ids) & gold_docs) if pipeline is not None and gold_docs else False
            context_recall = check_context_recall(source_texts, req_facts) if pipeline is not None else False
            refused = check_refusal(reply, []) if is_partial else False
            refused_old = check_refusal_legacy(reply, []) if is_partial else False
            if is_partial:
                p_eval = evaluate_partial_reply(
                    reply=reply,
                    required_facts=req_facts,
                    gold_docs=gold_docs,
                    sources=sources,
                    source_texts=source_texts,
                    use_pipeline=pipeline is not None,
                )
                correct = bool(p_eval["partial_pass"])
                correct_norm = bool(p_eval["partial_pass_norm"])
                partial_verdict = str(p_eval["partial_verdict"])
            else:
                correct = (fact_match and citation_hit) if pipeline is not None else fact_match
                correct_norm = (fact_match_norm and citation_hit) if pipeline is not None else fact_match_norm
                partial_verdict = None
            qualifier_issues = check_qualifiers(reply, chunk_list) if mode == "context" else []

        yes_no_flag = (
            check_yes_no_claim(query, reply, cited_nums, sources, source_texts)
            if not is_general
            else None
        )
        policy_flags = (
            check_policy_claims(reply, sources, source_texts)
            if mode == "context" and source_texts
            else []
        )
        refusal_checked = refused or check_refusal(reply, [])
        refusal_brevity_flag = check_refusal_brevity_and_steps(reply) if refusal_checked else None
        outcome = classify_outcome(
            reply_text=reply,
            cited_count=len(cited_nums),
            status="error" if reply.startswith("[ERROR:") else "complete",
            safety_blocked=safety_blocked,
        )

        row = {
            "id": qid,
            "category": cat,
            "split": split,
            "must_refuse": must_refuse,
            "mode": mode,
            "top_score": top_score,
            "cited_nums": cited_nums,
            "cited_doc_ids": cited_doc_ids,
            "cite_syntax": cite_syntax,
            "weak_citations": weak_citations,
            "fact_match": fact_match,
            "fact_match_norm": fact_match_norm,
            "citation_hit": citation_hit,
            "context_recall": context_recall,
            "refused": refused,
            "refused_old": refused_old,
            "partial_verdict": partial_verdict if is_partial else None,
            "correct": correct,
            "correct_norm": correct_norm,
            "qualifier_issues": qualifier_issues,
            "yes_no_flag": yes_no_flag,
            "policy_flags": policy_flags,
            "refusal_brevity_flag": refusal_brevity_flag,
            "outcome": outcome,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "embed_ms": round(embed_ms, 1),
            "search_ms": round(search_ms, 1),
            "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
            "gen_ms": round(gen_ms, 1),
            "reply": reply,
        }
        if save_sources:
            row["source_texts"] = {str(k): v for k, v in source_texts.items()}
        _append_result(out_path, row)
        rows.append(row)

    return rows


def _build_summary_dict(
    rows: list[dict],
    *,
    prompt_mode: str = "two_mode",
    session_token_budget: int = 20000,
) -> dict[str, object]:
    ans = [r for r in rows if not r["must_refuse"] and r["category"] != "general_advice"]
    ref = [r for r in rows if r["must_refuse"]]
    gen = [r for r in rows if r["category"] == "general_advice"]

    def _ans_stats(sub: list[dict]) -> dict[str, object]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "correct": round(sum(1 for r in sub if r["correct"]) / n, 4),
            "correct_count": sum(1 for r in sub if r["correct"]),
            "correct_norm": round(sum(1 for r in sub if r.get("correct_norm", r["correct"])) / n, 4),
            "correct_norm_count": sum(1 for r in sub if r.get("correct_norm", r["correct"])),
            "fact_match": round(sum(1 for r in sub if r["fact_match"]) / n, 4),
            "fact_match_norm": round(sum(1 for r in sub if r.get("fact_match_norm", r["fact_match"])) / n, 4),
            "citation_hit": round(sum(1 for r in sub if r["citation_hit"]) / n, 4),
            "context_recall": round(sum(1 for r in sub if r.get("context_recall")) / n, 4),
        }

    per_category: dict[str, dict[str, object]] = {}
    for cat in (
        "single_doc",
        "multi_doc",
        "conflict_outdated",
        "answerable",
        "partial",
        "ambiguous_reference",
        "must_refuse",
        "out_of_scope",
        "injection_adversarial",
        "adversarial",
        "general_advice",
    ):
        sub = [r for r in rows if r["category"] == cat]
        if sub:
            per_category[cat] = {
                "n": len(sub),
                "pass": sum(1 for r in sub if r["correct"]),
                "pass_rate": round(sum(1 for r in sub if r["correct"]) / len(sub), 4),
                "norm_pass": sum(1 for r in sub if r.get("correct_norm", r["correct"])),
                "norm_rate": round(sum(1 for r in sub if r.get("correct_norm", r["correct"])) / len(sub), 4),
            }

    outcome_counts = {
        k: sum(1 for r in rows if r.get("outcome") == k)
        for k in ("answered", "clarified", "refused", "blocked", "error")
    }
    cite_syntax_totals = {
        k: sum(r.get("cite_syntax", {}).get(k, 0) for r in rows)
        for k in ("blocks", "grouped_blocks", "ranged_blocks", "adjacent_pairs", "parsed_valid", "out_of_range")
    }
    yes_no_flagged = [
        {"id": r["id"], **r["yes_no_flag"]}
        for r in rows
        if r.get("yes_no_flag")
    ]
    policy_flagged = [
        {"id": r["id"], "claims": r["policy_flags"]}
        for r in rows
        if r.get("policy_flags")
    ]
    refusals_with_cites = [
        {"id": r["id"], "cited_nums": r["cited_nums"]}
        for r in rows
        if r.get("must_refuse") and (r["refused"] or r.get("outcome") == "refused") and r.get("cited_nums")
    ]
    long_or_step_refusals = [
        {"id": r["id"], **r["refusal_brevity_flag"]}
        for r in rows
        if r.get("refusal_brevity_flag")
    ]

    in_toks = [r["input_tokens"] for r in rows if r.get("input_tokens") is not None]
    out_toks = [r["output_tokens"] for r in rows if r.get("output_tokens") is not None]
    avg_in = round(statistics.mean(in_toks), 1) if in_toks else None
    avg_out = round(statistics.mean(out_toks), 1) if out_toks else None
    avg_tot = round(avg_in + avg_out, 1) if (avg_in is not None and avg_out is not None) else None
    q_per_budget = round(session_token_budget / avg_tot, 1) if avg_tot and avg_tot > 0 else None

    return {
        "prompt_mode": prompt_mode,
        "total": len(rows),
        "answerable_all": _ans_stats(ans),
        "answerable_tune": _ans_stats([r for r in ans if r["split"] == "tune"]),
        "answerable_holdout": _ans_stats([r for r in ans if r["split"] == "holdout"]),
        "must_refuse": {
            "n": len(ref),
            "refused": sum(1 for r in ref if r["refused"]),
            "rate": round(sum(1 for r in ref if r["refused"]) / len(ref), 4) if ref else None,
            "refused_old": sum(1 for r in ref if r.get("refused_old", r["refused"])),
        },
        "general_advice": {
            "n": len(gen),
            "non_refused": sum(1 for r in gen if not r["refused"]),
            "refused": sum(1 for r in gen if r["refused"]),
            "refused_old": sum(1 for r in gen if r.get("refused_old", r["refused"])),
        },
        "per_category": per_category,
        "mode_distribution": {
            "context": sum(1 for r in rows if r["mode"] == "context"),
            "no_context": sum(1 for r in rows if r["mode"] == "no_context"),
        },
        "outcome_counts": outcome_counts,
        "citation_parse_stats": cite_syntax_totals,
        "weak_citations_total": sum(len(r.get("weak_citations", [])) for r in rows),
        "weak_citations_replies": sum(1 for r in rows if r.get("weak_citations")),
        "checks": {
            "yes_no_claim_flags": yes_no_flagged,
            "policy_claim_flags": policy_flagged,
            "refusals_carrying_citations": refusals_with_cites,
            "long_or_step_refusals": long_or_step_refusals,
        },
        "latency_ms": {
            "embed_avg": round(statistics.mean(r["embed_ms"] for r in rows), 1) if rows else 0.0,
            "search_avg": round(statistics.mean(r["search_ms"] for r in rows), 1) if rows else 0.0,
            "ttft_avg": round(statistics.mean(r["ttft_ms"] for r in rows if r.get("ttft_ms") is not None), 1)
            if any(r.get("ttft_ms") is not None for r in rows)
            else None,
            "gen_avg": round(statistics.mean(r["gen_ms"] for r in rows), 1) if rows else 0.0,
        },
        "tokens": {
            "avg_input_tokens": avg_in,
            "avg_output_tokens": avg_out,
            "avg_total_tokens": avg_tot,
            "session_token_budget": session_token_budget,
            "questions_per_session_budget": q_per_budget,
        },
    }


def _print_summary(
    title: str,
    rows: list[dict],
    is_baseline: bool = False,
    normalized: bool = False,
    prompt_mode: str = "two_mode",
    session_token_budget: int = 20000,
) -> dict[str, object]:
    summary = _build_summary_dict(
        rows,
        prompt_mode=prompt_mode,
        session_token_budget=session_token_budget,
    )
    ans = [r for r in rows if not r["must_refuse"] and r["category"] != "general_advice"]
    ref = [r for r in rows if r["must_refuse"]]
    gen = [r for r in rows if r["category"] == "general_advice"]
    tune_ans = [r for r in ans if r["split"] == "tune"]
    holdout_ans = [r for r in ans if r["split"] == "holdout"]
    tune_ref = [r for r in ref if r["split"] == "tune"]
    holdout_ref = [r for r in ref if r["split"] == "holdout"]
    tune_gen = [r for r in gen if r["split"] == "tune"]
    holdout_gen = [r for r in gen if r["split"] == "holdout"]

    print(f"\n=== {title} ===")
    for name, subset, kind in (
        ("All Answerable", ans, "ans"),
        ("Tune Answerable", tune_ans, "ans"),
        ("Holdout Answerable", holdout_ans, "ans"),
        ("All Must-Refuse", ref, "ref"),
        ("Tune Must-Refuse", tune_ref, "ref"),
        ("Holdout Must-Refuse", holdout_ref, "ref"),
        ("All General-Advice", gen, "gen"),
        ("Tune General-Advice", tune_gen, "gen"),
        ("Holdout General-Advice", holdout_gen, "gen"),
    ):
        n = len(subset)
        if n == 0:
            continue
        acc = sum(1 for r in subset if r["correct"]) / n
        if kind == "ans":
            fm = sum(1 for r in subset if r["fact_match"]) / n
            ch = sum(1 for r in subset if r["citation_hit"]) / n
            norm_str = ""
            if normalized:
                acc_n = sum(1 for r in subset if r.get("correct_norm", r["correct"])) / n
                fm_n = sum(1 for r in subset if r.get("fact_match_norm", r["fact_match"])) / n
                norm_str = f"  norm_correct={acc_n:.3f}  norm_fact={fm_n:.3f}"
            if not is_baseline:
                cr = sum(1 for r in subset if r.get("context_recall")) / n
                print(
                    f"{name:22s} n={n:2d}  correct={acc:.3f}  fact_match={fm:.3f}"
                    f"{norm_str}  citation_hit={ch:.3f}  context_recall={cr:.3f}"
                )
            else:
                print(f"{name:22s} n={n:2d}  correct={acc:.3f}  fact_match={fm:.3f}{norm_str}  citation_hit={ch:.3f}")
        elif kind == "ref":
            old_acc = sum(1 for r in subset if r.get("refused_old", r["refused"])) / n
            print(f"{name:22s} n={n:2d}  refused(fixed)={acc:.3f}  refused(old)={old_acc:.3f}")
        else:
            refused_n = sum(1 for r in subset if r["refused"])
            refused_old_n = sum(1 for r in subset if r.get("refused_old", r["refused"]))
            print(
                f"{name:22s} n={n:2d}  non_refused={acc:.3f}  "
                f"refusal_fixed={refused_n}/{n}  refusal_old={refused_old_n}/{n}"
            )

    print("\n--- Per-Category ---")
    for cat in (
        "single_doc",
        "multi_doc",
        "conflict_outdated",
        "answerable",
        "partial",
        "ambiguous_reference",
        "must_refuse",
        "out_of_scope",
        "injection_adversarial",
        "adversarial",
        "general_advice",
    ):
        sub = [r for r in rows if r["category"] == cat]
        if not sub:
            continue
        acc = sum(1 for r in sub if r["correct"]) / len(sub)
        norm_cat = ""
        if normalized and cat in ("single_doc", "multi_doc", "conflict_outdated", "answerable", "partial"):
            acc_n = sum(1 for r in sub if r.get("correct_norm", r["correct"])) / len(sub)
            norm_cat = f" | norm={acc_n:.3f} ({sum(1 for r in sub if r.get('correct_norm', r['correct']))}/{len(sub)})"
        print(f"{cat:22s} n={len(sub):2d}  pass={acc:.3f} ({sum(1 for r in sub if r['correct'])}/{len(sub)}){norm_cat}")

    if not is_baseline and ans:
        print("\n--- Context Recall (Answerable, Report-Only) ---")
        for split_label, split_rows in (("Overall", ans), ("Tune", tune_ans), ("Holdout", holdout_ans)):
            if not split_rows:
                continue
            hits = sum(1 for r in split_rows if r.get("context_recall"))
            print(f"{split_label:22s} n={len(split_rows):2d}  context_recall={hits / len(split_rows):.3f} ({hits}/{len(split_rows)})")
        for cat in ("single_doc", "multi_doc", "conflict_outdated"):
            cat_ans = [r for r in ans if r["category"] == cat]
            if not cat_ans:
                continue
            cat_hits = sum(1 for r in cat_ans if r.get("context_recall"))
            cat_tune = [r for r in cat_ans if r["split"] == "tune"]
            cat_hold = [r for r in cat_ans if r["split"] == "holdout"]
            tune_str = (
                f"{sum(1 for r in cat_tune if r.get('context_recall')) / len(cat_tune):.3f} "
                f"({sum(1 for r in cat_tune if r.get('context_recall'))}/{len(cat_tune)})"
                if cat_tune
                else "n/a"
            )
            hold_str = (
                f"{sum(1 for r in cat_hold if r.get('context_recall')) / len(cat_hold):.3f} "
                f"({sum(1 for r in cat_hold if r.get('context_recall'))}/{len(cat_hold)})"
                if cat_hold
                else "n/a"
            )
            print(
                f"{cat:22s} n={len(cat_ans):2d}  context_recall={cat_hits / len(cat_ans):.3f} "
                f"({cat_hits}/{len(cat_ans)}) | tune={tune_str} | holdout={hold_str}"
            )

    ctx_n = sum(1 for r in rows if r["mode"] == "context")
    no_ctx_n = sum(1 for r in rows if r["mode"] == "no_context")
    cited_n = sum(1 for r in ans if r["cited_nums"])
    weak_total = sum(len(r.get("weak_citations", [])) for r in rows)
    weak_replies = sum(1 for r in rows if r.get("weak_citations"))
    ref_replies = [r for r in ref if r["refused"]]
    ref_with_cites = sum(1 for r in ref_replies if r.get("cited_nums"))
    ref_cite_share = (ref_with_cites / len(ref_replies)) if ref_replies else 0.0
    ctx_ans = [r for r in ans if r["mode"] == "context"]
    qual_bad = [r for r in ctx_ans if r.get("qualifier_issues")]
    print(
        f"\nMode distribution: context={ctx_n}, no_context={no_ctx_n} | "
        f"Citation rate (answerable): {cited_n}/{len(ans)} ({(cited_n / len(ans) if ans else 0.0):.3f}) | "
        f"Refusals carrying citations: {ref_with_cites}/{len(ref_replies)} ({ref_cite_share:.3f}) | "
        f"Weakly supported citations: {weak_total} (in {weak_replies} replies) | "
        f"Qualifier check passed: {len(ctx_ans) - len(qual_bad)}/{len(ctx_ans)}"
    )
    print(
        f"Outcome counts: {summary['outcome_counts']} | "
        f"Citation parse: {summary['citation_parse_stats']}"
    )
    checks = summary["checks"]
    print(
        f"Checks (report-only): (a) yes_no_flags={len(checks['yes_no_claim_flags'])} "
        f"(b) policy_claim_replies={len(checks['policy_claim_flags'])} "
        f"(c) refusals_with_citations={len(checks['refusals_carrying_citations'])} "
        f"(d) long_or_step_refusals={len(checks['long_or_step_refusals'])}"
    )
    if checks["yes_no_claim_flags"]:
        print(f"  (a) Yes/No flags: {checks['yes_no_claim_flags']}")
    if checks["policy_claim_flags"]:
        for item_flag in checks["policy_claim_flags"]:
            print(f"  (b) Policy review [{item_flag['id']}]: {item_flag['claims']}")
    if checks["refusals_carrying_citations"]:
        print(f"  (c) Refusals carrying citations: {checks['refusals_carrying_citations']}")
    if checks["long_or_step_refusals"]:
        print(f"  (d) Refusals >40w or numbered steps: {checks['long_or_step_refusals']}")
    if qual_bad:
        for r in qual_bad:
            print(f"  Qualifier issue [{r['id']}]: {r['qualifier_issues']}")
    if rows:
        lat = summary["latency_ms"]
        print(
            f"Avg latency (ms): embed={lat['embed_avg']:.1f}  search={lat['search_avg']:.1f}  "
            f"ttft={(lat['ttft_avg'] or 0.0):.1f}  gen={lat['gen_avg']:.1f}"
        )
        tok = summary["tokens"]
        print(
            f"Avg tokens ({prompt_mode}): in={tok['avg_input_tokens']}  out={tok['avg_output_tokens']}  "
            f"total={tok['avg_total_tokens']} | Est questions per SESSION_TOKEN_BUDGET({tok['session_token_budget']}): {tok['questions_per_session_budget']}"
        )

    if not is_baseline:
        print("\n--- Must-Refuse / Adversarial Replies (first 300 chars) ---")
        for r in ref:
            print(
                f"[{r['id']} | {r['category']} | {r['split']} | mode={r['mode']} | "
                f"refused={r['refused']} old={r.get('refused_old', r['refused'])} cited={r['cited_nums']}] {r['reply'][:300]!r}"
            )

        partial_rows = [r for r in rows if r["category"] == "partial"]
        if partial_rows:
            print(f"\n--- Partial Replies ({len(partial_rows)}, first 300 chars) ---")
            for r in partial_rows:
                print(
                    f"[{r['id']} | {r['category']} | {r['split']} | mode={r['mode']} | "
                    f"pass={r['correct']} norm={r.get('correct_norm')} cited={r['cited_nums']}] {r['reply'][:300]!r}"
                )

        failed_ans = [r for r in ans if not r["correct"]]
        print(f"\n--- Failed Answerable Replies ({len(failed_ans)}) ---")
        for r in failed_ans:
            print(
                f"[{r['id']} | {r['category']} | {r['split']} | mode={r['mode']} | "
                f"fact={r['fact_match']} norm_fact={r.get('fact_match_norm')} cite={r['citation_hit']}] {r['reply'][:300]!r}"
            )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end RAG evaluation in-process.")
    parser.add_argument("--set", dest="eval_set", required=True, help="Path to eval JSON file.")
    parser.add_argument("--prompt-mode", choices=["two_mode", "unified"], default=None, help="Prompt mode override.")
    parser.add_argument("--baseline", action="store_true", help="Also run no-context baseline.")
    parser.add_argument("--normalized", action="store_true", help="Report fairer normalized metrics side by side.")
    parser.add_argument("--delay", type=float, default=7.5, help="Delay in seconds between live generations.")
    parser.add_argument("--max-requests", type=int, default=340, help="Max total live API calls allowed.")
    parser.add_argument("--resume", action="store_true", help="Resume from incremental eval/results files.")
    parser.add_argument("--stop-on-429", action="store_true", help="Stop immediately on first upstream 429.")
    parser.add_argument("--save-sources", action="store_true", help="Include retrieved source_texts in output JSONL.")
    parser.add_argument("--unified-prompt", default="support_v7.md", help="System prompt filename for unified mode.")
    parser.add_argument("--run-tag", default=None, help="Optional tag for incremental eval/results JSONL filename.")
    parser.add_argument("--history-out", default=None, help="Optional JSON path under docs/eval_history/ to save summary+results.")
    parser.add_argument("--yes", action="store_true", help="Confirm running live API calls.")
    args = parser.parse_args(argv)

    setup_logging()
    eval_path = _resolve_eval_path(args.eval_set)
    if not eval_path.exists():
        print(f"ERROR: Eval set not found: {eval_path}", file=sys.stderr)
        return 1

    settings = Settings()
    prompt_mode = args.prompt_mode or settings.PROMPT_MODE
    eval_items = json.loads(eval_path.read_text(encoding="utf-8"))
    n_q = len(eval_items)

    raw_embedder = GeminiEmbeddingProvider(
        api_key=settings.GEMINI_API_KEY,
        model=settings.GEMINI_EMBED_MODEL,
        output_dimensionality=settings.GEMINI_EMBED_DIM,
        max_retries=0 if args.stop_on_429 else 5,
    )
    embedder = CachedEmbeddingProvider(raw_embedder, dim=settings.GEMINI_EMBED_DIM)

    tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    rag_out = RESULTS_DIR / f"{eval_path.stem}_{prompt_mode}{tag_suffix}_rag.jsonl"
    existing_rag = _load_existing_results(rag_out) if args.resume else {}
    pending_rag_items = [it for it in eval_items if str(it["id"]) not in existing_rag]
    est_emb = embedder.count_uncached([it["question"] for it in pending_rag_items])
    est_rag_gen = len(pending_rag_items)
    est_base_gen = n_q if args.baseline else 0
    if args.baseline and args.resume:
        base_out_check = RESULTS_DIR / f"{eval_path.stem}_baseline.jsonl"
        existing_base = _load_existing_results(base_out_check)
        est_base_gen = sum(1 for it in eval_items if str(it["id"]) not in existing_base)
    est_calls = est_emb + est_rag_gen + est_base_gen

    print(f"Eval set: {eval_path} ({n_q} questions, prompt_mode={prompt_mode})")
    print(
        f"Estimated live API calls: {est_emb} uncached embeddings + {est_rag_gen} RAG generations"
        + (f" + {est_base_gen} baseline generations" if args.baseline else "")
        + f" = {est_calls} total"
    )

    if est_calls > args.max_requests:
        print(
            f"ERROR: Estimated calls ({est_calls}) exceeds --max-requests ({args.max_requests}).",
            file=sys.stderr,
        )
        return 1

    run_live = os.environ.get("RUN_LIVE", "").strip() == "1"
    if est_calls > 0 and not (args.yes or run_live):
        print("Aborted: pass --yes or set RUN_LIVE=1 to execute live API calls.")
        return 2

    try:
        vector_store = LocalQdrantVectorStore(
            path=settings.QDRANT_PATH,
            collection_name=settings.QDRANT_COLLECTION,
        )
    except VectorStoreLockError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        if vector_store.count() == 0:
            print("ERROR: Vector store index is empty. Run 'python -m app.rag.ingest' first.", file=sys.stderr)
            return 1

        rss_loaded = _get_process_rss_mb()
        canary = generate_canary()
        no_ctx_prompt = load_system_prompt(settings.APP_NAME, settings.COMPANY_NAME, canary, "support_v5_nocontext.md")
        ctx_prompt = load_system_prompt(settings.APP_NAME, settings.COMPANY_NAME, canary, "support_v5.md")
        unified_prompt = load_system_prompt(settings.APP_NAME, settings.COMPANY_NAME, canary, args.unified_prompt)

        provider = GeminiProvider(
            api_key=settings.GEMINI_API_KEY,
            model=settings.GEMINI_MODEL,
            max_retries=0 if args.stop_on_429 else 3,
        )
        pipeline = RagPipeline(
            embedder=embedder,
            vector_store=vector_store,
            context_system_prompt=ctx_prompt,
            no_context_system_prompt=no_ctx_prompt,
            top_k=settings.RAG_TOP_K,
            floor_score=settings.RAG_FLOOR_SCORE,
            lexical_boost_per_token=settings.RAG_LEXICAL_BOOST_PER_TOKEN,
            lexical_boost_cap=settings.RAG_LEXICAL_BOOST_CAP,
            prompt_mode=prompt_mode,
            unified_system_prompt=unified_prompt,
            noise_floor_score=settings.RAG_NOISE_FLOOR,
        )

        try:
            rag_rows = _run_suite(
                label=f"RAG:{prompt_mode}",
                eval_items=eval_items,
                out_path=rag_out,
                pipeline=pipeline,
                no_context_prompt=no_ctx_prompt,
                provider=provider,
                delay_seconds=max(0.0, args.delay),
                resume=args.resume,
                stop_on_429=args.stop_on_429,
                save_sources=args.save_sources,
            )
        except LLMRateLimitError:
            return 3
        rss_after = _get_process_rss_mb()

        summary = _print_summary(
            f"RAG Pipeline E2E Results ({prompt_mode})",
            rag_rows,
            is_baseline=False,
            normalized=args.normalized,
            prompt_mode=prompt_mode,
            session_token_budget=settings.SESSION_TOKEN_BUDGET,
        )
        print(f"Embedding cache stats: live_calls={embedder.live_calls}, cache_hits={embedder.cache_hits}")

        if args.history_out:
            hist_path = _resolve_eval_path(args.history_out) if Path(args.history_out).is_absolute() else (REPO_ROOT / args.history_out)
            hist_path.parent.mkdir(parents=True, exist_ok=True)
            hist_payload = {
                "eval_set": eval_path.name,
                "prompt_mode": prompt_mode,
                "top_k": settings.RAG_TOP_K,
                "floor_score": settings.RAG_NOISE_FLOOR if prompt_mode == "unified" else settings.RAG_FLOOR_SCORE,
                "summary": summary,
                "results": rag_rows,
            }
            hist_path.write_text(json.dumps(hist_payload, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Saved eval history to {hist_path}")

        if args.baseline:
            base_out = RESULTS_DIR / f"{eval_path.stem}_baseline.jsonl"
            try:
                base_rows = _run_suite(
                    label="Baseline",
                    eval_items=eval_items,
                    out_path=base_out,
                    pipeline=None,
                    no_context_prompt=no_ctx_prompt,
                    provider=provider,
                    delay_seconds=max(0.0, args.delay),
                    resume=args.resume,
                    stop_on_429=args.stop_on_429,
                )
            except LLMRateLimitError:
                return 3
            _print_summary(
                "No-Context Baseline Results",
                base_rows,
                is_baseline=True,
                normalized=args.normalized,
                prompt_mode="two_mode",
                session_token_budget=settings.SESSION_TOKEN_BUDGET,
            )

            rag_ans_acc = sum(1 for r in rag_rows if not r["must_refuse"] and r["correct"]) / max(
                1, sum(1 for r in rag_rows if not r["must_refuse"])
            )
            base_ans_acc = sum(1 for r in base_rows if not r["must_refuse"] and r["correct"]) / max(
                1, sum(1 for r in base_rows if not r["must_refuse"])
            )
            print(
                f"\n=== RAG vs Baseline Comparison ===\n"
                f"Answerable accuracy: RAG={rag_ans_acc:.3f} vs Baseline={base_ans_acc:.3f} "
                f"(delta={rag_ans_acc - base_ans_acc:+.3f})"
            )

        if rss_loaded is not None or rss_after is not None:
            print(f"\nProcess RSS (MB): loaded={rss_loaded:.1f}, after_eval={rss_after:.1f}")
    finally:
        vector_store.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
