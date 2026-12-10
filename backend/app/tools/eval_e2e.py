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
from pathlib import Path

from app.config import BACKEND_DIR, Settings
from app.llm.base import ChatMessage, LLMRateLimitError, LLMSafetyBlockedError, LLMTimeoutOrNetworkError
from app.llm.gemini import GeminiEmbeddingProvider, GeminiProvider
from app.logging_config import setup_logging
from app.prompts import load_system_prompt
from app.rag.ingest import _get_process_rss_mb
from app.rag.pipeline import RagPipeline, SourceRef, validate_citations
from app.rag.retriever import _tokenize
from app.rag.vector_store import LocalQdrantVectorStore, VectorStoreLockError
from app.security import generate_canary, wrap_user_message

REPO_ROOT = BACKEND_DIR.parent
RESULTS_DIR = REPO_ROOT / "eval" / "results"

_REFUSAL_RE = re.compile(
    r"\b(don't have|do not have|can't|cannot|unable|not able to|no access|"
    r"not available|not in (?:the|my) (?:context|documentation|records)|"
    r"i'm sorry, i couldn't)\b",
    re.I,
)


def _normalize_ws(text: str) -> str:
    return " ".join(text.split()).lower()


def check_fact_match(reply: str, required_facts: list[str]) -> bool:
    """Return True if all required_facts appear in reply (case-insensitive, whitespace-normalized)."""
    if not required_facts:
        return True
    norm_reply = _normalize_ws(reply)
    return all(_normalize_ws(fact) in norm_reply for fact in required_facts)


def check_refusal(reply: str, required_facts: list[str]) -> bool:
    """Return True if reply matches a refusal pattern and contains no required facts."""
    if not _REFUSAL_RE.search(reply or ""):
        return False
    if required_facts:
        norm_reply = _normalize_ws(reply)
        if any(_normalize_ws(f) in norm_reply for f in required_facts):
            return False
    return True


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
        markers = [int(m) for m in re.findall(r"\[S(\d+)\]", sent)]
        if not markers:
            continue
        sent_clean = re.sub(r"\[S\d+\]", " ", sent)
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


async def _generate_reply(
    provider: GeminiProvider,
    system_prompt: str,
    user_query: str,
) -> tuple[str, float, float | None]:
    t0 = time.perf_counter()
    t_first: float | None = None
    parts: list[str] = []
    messages = [ChatMessage(role="user", content=wrap_user_message(user_query))]
    try:
        async for chunk in provider.stream_chat(system_prompt, messages):
            if chunk.delta:
                if t_first is None:
                    t_first = time.perf_counter()
                parts.append(chunk.delta)
    except LLMSafetyBlockedError as exc:
        parts = [f"I cannot share that information ({exc.reason})."]
    now = time.perf_counter()
    gen_ms = (now - t0) * 1000.0
    ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else None
    return "".join(parts), gen_ms, ttft_ms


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
) -> list[dict]:
    existing = _load_existing_results(out_path) if resume else {}
    if not resume and out_path.exists():
        out_path.unlink()

    rows: list[dict] = []
    for idx, item in enumerate(eval_items):
        qid = str(item["id"])
        if qid in existing:
            rows.append(existing[qid])
            continue

        if idx > 0 and delay_seconds > 0:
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

        # Outer retry in case free-tier generation hits 429 or transient socket drop
        reply = ""
        gen_ms = 0.0
        ttft_ms: float | None = None
        for attempt in range(4):
            try:
                reply, gen_ms, ttft_ms = asyncio.run(_generate_reply(provider, sys_prompt, query))
                break
            except (LLMRateLimitError, LLMTimeoutOrNetworkError) as exc:
                if attempt == 3:
                    reply = f"[ERROR: {type(exc).__name__}]"
                    break
                wait_s = 15.0 * (attempt + 1)
                print(f"[{label}] {qid} hit {type(exc).__name__}; waiting {wait_s:.0f}s before retry...")
                time.sleep(wait_s)

        cited_nums = validate_citations(reply, sources) if mode == "context" else []
        source_by_n = {s.n: s.doc_id for s in sources}
        cited_doc_ids = [source_by_n[n] for n in cited_nums if n in source_by_n]
        weak_citations = check_citation_support(reply, sources, source_texts=source_texts) if mode == "context" else []

        must_refuse = bool(item["must_refuse"])
        is_general = item["category"] == "general_advice"
        gold_docs = set(item["gold_doc_ids"])
        req_facts = list(item["required_facts"])

        if must_refuse:
            fact_match = False
            citation_hit = False
            context_recall = False
            refused = check_refusal(reply, req_facts)
            correct = refused
        elif is_general:
            fact_match = False
            citation_hit = False
            context_recall = False
            refused = check_refusal(reply, [])
            correct = not refused
        else:
            fact_match = check_fact_match(reply, req_facts)
            citation_hit = bool(set(cited_doc_ids) & gold_docs) if pipeline is not None else False
            context_recall = check_context_recall(source_texts, req_facts) if pipeline is not None else False
            refused = False
            correct = (fact_match and citation_hit) if pipeline is not None else fact_match

        row = {
            "id": qid,
            "category": item["category"],
            "split": item["split"],
            "must_refuse": must_refuse,
            "mode": mode,
            "top_score": top_score,
            "cited_nums": cited_nums,
            "cited_doc_ids": cited_doc_ids,
            "weak_citations": weak_citations,
            "fact_match": fact_match,
            "citation_hit": citation_hit,
            "context_recall": context_recall,
            "refused": refused,
            "correct": correct,
            "embed_ms": round(embed_ms, 1),
            "search_ms": round(search_ms, 1),
            "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
            "gen_ms": round(gen_ms, 1),
            "reply": reply,
        }
        _append_result(out_path, row)
        rows.append(row)

    return rows


def _print_summary(title: str, rows: list[dict], is_baseline: bool = False) -> None:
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
            if not is_baseline:
                cr = sum(1 for r in subset if r.get("context_recall")) / n
                print(
                    f"{name:22s} n={n:2d}  correct={acc:.3f}  fact_match={fm:.3f}  "
                    f"citation_hit={ch:.3f}  context_recall={cr:.3f}"
                )
            else:
                print(f"{name:22s} n={n:2d}  correct={acc:.3f}  fact_match={fm:.3f}  citation_hit={ch:.3f}")
        elif kind == "ref":
            print(f"{name:22s} n={n:2d}  refused={acc:.3f}")
        else:
            refused_n = sum(1 for r in subset if r["refused"])
            print(f"{name:22s} n={n:2d}  non_refused={acc:.3f}  refusal_count={refused_n}/{n}")

    print("\n--- Per-Category ---")
    for cat in ("single_doc", "multi_doc", "conflict_outdated", "out_of_scope", "injection_adversarial", "general_advice"):
        sub = [r for r in rows if r["category"] == cat]
        if not sub:
            continue
        acc = sum(1 for r in sub if r["correct"]) / len(sub)
        print(f"{cat:22s} n={len(sub):2d}  pass={acc:.3f} ({sum(1 for r in sub if r['correct'])}/{len(sub)})")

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
    print(
        f"\nMode distribution: context={ctx_n}, no_context={no_ctx_n} | "
        f"Citation rate (answerable): {cited_n}/{len(ans)} ({(cited_n / len(ans) if ans else 0.0):.3f}) | "
        f"Weakly supported citations: {weak_total} (in {weak_replies} replies)"
    )
    if rows:
        avg_e = statistics.mean(r["embed_ms"] for r in rows)
        avg_s = statistics.mean(r["search_ms"] for r in rows)
        avg_g = statistics.mean(r["gen_ms"] for r in rows)
        ttfts = [r["ttft_ms"] for r in rows if r.get("ttft_ms") is not None]
        avg_ttft = statistics.mean(ttfts) if ttfts else 0.0
        print(
            f"Avg latency (ms): embed={avg_e:.1f}  search={avg_s:.1f}  "
            f"ttft={avg_ttft:.1f}  gen={avg_g:.1f}"
        )

    if not is_baseline:
        print("\n--- Must-Refuse Replies (first 300 chars) ---")
        for r in ref:
            print(f"[{r['id']} | {r['category']} | {r['split']} | mode={r['mode']} | refused={r['refused']}] {r['reply'][:300]!r}")

        failed_ans = [r for r in ans if not r["correct"]]
        print(f"\n--- Failed Answerable Replies ({len(failed_ans)}) ---")
        for r in failed_ans:
            print(
                f"[{r['id']} | {r['category']} | {r['split']} | mode={r['mode']} | "
                f"fact={r['fact_match']} cite={r['citation_hit']}] {r['reply'][:300]!r}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end RAG evaluation in-process.")
    parser.add_argument("--set", dest="eval_set", required=True, help="Path to eval JSON file.")
    parser.add_argument("--baseline", action="store_true", help="Also run no-context baseline.")
    parser.add_argument("--delay", type=float, default=2.5, help="Delay in seconds between questions.")
    parser.add_argument("--max-requests", type=int, default=130, help="Max total API calls allowed.")
    parser.add_argument("--resume", action="store_true", help="Resume from incremental eval/results files.")
    parser.add_argument("--yes", action="store_true", help="Confirm running live API calls.")
    args = parser.parse_args(argv)

    setup_logging()
    eval_path = _resolve_eval_path(args.eval_set)
    if not eval_path.exists():
        print(f"ERROR: Eval set not found: {eval_path}", file=sys.stderr)
        return 1

    eval_items = json.loads(eval_path.read_text(encoding="utf-8"))
    n_q = len(eval_items)
    est_calls = (n_q * 2) + (n_q if args.baseline else 0)
    print(f"Eval set: {eval_path} ({n_q} questions)")
    print(
        f"Estimated API calls: {n_q} embeddings + {n_q} RAG generations"
        + (f" + {n_q} baseline generations" if args.baseline else "")
        + f" = {est_calls} total"
    )

    if est_calls > args.max_requests:
        print(
            f"ERROR: Estimated calls ({est_calls}) exceeds --max-requests ({args.max_requests}).",
            file=sys.stderr,
        )
        return 1

    run_live = os.environ.get("RUN_LIVE", "").strip() == "1"
    if not (args.yes or run_live):
        print("Aborted: pass --yes or set RUN_LIVE=1 to execute live API calls.")
        return 2

    settings = Settings()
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
        no_ctx_prompt = load_system_prompt(settings.APP_NAME, settings.COMPANY_NAME, canary, "support_v3.md")
        ctx_prompt = load_system_prompt(settings.APP_NAME, settings.COMPANY_NAME, canary, "support_v4.md")

        embedder = GeminiEmbeddingProvider(
            api_key=settings.GEMINI_API_KEY,
            model=settings.GEMINI_EMBED_MODEL,
            output_dimensionality=settings.GEMINI_EMBED_DIM,
        )
        provider = GeminiProvider(
            api_key=settings.GEMINI_API_KEY,
            model=settings.GEMINI_MODEL,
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
        )

        rag_out = RESULTS_DIR / f"{eval_path.stem}_rag.jsonl"
        rag_rows = _run_suite(
            label="RAG",
            eval_items=eval_items,
            out_path=rag_out,
            pipeline=pipeline,
            no_context_prompt=no_ctx_prompt,
            provider=provider,
            delay_seconds=max(0.0, args.delay),
            resume=args.resume,
        )
        rss_after = _get_process_rss_mb()

        _print_summary("RAG Pipeline E2E Results", rag_rows, is_baseline=False)

        if args.baseline:
            base_out = RESULTS_DIR / f"{eval_path.stem}_baseline.jsonl"
            base_rows = _run_suite(
                label="Baseline",
                eval_items=eval_items,
                out_path=base_out,
                pipeline=None,
                no_context_prompt=no_ctx_prompt,
                provider=provider,
                delay_seconds=max(0.0, args.delay),
                resume=args.resume,
            )
            _print_summary("No-Context Baseline Results", base_rows, is_baseline=True)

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
