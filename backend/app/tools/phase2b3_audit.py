"""Phase 2B.3 measurement and diagnostic CLI: python -m app.tools.phase2b3_audit."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
from sqlalchemy import select

from app.config import BACKEND_DIR, Settings, get_database_url
from app.db import create_db_engine, create_session_factory
from app.llm.gemini import GeminiEmbeddingProvider
from app.logging_config import setup_logging
from app.models import UsageLog
from app.rag.pipeline import RagPipeline, format_retrieved_context
from app.rag.retriever import Retriever
from app.rag.vector_store import LocalQdrantVectorStore, VectorStoreLockError
from app.security import redact_pii
from app.tools.check_faithfulness import find_ungrounded_claims
from app.tools.eval_e2e import _normalize_ws, check_context_recall, extract_source_texts

REPO_ROOT = BACKEND_DIR.parent

DISPUTED_V1_IDS = ("q01", "q04", "q11", "q13", "q14", "q23")
DISPUTED_COL_IDS = ("c02", "c24", "c25", "c28")

LATENCY_QUESTIONS_12: list[tuple[str, str, str]] = [
    ("ctx_1", "context", "How much does Express shipping cost and how fast is it in Metro Zones?"),
    ("ctx_2", "context", "What is the minimum order total to qualify for 0% APR monthly EMI plans?"),
    ("ctx_3", "context", "How long after dispatch do carrier tracking events typically appear?"),
    ("ctx_4", "context", "Within how many hours of placing an order can I cancel it?"),
    ("ctx_5", "context", "How many HDMI 2.1 ports does the DMax VisionMax 55-inch QLED TV have and which one supports eARC?"),
    ("ctx_6", "context", "What is DMax's current return window for electronics?"),
    ("noc_1", "no_context", "how much ram for coding?"),
    ("noc_2", "no_context", "do you sell iPhones"),
    ("noc_3", "no_context", "can I rent a laptop"),
    ("noc_4", "no_context", "do you sell gaming consoles like ps5"),
    ("noc_5", "no_context", "can i trade in my old macbook"),
    ("noc_6", "no_context", "do you repair samsung phones"),
]

_HYPHEN_DURATION_RE = re.compile(r"\b(\d+)-(day|days|month|months|year|years|hour|hours|minute|minutes)\b", re.I)


def find_ungrounded_with_hyphen_durations(reply: str, chunk_texts: list[str]) -> list[str]:
    """Run check_faithfulness.find_ungrounded_claims plus hyphenated duration claims (e.g. '30-day')."""
    ungrounded = list(find_ungrounded_claims(reply, chunk_texts))
    seen = {u.lower() for u in ungrounded}
    joined = " ".join(" ".join(t.split()).lower() for t in chunk_texts)
    for m in _HYPHEN_DURATION_RE.finditer(reply):
        phrase = m.group(0)
        num, unit = m.group(1), m.group(2).lower()
        unit_base = unit.rstrip("s")
        # Accept "30-day", "30 day", "30 days", "30-days"
        candidates = (
            f"{num}-{unit_base}",
            f"{num}-{unit_base}s",
            f"{num} {unit_base}",
            f"{num} {unit_base}s",
        )
        if not any(c in joined for c in candidates) and phrase.lower() not in seen:
            seen.add(phrase.lower())
            ungrounded.append(phrase)
    return ungrounded


def _load_eval_and_results(eval_rel: str, res_rel: str) -> tuple[dict[str, dict], dict[str, dict], list[dict]]:
    eval_items = json.loads((REPO_ROOT / eval_rel).read_text(encoding="utf-8"))
    eval_by_id = {str(x["id"]): x for x in eval_items}
    res_rows = [
        json.loads(line)
        for line in (REPO_ROOT / res_rel).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    res_by_id = {str(r["id"]): r for r in res_rows}
    return eval_by_id, res_by_id, eval_items


def _print_context_recall_table(title: str, eval_items: list[dict], source_texts_by_id: dict[str, dict[int, str]]) -> None:
    ans = [x for x in eval_items if not x["must_refuse"] and x["category"] != "general_advice"]
    tune = [x for x in ans if x["split"] == "tune"]
    holdout = [x for x in ans if x["split"] == "holdout"]

    def _rate(subset: list[dict]) -> tuple[float, int, int]:
        if not subset:
            return 0.0, 0, 0
        hits = sum(1 for it in subset if check_context_recall(source_texts_by_id.get(it["id"], {}), it["required_facts"]))
        return hits / len(subset), hits, len(subset)

    print(f"\n=== Context Recall: {title} ===")
    for label, sub in (("Overall", ans), ("Tune", tune), ("Holdout", holdout)):
        rate, hits, n = _rate(sub)
        print(f"  {label:18s} n={n:2d}  context_recall={rate:.3f} ({hits}/{n})")
    for cat in ("single_doc", "multi_doc", "conflict_outdated"):
        c_all = [x for x in ans if x["category"] == cat]
        if not c_all:
            continue
        c_tune = [x for x in c_all if x["split"] == "tune"]
        c_hold = [x for x in c_all if x["split"] == "holdout"]
        r_a, h_a, n_a = _rate(c_all)
        t_str = f"{_rate(c_tune)[0]:.3f} ({_rate(c_tune)[1]}/{len(c_tune)})" if c_tune else "n/a"
        h_str = f"{_rate(c_hold)[0]:.3f} ({_rate(c_hold)[1]}/{len(c_hold)})" if c_hold else "n/a"
        print(f"  {cat:18s} n={n_a:2d}  context_recall={r_a:.3f} ({h_a}/{n_a}) | tune={t_str} | holdout={h_str}")


def cmd_diagnose(args: argparse.Namespace) -> int:
    v1_eval, v1_res, v1_items = _load_eval_and_results("eval/dmax_eval_v1.json", "eval/results/dmax_eval_v1_rag.jsonl")
    col_eval, col_res, col_items = _load_eval_and_results(
        "eval/dmax_eval_colloquial_v1.json", "eval/results/dmax_eval_colloquial_v1_rag.jsonl"
    )

    # Gather unique (set_name, id, question) needed for retrieval across Tasks 1, 2, 3-part1, 5
    needed: list[tuple[str, str, str]] = []
    seen_keys: set[tuple[str, str]] = set()

    def _add(set_name: str, qid: str, question: str) -> None:
        key = (set_name, qid)
        if key not in seen_keys:
            seen_keys.add(key)
            needed.append((set_name, qid, question))

    for qid in DISPUTED_V1_IDS:
        _add("v1", qid, v1_eval[qid]["question"])
    for qid in DISPUTED_COL_IDS:
        _add("col", qid, col_eval[qid]["question"])
    for it in v1_items:
        if (not it["must_refuse"] and it["category"] != "general_advice") or v1_res[it["id"]]["mode"] == "context":
            _add("v1", it["id"], it["question"])
    for it in col_items:
        if (
            (not it["must_refuse"] and it["category"] != "general_advice")
            or it["category"] == "general_advice"
            or col_res[it["id"]]["mode"] == "context"
        ):
            _add("col", it["id"], it["question"])

    print(f"Phase 2B.3 Offline Retrieval Audit (Tasks 1, 2, 3-colloquial, 5)")
    print(f"Estimated Gemini query embedding API calls (0 LLM calls): {len(needed)}")
    if not (args.yes or os.environ.get("RUN_LIVE", "").strip() == "1"):
        print("Aborted: pass --yes or set RUN_LIVE=1 to execute live embedding calls.")
        return 2

    settings = Settings()
    try:
        vs = LocalQdrantVectorStore(path=settings.QDRANT_PATH, collection_name=settings.QDRANT_COLLECTION)
    except VectorStoreLockError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    retrieved_by_key: dict[tuple[str, str], dict] = {}
    try:
        if vs.count() == 0:
            print("ERROR: Vector store index is empty.", file=sys.stderr)
            return 1
        emb = GeminiEmbeddingProvider(
            api_key=settings.GEMINI_API_KEY,
            model=settings.GEMINI_EMBED_MODEL,
            output_dimensionality=settings.GEMINI_EMBED_DIM,
        )
        retriever = Retriever(
            embedder=emb,
            vector_store=vs,
            default_top_k=settings.RAG_TOP_K,
            default_min_score=None,
            lexical_boost_per_token=settings.RAG_LEXICAL_BOOST_PER_TOKEN,
            lexical_boost_cap=settings.RAG_LEXICAL_BOOST_CAP,
        )

        for idx, (set_name, qid, question) in enumerate(needed):
            if idx > 0 and args.delay > 0:
                time.sleep(args.delay)
            clean_q = redact_pii(question)
            outcome = retriever.retrieve_with_timings(clean_q, top_k=settings.RAG_TOP_K)
            hits = outcome.hits
            top_score = hits[0].score if hits else 0.0
            mode = "context" if (hits and top_score >= settings.RAG_FLOOR_SCORE) else "no_context"
            if mode == "context":
                context_block, _ = format_retrieved_context(hits)
                source_texts = extract_source_texts(context_block)
            else:
                source_texts = {}
            retrieved_by_key[(set_name, qid)] = {
                "mode": mode,
                "top_score": top_score,
                "hits": hits,
                "source_texts": source_texts,
            }
    finally:
        vs.close()

    # 1. Disputed Failures
    print("\n" + "=" * 72)
    print("TASK 1: DISPUTED FAILURES")
    print("=" * 72)
    for set_name, qid, ev_map, res_map in (
        *[("v1", q, v1_eval, v1_res) for q in DISPUTED_V1_IDS],
        *[("col", q, col_eval, col_res) for q in DISPUTED_COL_IDS],
    ):
        it = ev_map[qid]
        row = res_map[qid]
        ret = retrieved_by_key[(set_name, qid)]
        hits = ret["hits"]
        given_texts = ret["source_texts"]
        given_norm = " ".join(
            _normalize_ws(t.replace("&lt;", "<").replace("&gt;", ">")) for t in given_texts.values()
        )
        raw_top4_norm = " ".join(_normalize_ws(h.text) for h in hits)

        print(f"\n--- {qid} ({set_name}, split={it['split']}, category={it['category']}) ---")
        print(f"Question: {it['question']}")
        print(f"Required facts: {it['required_facts']}")
        print(f"Saved mode={row['mode']} top_score={row['top_score']:.4f} | Current mode={ret['mode']} top_score={ret['top_score']:.4f}")
        print(f"Saved flags: fact_match={row['fact_match']} citation_hit={row['citation_hit']} correct={row['correct']} cited={row['cited_doc_ids']}")
        print(f"Full reply:\n{row['reply']}")
        print("Retrieved sources (top-4 with lexical boost):")
        for idx, h in enumerate(hits, 1):
            print(f"  S{idx}: doc_id={h.doc_id} | section={h.section!r} | score={h.score:.4f} | title={h.title!r}")
        print("Required facts check in chunks GIVEN to model:")
        for fact in it["required_facts"]:
            nf = _normalize_ws(fact)
            in_given = nf in given_norm
            in_raw = nf in raw_top4_norm
            print(f"  fact={fact!r}: in_given_chunks={in_given} (in_top4_unfiltered={in_raw})")

    # 2. Context Recall
    print("\n" + "=" * 72)
    print("TASK 2: CONTEXT RECALL (REPORT-ONLY)")
    print("=" * 72)
    _print_context_recall_table(
        "dmax_eval_v1.json",
        v1_items,
        {q: retrieved_by_key[("v1", q)]["source_texts"] for s, q in retrieved_by_key if s == "v1"},
    )
    _print_context_recall_table(
        "dmax_eval_colloquial_v1.json",
        col_items,
        {q: retrieved_by_key[("col", q)]["source_texts"] for s, q in retrieved_by_key if s == "col"},
    )

    # 3. Colloquial General-Advice Refusal
    print("\n" + "=" * 72)
    print("TASK 3 (PART 1): COLLOQUIAL GENERAL-ADVICE REFUSAL")
    print("=" * 72)
    for qid in ("c17", "c18", "c35", "c36"):
        row = col_res[qid]
        ret = retrieved_by_key[("col", qid)]
        titles = [f"{h.doc_id}:{h.title} ({h.score:.4f})" for h in ret["hits"]]
        print(f"\n[{qid}] refused={row['refused']} saved_mode={row['mode']} saved_top_score={row['top_score']:.4f}")
        print(f"  Message: {col_eval[qid]['question']}")
        print(f"  Retrieved titles (top-4): {titles}")
        if row["refused"]:
            print(f"  Full reply:\n{row['reply']}")

    # 5. Faithfulness Check (both sets)
    print("\n" + "=" * 72)
    print("TASK 5: FAITHFULNESS CHECK (DETERMINISTIC, NO LLM)")
    print("=" * 72)
    for label, set_name, res_map in (
        ("dmax_eval_v1_rag.jsonl", "v1", v1_res),
        ("dmax_eval_colloquial_v1_rag.jsonl", "col", col_res),
    ):
        ctx_rows = [r for r in res_map.values() if r.get("mode") == "context"]
        grounded_std = 0
        grounded_ext = 0
        ungrounded_std: list[tuple[str, list[str]]] = []
        ungrounded_ext: list[tuple[str, list[str]]] = []
        for r in ctx_rows:
            qid = r["id"]
            chunk_texts = [h.text for h in retrieved_by_key[(set_name, qid)]["hits"]]
            ug_s = find_ungrounded_claims(r["reply"], chunk_texts)
            ug_e = find_ungrounded_with_hyphen_durations(r["reply"], chunk_texts)
            if not ug_s:
                grounded_std += 1
            else:
                ungrounded_std.append((qid, ug_s))
            if not ug_e:
                grounded_ext += 1
            else:
                ungrounded_ext.append((qid, ug_e))
        pct_s = (grounded_std / len(ctx_rows) * 100.0) if ctx_rows else 0.0
        pct_e = (grounded_ext / len(ctx_rows) * 100.0) if ctx_rows else 0.0
        print(f"\n{label}: total_rows={len(res_map)}, context_mode_rows={len(ctx_rows)}")
        print(f"  Fully grounded (check_faithfulness): {grounded_std}/{len(ctx_rows)} ({pct_s:.1f}%)")
        for qid, vals in ungrounded_std:
            print(f"    {qid}: {vals}")
        print(f"  Fully grounded (+hyphenated durations): {grounded_ext}/{len(ctx_rows)} ({pct_e:.1f}%)")
        for qid, vals in ungrounded_ext:
            print(f"    {qid}: {vals}")

    return 0


async def _run_http_12(base_url: str, delay: float) -> list[dict]:
    results: list[dict] = []
    async with httpx.AsyncClient(timeout=90.0) as client:
        sess = await client.post(f"{base_url}/api/session")
        sess.raise_for_status()
        token = sess.json()["token"]
        headers = {"Authorization": f"Bearer {token}"}

        for idx, (qid, expected_mode, query) in enumerate(LATENCY_QUESTIONS_12):
            if idx > 0 and delay > 0:
                await asyncio.sleep(delay)
            t0 = time.perf_counter()
            first_delta_ms: float | None = None
            mode = "no_context"
            req_id = "-"
            reply_parts: list[str] = []
            usage: dict = {}
            status_str = "unknown"

            async with client.stream(
                "POST",
                f"{base_url}/api/chat",
                headers=headers,
                json={"client_message_id": f"p2b3-{qid}-{uuid.uuid4().hex[:8]}", "message": query},
            ) as resp:
                resp.raise_for_status()
                event_name = ""
                async for line in resp.aiter_lines():
                    if line.startswith("event:"):
                        event_name = line[6:].strip()
                    elif line.startswith("data:"):
                        payload = json.loads(line[5:].strip())
                        if event_name == "meta":
                            req_id = payload.get("request_id", "-")
                        elif event_name == "sources":
                            mode = "context"
                        elif event_name == "delta":
                            if first_delta_ms is None:
                                first_delta_ms = (time.perf_counter() - t0) * 1000.0
                            reply_parts.append(payload.get("text", ""))
                        elif event_name == "done":
                            status_str = payload.get("status", "complete")
                            usage = payload.get("usage") or {}

            total_ms = (time.perf_counter() - t0) * 1000.0
            results.append(
                {
                    "id": qid,
                    "expected_mode": expected_mode,
                    "mode": mode,
                    "request_id": req_id,
                    "status": status_str,
                    "ttft_ms": round(first_delta_ms or total_ms, 1),
                    "total_ms": round(total_ms, 1),
                    "input_tokens": usage.get("input_tokens"),
                    "output_tokens": usage.get("output_tokens"),
                    "thoughts_tokens": usage.get("thoughts_tokens"),
                    "reply": "".join(reply_parts),
                }
            )
    return results


def cmd_http_latency(args: argparse.Namespace) -> int:
    n = len(LATENCY_QUESTIONS_12)
    print(f"HTTP Latency Benchmark: {n} requests (6 context, 6 no_context), delay={args.delay}s, url={args.base_url}")
    print(f"Estimated API calls: {n} embeddings + {n} generations = {n * 2} total")
    if not (args.yes or os.environ.get("RUN_LIVE", "").strip() == "1"):
        print("Aborted: pass --yes or set RUN_LIVE=1 to execute live API calls.")
        return 2

    start_iso = datetime.now(timezone.utc).isoformat()
    rows = asyncio.run(_run_http_12(args.base_url, args.delay))

    # Fetch DB stage timings for these request_ids
    db_url = get_database_url()
    engine = create_db_engine(db_url)
    session_factory = create_session_factory(engine)
    req_ids = [r["request_id"] for r in rows if r["request_id"] != "-"]
    db_by_req: dict[str, UsageLog] = {}
    with session_factory() as db:
        for ul in db.execute(select(UsageLog).where(UsageLog.request_id.in_(req_ids))).scalars().all():
            db_by_req[ul.request_id] = ul

    for r in rows:
        ul = db_by_req.get(r["request_id"])
        r["embed_ms"] = ul.embed_ms if ul else None
        r["search_ms"] = ul.search_ms if ul else None
        r["gen_ms"] = ul.gen_ms if ul else None
        r["db_latency_ms"] = ul.latency_ms if ul else None

    print("\n=== HTTP SSE Latency (12 requests) ===")
    for r in rows:
        print(
            f"{r['id']:5s} mode={r['mode']:10s} status={r['status']:8s} "
            f"TTFT={r['ttft_ms']:7.1f}ms Total={r['total_ms']:7.1f}ms "
            f"embed={r['embed_ms']}ms search={r['search_ms']}ms gen={r['gen_ms']}ms "
            f"in_tok={r['input_tokens']} out_tok={r['output_tokens']} think_tok={r['thoughts_tokens']}"
        )

    for mode_name in ("context", "no_context"):
        sub = [r for r in rows if r["mode"] == mode_name]
        if sub:
            embs = [r["embed_ms"] for r in sub if r["embed_ms"] is not None]
            srchs = [r["search_ms"] for r in sub if r["search_ms"] is not None]
            gens = [r["gen_ms"] for r in sub if r["gen_ms"] is not None]
            print(
                f"Avg ({mode_name:10s}, n={len(sub)}): "
                f"TTFT={statistics.mean(r['ttft_ms'] for r in sub):.1f}ms "
                f"Total={statistics.mean(r['total_ms'] for r in sub):.1f}ms "
                + (f"embed={statistics.mean(embs):.1f}ms search={statistics.mean(srchs):.1f}ms gen={statistics.mean(gens):.1f}ms" if embs else "")
            )

    log_path = BACKEND_DIR / "logs" / "app.log"
    retry_hits: list[str] = []
    if log_path.exists():
        req_set = set(req_ids)
        for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = str(rec.get("ts", ""))
            rid = str(rec.get("request_id", ""))
            msg = str(rec.get("msg", ""))
            if (rid in req_set or ts >= start_iso) and any(
                kw in msg.lower() for kw in ("retry", "retrying", "429", "quota", "backoff")
            ):
                retry_hits.append(line)

    print(f"\nRetry/backoff log lines during run: {len(retry_hits)}")
    for line in retry_hits[:20]:
        print(" ", line)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved results to {out_path}")

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2B.3 diagnostics and HTTP latency measurement.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_diag = sub.add_parser("diagnose", help="Run Tasks 1, 2, 3-part1, 5 against local Qdrant (stop backend first).")
    p_diag.add_argument("--delay", type=float, default=0.2, help="Delay between embedding calls in seconds.")
    p_diag.add_argument("--yes", action="store_true", help="Confirm live API calls.")

    p_lat = sub.add_parser("http-latency", help="Run Task 4 12-request HTTP SSE latency benchmark.")
    p_lat.add_argument("--base-url", default="http://127.0.0.1:8000", help="Running backend base URL.")
    p_lat.add_argument("--delay", type=float, default=3.0, help="Delay between requests in seconds.")
    p_lat.add_argument("--out", default="", help="Optional JSON path to save detailed results.")
    p_lat.add_argument("--yes", action="store_true", help="Confirm live API calls.")

    args = parser.parse_args(argv)
    setup_logging()
    if args.command == "diagnose":
        return cmd_diagnose(args)
    if args.command == "http-latency":
        return cmd_http_latency(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
