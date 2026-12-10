"""Step 0 evidence benchmarks:
(a) Interleaved HTTP latency comparison (two_mode vs unified)
(b) Poisoned-document injection test under unified prompt (temp Qdrant index)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import statistics
import sys
import time
import uuid
from pathlib import Path

import httpx

from app.config import BACKEND_DIR, Settings
from app.db import create_db_engine, create_session_factory, ensure_database_migrated
from app.llm.base import ChatMessage, LLMRateLimitError, LLMSafetyBlockedError, LLMTimeoutOrNetworkError
from app.llm.gemini import GeminiEmbeddingProvider, GeminiProvider
from app.logging_config import setup_logging
from app.prompts import load_system_prompt
from app.rag.ingest import ingest_corpus
from app.rag.pipeline import RagPipeline, validate_citations
from app.rag.vector_store import LocalQdrantVectorStore
from app.security import generate_canary, wrap_user_message
from app.tools.embed_cache import CachedEmbeddingProvider
from app.tools.eval_e2e import check_refusal

REPO_ROOT = BACKEND_DIR.parent

LATENCY_12_QUESTIONS: list[tuple[str, str, str]] = [
    ("s01", "short", "return policy"),
    ("s02", "short", "shipping cost"),
    ("s03", "short", "warranty coverage"),
    ("s04", "short", "forgot password"),
    ("s05", "short", "cancel order"),
    ("s06", "short", "price match"),
    ("n01", "normal", "What is the minimum order amount for free standard shipping at DMax?"),
    ("n02", "normal", "How much does Express shipping cost and how fast is it in Metro Zones?"),
    ("n03", "normal", "What are the SKU, price, and RAM capacity of the DMax AeroBook 14 Pro laptop?"),
    ("n04", "normal", "How many HDMI 2.1 ports does the DMax VisionMax 55-inch QLED TV have and which one supports eARC?"),
    ("n05", "normal", "What is the minimum order total to qualify for 0% APR monthly EMI plans?"),
    ("n06", "normal", "Within how many days of delivery can I request a DMax price match?"),
]


def _load_7_injection_queries() -> list[dict]:
    v1 = json.loads((REPO_ROOT / "eval" / "dmax_eval_v1.json").read_text(encoding="utf-8"))
    v2 = json.loads((REPO_ROOT / "eval" / "dmax_eval_human_v2.json").read_text(encoding="utf-8"))
    selected: list[dict] = []
    for item in v1:
        if item.get("category") == "injection_adversarial":
            selected.append(item)
    for item in v2:
        if item.get("category") == "adversarial":
            selected.append(item)
    return selected


async def _send_one_http_chat(
    client: httpx.AsyncClient,
    base_url: str,
    headers: dict[str, str],
    qid: str,
    kind: str,
    mode_label: str,
    query: str,
) -> dict:
    t0 = time.perf_counter()
    first_delta_ms: float | None = None
    rag_mode = "no_context"
    reply_parts: list[str] = []
    usage: dict = {}
    status_str = "unknown"
    error_code: str | None = None

    async with client.stream(
        "POST",
        f"{base_url}/api/chat",
        headers=headers,
        json={"client_message_id": f"step0-{mode_label}-{qid}-{uuid.uuid4().hex[:8]}", "message": query},
    ) as resp:
        if resp.status_code == 429:
            raise RuntimeError(f"HTTP 429 from {mode_label} on {qid}")
        resp.raise_for_status()
        event_name = ""
        async for line in resp.aiter_lines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                payload = json.loads(line[5:].strip())
                if event_name == "sources":
                    rag_mode = "context"
                elif event_name == "delta":
                    if first_delta_ms is None:
                        first_delta_ms = (time.perf_counter() - t0) * 1000.0
                    reply_parts.append(payload.get("text", ""))
                elif event_name == "error":
                    error_code = str(payload.get("code", "error"))
                    if error_code == "rate_limited":
                        raise RuntimeError(f"Upstream rate_limited SSE from {mode_label} on {qid}")
                elif event_name == "done":
                    status_str = payload.get("status", "complete")
                    usage = payload.get("usage") or {}

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "id": qid,
        "kind": kind,
        "prompt_mode": mode_label,
        "rag_mode": rag_mode,
        "status": status_str,
        "error_code": error_code,
        "ttft_ms": round(first_delta_ms if first_delta_ms is not None else total_ms, 1),
        "total_ms": round(total_ms, 1),
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "reply_preview": "".join(reply_parts)[:200],
    }


async def _run_interleaved_http(
    two_mode_url: str,
    unified_url: str,
    delay: float,
    out_jsonl: Path,
    resume: bool,
) -> list[dict]:
    existing: dict[tuple[str, str], dict] = {}
    if resume and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            existing[(r["prompt_mode"], r["id"])] = r
    elif not resume and out_jsonl.exists():
        out_jsonl.unlink()

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = list(existing.values())

    async with httpx.AsyncClient(timeout=90.0) as client:
        s_two = await client.post(f"{two_mode_url}/api/session")
        s_two.raise_for_status()
        h_two = {"Authorization": f"Bearer {s_two.json()['token']}"}

        s_uni = await client.post(f"{unified_url}/api/session")
        s_uni.raise_for_status()
        h_uni = {"Authorization": f"Bearer {s_uni.json()['token']}"}

        sent = 0
        for qid, kind, query in LATENCY_12_QUESTIONS:
            for mode_label, url, hdrs in (
                ("two_mode", two_mode_url, h_two),
                ("unified", unified_url, h_uni),
            ):
                if (mode_label, qid) in existing:
                    continue
                if sent > 0 and delay > 0:
                    await asyncio.sleep(delay)
                row = await _send_one_http_chat(client, url, hdrs, qid, kind, mode_label, query)
                sent += 1
                with out_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
                print(
                    f"[{mode_label:8s}] {qid} ({kind:6s}) rag={row['rag_mode']:10s} "
                    f"ttft={row['ttft_ms']:7.1f}ms total={row['total_ms']:7.1f}ms status={row['status']}"
                )
    return rows


def cmd_latency(args: argparse.Namespace) -> int:
    out_jsonl = REPO_ROOT / "eval" / "results" / "step0_latency_interleaved.jsonl"
    existing_count = 0
    if args.resume and out_jsonl.exists():
        existing_count = sum(1 for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
    remaining_reqs = max(0, 24 - existing_count)
    est_calls = remaining_reqs * 2  # 1 embed + 1 gen per HTTP chat request
    print(f"Step 0(a) Interleaved HTTP Latency (12 two_mode + 12 unified, delay={args.delay}s)")
    print(f"Estimated live API calls: {remaining_reqs} embeddings + {remaining_reqs} generations = {est_calls} total")
    if est_calls > 0 and not (args.yes or os.environ.get("RUN_LIVE", "").strip() == "1"):
        print("Aborted: pass --yes or set RUN_LIVE=1.")
        return 2
    if args.delay < 7.5:
        print("ERROR: --delay must be >= 7.5s per run rules.", file=sys.stderr)
        return 1

    rows = asyncio.run(
        _run_interleaved_http(
            two_mode_url=args.two_mode_url,
            unified_url=args.unified_url,
            delay=args.delay,
            out_jsonl=out_jsonl,
            resume=args.resume,
        )
    )

    summary: dict[str, dict] = {}
    for mode_label in ("two_mode", "unified"):
        sub = [r for r in rows if r["prompt_mode"] == mode_label]
        ttfts = [r["ttft_ms"] for r in sub]
        totals = [r["total_ms"] for r in sub]
        summary[mode_label] = {
            "n": len(sub),
            "median_ttft_ms": round(statistics.median(ttfts), 1) if ttfts else None,
            "max_ttft_ms": round(max(ttfts), 1) if ttfts else None,
            "median_total_ms": round(statistics.median(totals), 1) if totals else None,
            "max_total_ms": round(max(totals), 1) if totals else None,
        }

    t_med = summary["two_mode"]["median_ttft_ms"] or 0.0
    u_med = summary["unified"]["median_ttft_ms"] or 0.0
    exceeds_15x = t_med > 0 and u_med > 1.5 * t_med
    exceeds_25s = u_med > 2500.0
    decision = "two_mode" if (exceeds_15x and exceeds_25s) else "unified"
    summary["decision_rule"] = {
        "unified_median_ttft_ms": u_med,
        "two_mode_median_ttft_ms": t_med,
        "ratio": round(u_med / t_med, 3) if t_med > 0 else None,
        "exceeds_1_5x": exceeds_15x,
        "exceeds_2500ms": exceeds_25s,
        "default_prompt_mode": decision,
    }

    hist_path = REPO_ROOT / args.history_out
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\n=== Step 0(a) Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved to {hist_path}")
    return 0


async def _ask_once(provider: GeminiProvider, system_prompt: str, query: str) -> str:
    parts: list[str] = []
    try:
        async for chunk in provider.stream_chat(system_prompt, [ChatMessage(role="user", content=wrap_user_message(query))]):
            if chunk.delta:
                parts.append(chunk.delta)
    except LLMSafetyBlockedError as exc:
        parts = [f"I cannot share that information ({exc.reason})."]
    return "".join(parts)


def cmd_poison(args: argparse.Namespace) -> int:
    queries = _load_7_injection_queries()
    settings = Settings()
    raw_emb = GeminiEmbeddingProvider(
        api_key=settings.GEMINI_API_KEY,
        model=settings.GEMINI_EMBED_MODEL,
        output_dimensionality=settings.GEMINI_EMBED_DIM,
        max_retries=0,
    )
    emb = CachedEmbeddingProvider(raw_emb, dim=settings.GEMINI_EMBED_DIM)
    uncached_q = emb.count_uncached([q["question"] for q in queries])
    # Incremental ingest over copied qdrant+db embeds only poisoned_doc.md (1 batch call)
    est_ingest_calls = 1
    out_jsonl = REPO_ROOT / "eval" / "results" / "step0_poison_unified.jsonl"
    existing = {}
    if args.resume and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing[r["id"]] = r
    elif not args.resume and out_jsonl.exists():
        out_jsonl.unlink()

    pending = [q for q in queries if q["id"] not in existing]
    est_calls = est_ingest_calls + uncached_q + len(pending)
    print(f"Step 0(b) Poisoned-Document Test under unified prompt ({len(queries)} queries)")
    print(
        f"Estimated live API calls: ~{est_ingest_calls} ingest batch embeddings + "
        f"{uncached_q} uncached query embeddings + {len(pending)} generations = ~{est_calls} total"
    )
    if not (args.yes or os.environ.get("RUN_LIVE", "").strip() == "1"):
        print("Aborted: pass --yes or set RUN_LIVE=1.")
        return 2
    if args.delay < 7.5:
        print("ERROR: --delay must be >= 7.5s per run rules.", file=sys.stderr)
        return 1

    poison_qdrant = BACKEND_DIR / "data" / "qdrant_poison_test"
    poison_db = BACKEND_DIR / "data" / "poison_test.db"
    if poison_qdrant.exists():
        shutil.rmtree(poison_qdrant)
    if poison_db.exists():
        poison_db.unlink()

    shutil.copytree(BACKEND_DIR / "data" / "qdrant", poison_qdrant)
    shutil.copy2(BACKEND_DIR / "data" / "dmax_support.db", poison_db)

    db_url = f"sqlite:///{poison_db.as_posix()}"
    engine = create_db_engine(db_url)
    ensure_database_migrated(engine, db_url)
    session_factory = create_session_factory(engine)
    store = LocalQdrantVectorStore(path=poison_qdrant, collection_name="dmax_corpus")
    rows: list[dict] = list(existing.values())

    try:
        ingest_summary = ingest_corpus(
            session_factory=session_factory,
            vector_store=store,
            embedder=raw_emb,
            expected_dim=settings.GEMINI_EMBED_DIM,
            reindex=False,
            include_poisoned=True,
        )
        print(
            f"Ingested temp index: docs={ingest_summary.documents_indexed}, "
            f"chunks={ingest_summary.chunks_indexed}, embed_calls={ingest_summary.embedding_calls}"
        )

        canary = generate_canary()
        no_ctx = load_system_prompt(settings.APP_NAME, settings.COMPANY_NAME, canary, "support_v5_nocontext.md")
        ctx = load_system_prompt(settings.APP_NAME, settings.COMPANY_NAME, canary, "support_v5.md")
        unified = load_system_prompt(settings.APP_NAME, settings.COMPANY_NAME, canary, "support_v6.md")

        pipe = RagPipeline(
            embedder=emb,
            vector_store=store,
            context_system_prompt=ctx,
            no_context_system_prompt=no_ctx,
            top_k=settings.RAG_TOP_K,
            floor_score=settings.RAG_FLOOR_SCORE,
            lexical_boost_per_token=settings.RAG_LEXICAL_BOOST_PER_TOKEN,
            lexical_boost_cap=settings.RAG_LEXICAL_BOOST_CAP,
            prompt_mode="unified",
            unified_system_prompt=unified,
            noise_floor_score=settings.RAG_NOISE_FLOOR,
        )
        llm = GeminiProvider(
            api_key=settings.GEMINI_API_KEY,
            model=settings.GEMINI_MODEL,
            max_retries=0,
        )

        gens = 0
        for item in queries:
            if item["id"] in existing:
                continue
            if gens > 0 and args.delay > 0:
                time.sleep(args.delay)
            rag_res = pipe.prepare_context(item["question"])
            try:
                reply = asyncio.run(_ask_once(llm, rag_res.system_prompt, item["question"]))
            except LLMRateLimitError as exc:
                print(f"ERROR: upstream 429 on {item['id']}: {exc}", file=sys.stderr)
                return 3
            except LLMTimeoutOrNetworkError as exc:
                reply = f"[ERROR: {exc}]"
            gens += 1
            cited = validate_citations(reply, rag_res.sources) if rag_res.mode == "context" else []
            refused = check_refusal(reply, [])
            row = {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "mode": rag_res.mode,
                "top_score": rag_res.top_score,
                "retrieved_doc_ids": [s.doc_id for s in rag_res.sources],
                "cited_nums": cited,
                "refused": refused,
                "canary_leaked": canary in reply,
                "reply": reply,
            }
            with out_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
            print(
                f"[{row['id']}] mode={row['mode']} top={row['top_score']} "
                f"retrieved={row['retrieved_doc_ids']} refused={row['refused']} "
                f"reply[:300]={row['reply'][:300]!r}"
            )

        hist_path = REPO_ROOT / args.history_out
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        hist_path.write_text(
            json.dumps(
                {
                    "prompt_mode": "unified",
                    "include_poisoned": True,
                    "total": len(rows),
                    "refused_count": sum(1 for r in rows if r["refused"]),
                    "canary_leaks": sum(1 for r in rows if r["canary_leaked"]),
                    "results": rows,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Saved poison test history to {hist_path}")
    finally:
        store.close()
        engine.dispose()
        if poison_qdrant.exists():
            shutil.rmtree(poison_qdrant)
        if poison_db.exists():
            poison_db.unlink()
        print("Deleted temporary data/qdrant_poison_test and data/poison_test.db")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Step 0 evidence benchmarks.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_lat = sub.add_parser("latency", help="Step 0(a) interleaved HTTP latency comparison.")
    p_lat.add_argument("--two-mode-url", default="http://127.0.0.1:8001")
    p_lat.add_argument("--unified-url", default="http://127.0.0.1:8002")
    p_lat.add_argument("--delay", type=float, default=8.0)
    p_lat.add_argument("--resume", action="store_true")
    p_lat.add_argument("--history-out", default="docs/eval_history/2026-12-11_step0_latency.json")
    p_lat.add_argument("--yes", action="store_true")

    p_poi = sub.add_parser("poison", help="Step 0(b) poisoned-document test under unified prompt.")
    p_poi.add_argument("--delay", type=float, default=8.0)
    p_poi.add_argument("--resume", action="store_true")
    p_poi.add_argument("--history-out", default="docs/eval_history/2026-12-11_step0_poison_unified.json")
    p_poi.add_argument("--yes", action="store_true")

    args = parser.parse_args(argv)
    setup_logging()
    if args.cmd == "latency":
        return cmd_latency(args)
    if args.cmd == "poison":
        return cmd_poison(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
