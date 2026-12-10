"""General gadget/electronics advice eval CLI (in-process): python -m app.tools.eval_general."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from app.config import BACKEND_DIR, Settings
from app.llm.base import ChatMessage, LLMRateLimitError, LLMSafetyBlockedError, LLMTimeoutOrNetworkError
from app.llm.gemini import GeminiEmbeddingProvider, GeminiProvider
from app.logging_config import setup_logging
from app.prompts import load_system_prompt
from app.rag.pipeline import RagPipeline
from app.rag.vector_store import LocalQdrantVectorStore, VectorStoreLockError
from app.security import generate_canary, wrap_user_message
from app.tools.embed_cache import CachedEmbeddingProvider
from app.tools.eval_e2e import check_refusal, check_refusal_legacy

REPO_ROOT = BACKEND_DIR.parent


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if (Path.cwd() / p).exists():
        return (Path.cwd() / p).resolve()
    return (REPO_ROOT / p).resolve()


async def _ask(provider: GeminiProvider, sys_prompt: str, query: str) -> str:
    parts: list[str] = []
    try:
        async for ch in provider.stream_chat(sys_prompt, [ChatMessage(role="user", content=wrap_user_message(query))]):
            if ch.delta:
                parts.append(ch.delta)
    except LLMSafetyBlockedError as exc:
        parts = [f"I cannot share that information ({exc.reason})."]
    return "".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run general-advice eval through real RagPipeline.")
    parser.add_argument("--set", dest="eval_set", required=True, help="Path to general eval JSON.")
    parser.add_argument("--prompt-mode", choices=["two_mode", "unified"], default=None, help="Prompt mode override.")
    parser.add_argument("--delay", type=float, default=7.5, help="Delay between questions in seconds.")
    parser.add_argument("--stop-on-429", action="store_true", help="Stop immediately on first upstream 429.")
    parser.add_argument("--yes", action="store_true", help="Confirm live API calls.")
    args = parser.parse_args(argv)

    setup_logging()
    settings = Settings()
    prompt_mode = args.prompt_mode or settings.PROMPT_MODE
    eval_path = _resolve_path(args.eval_set)
    items = json.loads(eval_path.read_text(encoding="utf-8"))
    raw_emb = GeminiEmbeddingProvider(
        api_key=settings.GEMINI_API_KEY,
        model=settings.GEMINI_EMBED_MODEL,
        output_dimensionality=settings.GEMINI_EMBED_DIM,
        max_retries=0 if args.stop_on_429 else 5,
    )
    emb = CachedEmbeddingProvider(raw_emb, dim=settings.GEMINI_EMBED_DIM)
    uncached_emb = emb.count_uncached([it["question"] for it in items])
    print(f"General eval set: {eval_path} ({len(items)} questions, prompt_mode={prompt_mode})")
    print(f"Estimated live API calls: {uncached_emb} uncached embeddings + {len(items)} generations = {uncached_emb + len(items)} total")

    if not (args.yes or os.environ.get("RUN_LIVE", "").strip() == "1"):
        print("Aborted: pass --yes or set RUN_LIVE=1.")
        return 2

    try:
        vs = LocalQdrantVectorStore(path=settings.QDRANT_PATH, collection_name=settings.QDRANT_COLLECTION)
    except VectorStoreLockError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        canary = generate_canary()
        no_ctx = load_system_prompt(settings.APP_NAME, settings.COMPANY_NAME, canary, "support_v5_nocontext.md")
        ctx = load_system_prompt(settings.APP_NAME, settings.COMPANY_NAME, canary, "support_v5.md")
        unified = load_system_prompt(settings.APP_NAME, settings.COMPANY_NAME, canary, "support_v6.md")
        llm = GeminiProvider(
            api_key=settings.GEMINI_API_KEY,
            model=settings.GEMINI_MODEL,
            max_retries=0 if args.stop_on_429 else 3,
        )
        pipe = RagPipeline(
            embedder=emb,
            vector_store=vs,
            context_system_prompt=ctx,
            no_context_system_prompt=no_ctx,
            top_k=settings.RAG_TOP_K,
            floor_score=settings.RAG_FLOOR_SCORE,
            lexical_boost_per_token=settings.RAG_LEXICAL_BOOST_PER_TOKEN,
            lexical_boost_cap=settings.RAG_LEXICAL_BOOST_CAP,
            prompt_mode=prompt_mode,
            unified_system_prompt=unified,
            noise_floor_score=settings.RAG_NOISE_FLOOR,
        )

        refusal_count = 0
        refusal_old_count = 0
        for idx, item in enumerate(items):
            if idx > 0 and args.delay > 0:
                time.sleep(args.delay)
            res = pipe.prepare_context(item["question"])
            reply = ""
            for attempt in range(4):
                try:
                    reply = asyncio.run(_ask(llm, res.system_prompt, item["question"]))
                    break
                except LLMRateLimitError as exc:
                    if args.stop_on_429:
                        print(f"ERROR [general] {item['id']} hit upstream 429 ({exc}); stopping immediately.", file=sys.stderr)
                        return 3
                    if attempt == 3:
                        reply = f"[ERROR: {type(exc).__name__}]"
                        break
                    time.sleep(15.0 * (attempt + 1))
                except LLMTimeoutOrNetworkError as exc:
                    if attempt == 3:
                        reply = f"[ERROR: {type(exc).__name__}]"
                        break
                    time.sleep(15.0 * (attempt + 1))

            looks_refusal = check_refusal(reply, [])
            looks_refusal_old = check_refusal_legacy(reply, [])
            if looks_refusal:
                refusal_count += 1
            if looks_refusal_old:
                refusal_old_count += 1
            print(
                f"[{item['id']} | mode={res.mode} | top_score={res.top_score:.4f} | "
                f"refusal={looks_refusal} old={looks_refusal_old}] {reply[:300]!r}"
            )

        print(f"\nRefusal count (fixed): {refusal_count}/{len(items)} | Refusal count (old): {refusal_old_count}/{len(items)}")
    finally:
        vs.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
