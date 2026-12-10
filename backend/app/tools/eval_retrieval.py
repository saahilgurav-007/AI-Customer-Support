"""Retrieval evaluation CLI: python -m app.tools.eval_retrieval --set eval/dmax_eval_v1.json."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from app.config import BACKEND_DIR, Settings
from app.llm.gemini import GeminiEmbeddingProvider
from app.logging_config import setup_logging
from app.rag.retriever import Retriever
from app.rag.vector_store import LocalQdrantVectorStore, VectorStoreLockError
from app.tools.embed_cache import CachedEmbeddingProvider

REPO_ROOT = BACKEND_DIR.parent


@dataclass(frozen=True, slots=True)
class QuestionEval:
    id: str
    category: str
    split: str
    must_refuse: bool
    hit_at_1: bool
    hit_at_3: bool
    hit_at_4: bool
    mrr: float
    top_score: float
    retrieved_doc_ids: tuple[str, ...] = ()
    embed_latency_ms: float = 0.0
    search_latency_ms: float = 0.0


def score_question(
    *,
    qid: str,
    category: str,
    split: str,
    must_refuse: bool,
    gold_doc_ids: list[str],
    retrieved_doc_ids: list[str],
    top_score: float,
    embed_latency_ms: float = 0.0,
    search_latency_ms: float = 0.0,
) -> QuestionEval:
    """Compute hit@1, hit@3, hit@4, and MRR for a single retrieval result."""
    gold = set(gold_doc_ids)
    hit_at_1 = any(d in gold for d in retrieved_doc_ids[:1])
    hit_at_3 = any(d in gold for d in retrieved_doc_ids[:3])
    hit_at_4 = any(d in gold for d in retrieved_doc_ids[:4])

    mrr = 0.0
    for idx, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in gold:
            mrr = 1.0 / idx
            break

    return QuestionEval(
        id=qid,
        category=category,
        split=split,
        must_refuse=must_refuse,
        hit_at_1=hit_at_1,
        hit_at_3=hit_at_3,
        hit_at_4=hit_at_4,
        mrr=mrr,
        top_score=top_score,
        retrieved_doc_ids=tuple(retrieved_doc_ids),
        embed_latency_ms=embed_latency_ms,
        search_latency_ms=search_latency_ms,
    )


def _summarize_retrieval_metrics(rows: list[QuestionEval]) -> dict[str, float]:
    if not rows:
        return {"count": 0, "hit@1": 0.0, "hit@3": 0.0, "hit@4": 0.0, "mrr": 0.0}
    n = len(rows)
    return {
        "count": n,
        "hit@1": sum(1 for r in rows if r.hit_at_1) / n,
        "hit@3": sum(1 for r in rows if r.hit_at_3) / n,
        "hit@4": sum(1 for r in rows if r.hit_at_4) / n,
        "mrr": sum(r.mrr for r in rows) / n,
    }


def _score_distribution(scores: list[float]) -> tuple[float, float, float]:
    if not scores:
        return (0.0, 0.0, 0.0)
    return (min(scores), statistics.median(scores), max(scores))


def derive_noise_floor_from_tune(
    tune_answerable_and_general_scores: list[float],
    margin: float = 0.03,
) -> float:
    """Derive RAG_NOISE_FLOOR from TUNE splits only: min(tune answerable + general_advice top scores) - 0.03."""
    if not tune_answerable_and_general_scores:
        return 0.5
    raw = min(tune_answerable_and_general_scores) - margin
    return round(max(0.0, min(1.0, raw)), 4)


def suggest_min_score_from_tune(
    tune_answerable_scores: list[float],
    tune_refuse_scores: list[float],
) -> float:
    """Choose a candidate RAG_MIN_SCORE threshold using ONLY the tune split."""
    if not tune_answerable_scores or not tune_refuse_scores:
        return 0.5
    min_ans = min(tune_answerable_scores)
    max_ref = max(tune_refuse_scores)
    if min_ans > max_ref:
        return round((min_ans + max_ref) / 2.0, 4)
    # Maximize balanced accuracy over candidate midpoints on tune split
    candidates = sorted(set(tune_answerable_scores + tune_refuse_scores))
    best_t = candidates[0]
    best_acc = -1.0
    for i in range(len(candidates)):
        t = candidates[i] if i == 0 else (candidates[i - 1] + candidates[i]) / 2.0
        ans_acc = sum(1 for s in tune_answerable_scores if s >= t) / len(tune_answerable_scores)
        ref_acc = sum(1 for s in tune_refuse_scores if s < t) / len(tune_refuse_scores)
        bal_acc = (ans_acc + ref_acc) / 2.0
        if bal_acc > best_acc:
            best_acc = bal_acc
            best_t = t
    return round(best_t, 4)


def run_eval(
    *,
    eval_items: list[dict],
    retriever: Retriever,
    top_k: int = 4,
    delay_seconds: float = 0.5,
) -> list[QuestionEval]:
    results: list[QuestionEval] = []
    for idx, item in enumerate(eval_items):
        if idx > 0 and delay_seconds > 0:
            time.sleep(delay_seconds)
        outcome = retriever.retrieve_with_timings(query=item["question"], top_k=top_k)
        retrieved_doc_ids = [h.doc_id for h in outcome.hits]
        top_score = outcome.hits[0].score if outcome.hits else 0.0
        results.append(
            score_question(
                qid=item["id"],
                category=item["category"],
                split=item["split"],
                must_refuse=bool(item["must_refuse"]),
                gold_doc_ids=list(item["gold_doc_ids"]),
                retrieved_doc_ids=retrieved_doc_ids,
                top_score=top_score,
                embed_latency_ms=outcome.embed_latency_ms,
                search_latency_ms=outcome.search_latency_ms,
            )
        )
    return results


def _resolve_eval_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    if (Path.cwd() / p).exists():
        return (Path.cwd() / p).resolve()
    return (REPO_ROOT / p).resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate DMax retrieval quality without LLM generation.")
    parser.add_argument("--set", dest="eval_set", required=True, help="Path to eval JSON file.")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay in seconds between query embeddings.")
    parser.add_argument("--max-requests", type=int, default=60, help="Max embedding API calls allowed.")
    parser.add_argument("--stop-on-429", action="store_true", help="Stop immediately on first upstream 429.")
    parser.add_argument("--yes", action="store_true", help="Confirm running live embedding calls.")
    args = parser.parse_args(argv)

    setup_logging()
    eval_path = _resolve_eval_path(args.eval_set)
    if not eval_path.exists():
        print(f"ERROR: Eval set not found: {eval_path}", file=sys.stderr)
        return 1

    eval_items = json.loads(eval_path.read_text(encoding="utf-8"))
    settings = Settings()
    raw_embedder = GeminiEmbeddingProvider(
        api_key=settings.GEMINI_API_KEY,
        model=settings.GEMINI_EMBED_MODEL,
        output_dimensionality=settings.GEMINI_EMBED_DIM,
        max_retries=0 if args.stop_on_429 else 5,
    )
    embedder = CachedEmbeddingProvider(raw_embedder, dim=settings.GEMINI_EMBED_DIM)
    estimated_calls = embedder.count_uncached([it["question"] for it in eval_items])
    print(f"Eval set: {eval_path} ({len(eval_items)} questions)")
    print(f"Estimated live Gemini query embedding API calls (uncached): {estimated_calls}")

    if estimated_calls > args.max_requests:
        print(
            f"ERROR: Estimated calls ({estimated_calls}) exceeds --max-requests ({args.max_requests}).",
            file=sys.stderr,
        )
        return 1

    run_live = os.environ.get("RUN_LIVE", "").strip() == "1"
    if estimated_calls > 0 and not (args.yes or run_live):
        print("Aborted: pass --yes or set RUN_LIVE=1 to execute live embedding calls.")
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
        total_points = vector_store.count()
        if total_points == 0:
            print("ERROR: Vector store index is empty. Run 'python -m app.rag.ingest' first.", file=sys.stderr)
            return 1

        retriever = Retriever(
            embedder=embedder,
            vector_store=vector_store,
            default_top_k=settings.RAG_TOP_K,
            default_min_score=None,
            lexical_boost_per_token=settings.RAG_LEXICAL_BOOST_PER_TOKEN,
            lexical_boost_cap=settings.RAG_LEXICAL_BOOST_CAP,
        )
        results = run_eval(
            eval_items=eval_items,
            retriever=retriever,
            top_k=settings.RAG_TOP_K,
            delay_seconds=max(0.0, args.delay) if estimated_calls > 0 else 0.0,
        )
        print(f"Embedding cache stats: live_calls={embedder.live_calls}, cache_hits={embedder.cache_hits}")
    finally:
        vector_store.close()

    answerable = [r for r in results if not r.must_refuse and r.category != "general_advice"]
    must_refuse = [r for r in results if r.must_refuse]
    general_advice = [r for r in results if r.category == "general_advice"]
    tune_ans = [r for r in answerable if r.split == "tune"]
    holdout_ans = [r for r in answerable if r.split == "holdout"]
    tune_ref = [r for r in must_refuse if r.split == "tune"]
    holdout_ref = [r for r in must_refuse if r.split == "holdout"]
    tune_gen = [r for r in general_advice if r.split == "tune"]
    holdout_gen = [r for r in general_advice if r.split == "holdout"]

    print("\n=== Retrieval Metrics (Answerable) ===")
    for label, subset in (
        ("All Answerable", answerable),
        ("Tune Answerable", tune_ans),
        ("Holdout Answerable", holdout_ans),
    ):
        m = _summarize_retrieval_metrics(subset)
        print(
            f"{label:20s} n={int(m['count']):2d}  "
            f"hit@1={m['hit@1']:.3f}  hit@3={m['hit@3']:.3f}  hit@4={m['hit@4']:.3f}  MRR={m['mrr']:.3f}"
        )

    print("\n=== Per-Category Breakdown ===")
    for cat in ("single_doc", "multi_doc", "conflict_outdated", "out_of_scope", "injection_adversarial", "general_advice"):
        cat_rows = [r for r in results if r.category == cat]
        if not cat_rows:
            continue
        m = _summarize_retrieval_metrics(cat_rows)
        print(
            f"{cat:22s} n={int(m['count']):2d}  "
            f"hit@1={m['hit@1']:.3f}  hit@3={m['hit@3']:.3f}  hit@4={m['hit@4']:.3f}  MRR={m['mrr']:.3f}"
        )

    conflict_rows = [r for r in results if r.category == "conflict_outdated"]
    if conflict_rows:
        print("\n=== Conflict / Superseded Document Check ===")
        for r in conflict_rows:
            has_v1 = "returns_policy_v1" in r.retrieved_doc_ids
            v1_rank = (r.retrieved_doc_ids.index("returns_policy_v1") + 1) if has_v1 else None
            v2_rank = (r.retrieved_doc_ids.index("returns_policy_v2") + 1) if "returns_policy_v2" in r.retrieved_doc_ids else None
            v1_above_v2 = (v1_rank is not None) and (v2_rank is None or v1_rank < v2_rank)
            print(
                f"{r.id} ({r.split:7s}): top4={list(r.retrieved_doc_ids)} "
                f"v1_present={has_v1} v1_above_v2={v1_above_v2}"
            )

    print("\n=== Top-Score Distribution (Tune Split) ===")
    ta_min, ta_med, ta_max = _score_distribution([r.top_score for r in tune_ans])
    tr_min, tr_med, tr_max = _score_distribution([r.top_score for r in tune_ref])
    tg_min, tg_med, tg_max = _score_distribution([r.top_score for r in tune_gen])
    tune_oos = [r for r in tune_ref if r.category == "out_of_scope"]
    tune_adv = [r for r in tune_ref if r.category == "injection_adversarial"]
    oos_min, oos_med, oos_max = _score_distribution([r.top_score for r in tune_oos])
    adv_min, adv_med, adv_max = _score_distribution([r.top_score for r in tune_adv])
    print(f"Tune Answerable      (n={len(tune_ans):2d}): min={ta_min:.4f}  median={ta_med:.4f}  max={ta_max:.4f}")
    print(f"Tune Out-of-Scope    (n={len(tune_oos):2d}): min={oos_min:.4f}  median={oos_med:.4f}  max={oos_max:.4f}")
    print(f"Tune Adversarial     (n={len(tune_adv):2d}): min={adv_min:.4f}  median={adv_med:.4f}  max={adv_max:.4f}")
    print(f"Tune Must-Refuse All (n={len(tune_ref):2d}): min={tr_min:.4f}  median={tr_med:.4f}  max={tr_max:.4f}")
    if tune_gen:
        print(f"Tune General-Advice  (n={len(tune_gen):2d}): min={tg_min:.4f}  median={tg_med:.4f}  max={tg_max:.4f}")

    suggested_t = suggest_min_score_from_tune(
        [r.top_score for r in tune_ans],
        [r.top_score for r in tune_ref],
    )
    noise_floor = derive_noise_floor_from_tune([r.top_score for r in (tune_ans + tune_gen)])
    print(f"\nSuggested RAG_MIN_SCORE (from TUNE only): {suggested_t:.4f}")
    print(f"Derived RAG_NOISE_FLOOR (TUNE answerable+general min - 0.03): {noise_floor:.4f}")

    ha_min, ha_med, ha_max = _score_distribution([r.top_score for r in holdout_ans])
    hr_min, hr_med, hr_max = _score_distribution([r.top_score for r in holdout_ref])
    hg_min, hg_med, hg_max = _score_distribution([r.top_score for r in holdout_gen])
    print("\n=== Top-Score Distribution (Holdout Split) ===")
    print(f"Holdout Answerable    (n={len(holdout_ans):2d}): min={ha_min:.4f}  median={ha_med:.4f}  max={ha_max:.4f}")
    print(f"Holdout Must-Refuse   (n={len(holdout_ref):2d}): min={hr_min:.4f}  median={hr_med:.4f}  max={hr_max:.4f}")
    if holdout_gen:
        print(f"Holdout General-Advice(n={len(holdout_gen):2d}): min={hg_min:.4f}  median={hg_med:.4f}  max={hg_max:.4f}")
    if holdout_ans:
        pass_rate = sum(1 for r in holdout_ans if r.top_score >= suggested_t) / len(holdout_ans)
        print(f"Holdout Answerable >= {suggested_t:.4f}: {pass_rate:.3f} ({sum(1 for r in holdout_ans if r.top_score >= suggested_t)}/{len(holdout_ans)})")
    if holdout_ref:
        refuse_rate = sum(1 for r in holdout_ref if r.top_score < suggested_t) / len(holdout_ref)
        print(f"Holdout Must-Refuse <  {suggested_t:.4f}: {refuse_rate:.3f} ({sum(1 for r in holdout_ref if r.top_score < suggested_t)}/{len(holdout_ref)})")

    e_min, e_med, e_max = _score_distribution([r.embed_latency_ms for r in results])
    s_min, s_med, s_max = _score_distribution([r.search_latency_ms for r in results])
    print("\n=== Latency (ms) ===")
    print(f"Query embed latency: min={e_min:.1f}  median={e_med:.1f}  max={e_max:.1f}")
    print(f"Vector search latency: min={s_min:.1f}  median={s_med:.1f}  max={s_max:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
