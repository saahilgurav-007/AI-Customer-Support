"""HTTP latency & thinking-config measurement tool (Phase 2B.1): python -m app.tools.measure_latency."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
import uuid

import httpx

from app.config import Settings
from app.logging_config import setup_logging
from app.prompts import load_system_prompt
from app.rag.pipeline import RagPipeline
from app.rag.vector_store import LocalQdrantVectorStore
from app.security import generate_canary, wrap_user_message

DEFAULT_QUESTIONS: list[tuple[str, str]] = [
    ("ctx_1", "What is the minimum order amount for free standard shipping at DMax?"),
    ("ctx_2", "What is DMax's current return window and restocking fee?"),
    ("ctx_3", "What are the SKU, price, and RAM of the DMax AeroBook 14 Pro?"),
    ("ctx_4", "How many HDMI 2.1 ports does the VisionMax 55-inch TV have and which supports eARC?"),
    ("ctx_5", "What is the minimum order total for 0% APR EMI plans at DMax?"),
    ("gen_1", "What is the difference between OLED and IPS laptop displays?"),
    ("gen_2", "How can I extend lithium-ion battery lifespan on a smartphone?"),
    ("gen_3", "What does Wi-Fi 6E offer compared to standard Wi-Fi 6?"),
    ("gen_4", "Why does a laptop thermal throttle under heavy workloads?"),
    ("gen_5", "What is USB Power Delivery (USB-C PD) and how does it work?"),
]


async def measure_http_chat(
    *,
    base_url: str,
    questions: list[tuple[str, str]],
    delay: float = 2.0,
) -> list[dict]:
    results: list[dict] = []
    async with httpx.AsyncClient(timeout=60.0) as client:
        sess = await client.post(f"{base_url}/api/session")
        sess.raise_for_status()
        token = sess.json()["token"]
        headers = {"Authorization": f"Bearer {token}"}

        for idx, (qid, query) in enumerate(questions):
            if idx > 0 and delay > 0:
                await asyncio.sleep(delay)
            t0 = time.perf_counter()
            first_delta_ms: float | None = None
            mode = "no_context"
            reply_parts: list[str] = []
            usage: dict = {}
            status_str = "unknown"

            async with client.stream(
                "POST",
                f"{base_url}/api/chat",
                headers=headers,
                json={"client_message_id": f"lat-{qid}-{uuid.uuid4().hex[:8]}", "message": query},
            ) as resp:
                resp.raise_for_status()
                event_name = ""
                async for line in resp.aiter_lines():
                    if line.startswith("event:"):
                        event_name = line[6:].strip()
                    elif line.startswith("data:"):
                        payload = json.loads(line[5:].strip())
                        if event_name == "sources":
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
                    "mode": mode,
                    "status": status_str,
                    "ttft_ms": round(first_delta_ms or total_ms, 1),
                    "total_ms": round(total_ms, 1),
                    "input_tokens": usage.get("input_tokens"),
                    "output_tokens": usage.get("output_tokens"),
                    "reply_preview": "".join(reply_parts)[:140],
                }
            )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure HTTP SSE latency against running backend.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Backend base URL.")
    parser.add_argument("--delay", type=float, default=2.0, help="Delay between requests in seconds.")
    args = parser.parse_args(argv)

    setup_logging()
    rows = asyncio.run(measure_http_chat(base_url=args.base_url, questions=DEFAULT_QUESTIONS, delay=args.delay))
    print("\n=== HTTP SSE Latency (10 requests) ===")
    for r in rows:
        print(
            f"{r['id']:6s} mode={r['mode']:10s} status={r['status']:8s} "
            f"TTFT={r['ttft_ms']:7.1f}ms Total={r['total_ms']:7.1f}ms "
            f"in_tok={r['input_tokens']} out_tok={r['output_tokens']}"
        )

    for mode_name in ("context", "no_context"):
        sub = [r for r in rows if r["mode"] == mode_name]
        if sub:
            print(
                f"Avg ({mode_name:10s}, n={len(sub)}): "
                f"TTFT={statistics.mean(r['ttft_ms'] for r in sub):.1f}ms, "
                f"Total={statistics.mean(r['total_ms'] for r in sub):.1f}ms"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
