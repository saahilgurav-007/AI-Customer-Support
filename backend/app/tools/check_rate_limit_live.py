"""Live rate-limit verification tool (Phase 2B.4): sends N requests across 2 sessions in W seconds.

Usage:
    python -m app.tools.check_rate_limit_live --base-url http://127.0.0.1:8000 --yes
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid

import httpx

PROBE_QUESTIONS: list[str] = [
    "What is the free shipping minimum?",
    "What is the return window?",
    "Do you offer 0% APR EMI?",
    "What is the warranty period?",
    "How do I track my order?",
    "Can I cancel an order?",
    "What is the price of AeroBook 14 Pro?",
    "Is TitanCell power bank airline approved?",
    "What is SonicBuds Pro battery life?",
    "How many HDMI 2.1 ports on VisionMax TV?",
    "What is the price match window?",
    "What are Sunday support hours?",
    "How do I reset AirMesh router?",
    "What is DMax Care+ deductible?",
]


async def _send_one(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    idx: int,
    session_label: str,
    token: str,
    question: str,
    delay_before: float,
    t_origin: float,
) -> dict:
    if delay_before > 0:
        await asyncio.sleep(delay_before)

    sent_at = time.monotonic() - t_origin
    t0 = time.perf_counter()
    headers = {"Authorization": f"Bearer {token}"}
    body = {
        "client_message_id": f"live-rl-{idx}-{uuid.uuid4().hex[:8]}",
        "message": question,
    }

    queued = False
    estimated_wait_s: float | None = None
    observed_queue_ms: float | None = None
    sse_rate_limited = False
    sse_error_code: str | None = None
    final_status = "unknown"
    http_status = 0
    retry_after: int | None = None

    async with client.stream("POST", f"{base_url}/api/chat", headers=headers, json=body) as resp:
        http_status = resp.status_code
        if http_status == 429:
            raw_ra = resp.headers.get("Retry-After")
            retry_after = int(raw_ra) if raw_ra and raw_ra.isdigit() else None
            await resp.aread()
            return {
                "idx": idx,
                "session": session_label,
                "sent_at_s": round(sent_at, 2),
                "http_status": http_status,
                "retry_after": retry_after,
                "queued": False,
                "estimated_wait_s": None,
                "observed_queue_ms": None,
                "final_status": "429",
                "sse_rate_limited": False,
                "sse_error_code": None,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        resp.raise_for_status()
        event_name = ""
        queued_at: float | None = None
        async for line in resp.aiter_lines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                payload = json.loads(line[5:].strip())
                if event_name == "queued":
                    queued = True
                    queued_at = time.perf_counter()
                    estimated_wait_s = payload.get("estimated_wait_seconds")
                elif event_name in ("sources", "delta"):
                    if queued_at is not None and observed_queue_ms is None:
                        observed_queue_ms = (time.perf_counter() - queued_at) * 1000.0
                elif event_name == "error":
                    code = str(payload.get("code", "error"))
                    sse_error_code = code
                    if code in ("rate_limited", "rate_limit"):
                        sse_rate_limited = True
                elif event_name == "done":
                    final_status = str(payload.get("status", "complete"))

    return {
        "idx": idx,
        "session": session_label,
        "sent_at_s": round(sent_at, 2),
        "http_status": http_status,
        "retry_after": retry_after,
        "queued": queued,
        "estimated_wait_s": estimated_wait_s,
        "observed_queue_ms": round(observed_queue_ms, 1) if observed_queue_ms is not None else None,
        "final_status": final_status,
        "sse_rate_limited": sse_rate_limited,
        "sse_error_code": sse_error_code,
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


async def run_live_check(
    *,
    base_url: str,
    count: int,
    window_seconds: float,
    num_sessions: int,
) -> list[dict]:
    async with httpx.AsyncClient(timeout=90.0) as client:
        tokens: list[tuple[str, str]] = []
        for s_idx in range(num_sessions):
            resp = await client.post(f"{base_url}/api/session")
            resp.raise_for_status()
            tokens.append((f"S{s_idx + 1}", resp.json()["token"]))

        interval = window_seconds / max(1, count - 1) if count > 1 else 0.0
        t_origin = time.monotonic()
        tasks = []
        for idx in range(count):
            s_label, tok = tokens[idx % len(tokens)]
            q = PROBE_QUESTIONS[idx % len(PROBE_QUESTIONS)]
            tasks.append(
                asyncio.create_task(
                    _send_one(
                        client,
                        base_url=base_url,
                        idx=idx + 1,
                        session_label=s_label,
                        token=tok,
                        question=q,
                        delay_before=idx * interval,
                        t_origin=t_origin,
                    )
                )
            )
        results = await asyncio.gather(*tasks)
    return sorted(results, key=lambda r: r["idx"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live rate-limit check across 2 sessions.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Running backend URL.")
    parser.add_argument("--count", type=int, default=14, help="Total chat requests to send.")
    parser.add_argument("--window", type=float, default=40.0, help="Spread window in seconds.")
    parser.add_argument("--sessions", type=int, default=2, help="Number of sessions.")
    parser.add_argument("--yes", action="store_true", help="Confirm executing live API calls.")
    args = parser.parse_args(argv)

    est_max_calls = args.count * 2
    print(f"Target: {args.base_url}/api/chat")
    print(f"Plan: {args.count} chat requests across {args.sessions} sessions over {args.window:.1f}s")
    print(
        f"Estimated Gemini API calls: up to {est_max_calls} "
        f"(max {args.count} query embedding + {args.count} generation calls; rejected 429s use 0)"
    )

    run_live = os.environ.get("RUN_LIVE", "").strip() == "1"
    if not (args.yes or run_live):
        print("Aborted: pass --yes or set RUN_LIVE=1 to execute live API calls.")
        return 2

    rows = asyncio.run(
        run_live_check(
            base_url=args.base_url.rstrip("/"),
            count=args.count,
            window_seconds=args.window,
            num_sessions=max(1, args.sessions),
        )
    )

    print("\n=== Per-Request Results ===")
    for r in rows:
        print(
            f"#{r['idx']:02d} {r['session']} t={r['sent_at_s']:5.2f}s http={r['http_status']} "
            f"status={r['final_status']:8s} queued={str(r['queued']):5s} "
            f"est_wait={r['estimated_wait_s']} obs_q_ms={r['observed_queue_ms']} "
            f"retry_after={r['retry_after']} sse_rl={r['sse_rate_limited']} total_ms={r['total_ms']}"
        )

    answered = sum(1 for r in rows if r["http_status"] == 200 and r["final_status"] == "complete")
    queued_rows = [r for r in rows if r["queued"]]
    rejected_429 = sum(1 for r in rows if r["http_status"] == 429)
    upstream_gemini_429 = sum(1 for r in rows if r["sse_rate_limited"])

    print("\n=== Summary ===")
    print(f"Total sent:          {len(rows)}")
    print(f"Answered (complete): {answered}")
    print(f"Queued requests:     {len(queued_rows)}")
    if queued_rows:
        waits = [r["observed_queue_ms"] for r in queued_rows if r["observed_queue_ms"] is not None]
        if waits:
            print(f"Queue wait ms:       min={min(waits):.1f} max={max(waits):.1f} avg={sum(waits)/len(waits):.1f}")
    print(f"HTTP 429 fast-fail:  {rejected_429}")
    print(f"Gemini upstream 429: {upstream_gemini_429}")

    return 0 if upstream_gemini_429 == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
