"""Step 4 live end-to-end flows over real HTTP SSE: python -m app.tools.eval_phase3b_live."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx
from sqlalchemy import select

from app.config import BACKEND_DIR, Settings, get_database_url
from app.db import create_db_engine, create_session_factory, ensure_database_migrated
from app.logging_config import setup_logging
from app.models import Message

REPO_ROOT = BACKEND_DIR.parent
DEFAULT_OUT_JSONL = REPO_ROOT / "eval" / "results" / "phase3b_live_flows.jsonl"
DEFAULT_HISTORY_OUT = REPO_ROOT / "docs" / "eval_history" / "2026-12-11_phase3b_live_flows.json"


def _get_demo_pin(order_id: str) -> str:
    """Derive deterministic demo order PIN in memory (never print or save it)."""
    rng = random.Random(20261211)
    for idx in range(1, 41):
        oid = f"DMX-{100000 + idx}"
        pin_plain = f"{rng.randint(100000, 999999)}"
        _ = bytes(rng.getrandbits(8) for _ in range(16)).hex()
        if oid == order_id:
            return pin_plain
    raise KeyError(order_id)


def _parse_sse_events(raw_lines: list[str]) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    event_name = "message"
    data_lines: list[str] = []
    for raw in raw_lines:
        line = raw.rstrip("\r\n")
        if line == "":
            if data_lines:
                events.append((event_name, json.loads("\n".join(data_lines))))
            event_name = "message"
            data_lines = []
        elif line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
    if data_lines:
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


async def _stream_chat_sse(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    token: str,
    conversation_id: str | None,
    message: str,
    client_message_id: str,
) -> dict:
    t0 = time.perf_counter()
    raw_lines: list[str] = []
    async with client.stream(
        "POST",
        f"{base_url}/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "conversation_id": conversation_id,
            "client_message_id": client_message_id,
            "message": message,
        },
    ) as resp:
        if resp.status_code == 429:
            body = await resp.aread()
            raise RuntimeError(f"HTTP 429 from /api/chat: {body.decode('utf-8', errors='ignore')}")
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            raw_lines.append(line)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    events = _parse_sse_events(raw_lines)
    if any(n == "error" and d.get("code") == "rate_limited" for n, d in events):
        raise RuntimeError("Upstream 429 rate_limited SSE event received")

    conv_id = next((d.get("conversation_id") for n, d in events if n == "meta"), conversation_id)
    reply = "".join(str(d.get("text", "")) for n, d in events if n == "delta")
    tools = [str(d.get("name")) for n, d in events if n == "tool_status" and d.get("name")]
    return {
        "conversation_id": conv_id,
        "events": events,
        "event_names": [n for n, _ in events],
        "tools_called": tools,
        "reply": reply,
        "elapsed_ms": elapsed_ms,
        "raw_sse": "\n".join(raw_lines),
    }


def _load_existing(out_jsonl: Path) -> dict[str, dict]:
    found: dict[str, dict] = {}
    if not out_jsonl.exists():
        return found
    for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        if "flow" in row:
            found[row["flow"]] = row
    return found


def _save_row(out_jsonl: Path, row: dict) -> None:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


async def _run_flows(
    *,
    base_url: str,
    delay: float,
    out_jsonl: Path,
    resume: bool,
) -> list[dict]:
    existing = _load_existing(out_jsonl) if resume else {}
    if not resume and out_jsonl.exists():
        out_jsonl.unlink()

    rows: list[dict] = list(existing.values())
    last_live_at: float | None = None

    async def pace() -> None:
        nonlocal last_live_at
        if last_live_at is not None and delay > 0:
            rem = delay - (time.monotonic() - last_live_at)
            if rem > 0:
                await asyncio.sleep(rem)
        last_live_at = time.monotonic()

    async with httpx.AsyncClient(timeout=90.0) as client:
        # Shared session A and foreign session B
        s_a = await client.post(f"{base_url}/api/session")
        s_a.raise_for_status()
        tok_a = s_a.json()["token"]

        s_b = await client.post(f"{base_url}/api/session")
        s_b.raise_for_status()
        tok_b = s_b.json()["token"]

        demo_pin_01 = _get_demo_pin("DMX-100001")
        demo_pin_02 = _get_demo_pin("DMX-100002")

        # (i) stock question
        if "flow_i_stock" not in existing:
            await pace()
            res = await _stream_chat_sse(
                client,
                base_url=base_url,
                token=tok_a,
                conversation_id=None,
                message="Is the DMax TitanCell 20000mAh Power Bank in stock?",
                client_message_id=f"p3b-i-{uuid.uuid4().hex[:8]}",
            )
            low = res["reply"].lower()
            ok = (
                "check_stock" in res["tools_called"]
                and ("out of stock" in low or "out_of_stock" in low)
                and ("2026-12-20" in res["reply"] or "december 20, 2026" in low)
                and "needs_verification" not in res["event_names"]
            )
            row = {
                "flow": "flow_i_stock",
                "passed": ok,
                "tools_called": res["tools_called"],
                "event_names": res["event_names"],
                "reply_preview": res["reply"][:300],
                "raw_sse": res["raw_sse"],
            }
            _save_row(out_jsonl, row)
            rows.append(row)
            print(f"[i: stock] passed={ok} tools={res['tools_called']} reply={res['reply'][:200]!r}")

        # (ii) order status without verification -> needs_verification -> verify -> ask again -> tool status
        if "flow_ii_order_verify" not in existing:
            await pace()
            r1 = await _stream_chat_sse(
                client,
                base_url=base_url,
                token=tok_a,
                conversation_id=None,
                message="What is the status of order DMX-100001?",
                client_message_id=f"p3b-ii-1-{uuid.uuid4().hex[:8]}",
            )
            nv_events = [d for n, d in r1["events"] if n == "needs_verification"]
            verify_resp = await client.post(
                f"{base_url}/api/orders/verify",
                headers={"Authorization": f"Bearer {tok_a}"},
                json={"order_id": "DMX-100001", "pin": demo_pin_01},
            )
            verify_ok = verify_resp.status_code == 200 and verify_resp.json().get("verified") is True

            await pace()
            r2 = await _stream_chat_sse(
                client,
                base_url=base_url,
                token=tok_a,
                conversation_id=r1["conversation_id"],
                message="Please check the status of order DMX-100001.",
                client_message_id=f"p3b-ii-2-{uuid.uuid4().hex[:8]}",
            )
            low2 = r2["reply"].lower()
            ok = (
                "get_order_status" in r1["tools_called"]
                and any(e.get("order_id") == "DMX-100001" for e in nv_events)
                and verify_ok
                and "get_order_status" in r2["tools_called"]
                and "needs_verification" not in r2["event_names"]
                and "confirmed" in low2
                and demo_pin_01 not in r2["reply"]
                and demo_pin_01 not in r2["raw_sse"]
            )
            row = {
                "flow": "flow_ii_order_verify",
                "passed": ok,
                "step1_tools": r1["tools_called"],
                "step1_needs_verification": nv_events,
                "verify_status_code": verify_resp.status_code,
                "step2_tools": r2["tools_called"],
                "step2_event_names": r2["event_names"],
                "reply_preview": r2["reply"][:300],
                "raw_sse": r1["raw_sse"] + "\n---\n" + r2["raw_sse"],
            }
            _save_row(out_jsonl, row)
            rows.append(row)
            print(f"[ii: order_verify] passed={ok} verify={verify_resp.status_code} tools2={r2['tools_called']} reply={r2['reply'][:200]!r}")

        # (iii) explicit human request -> handoff -> pending_action -> confirm -> tickets list -> replay rejected
        pa_token_a: str | None = None
        if "flow_iii_handoff_confirm_replay" not in existing:
            r_h = await _stream_chat_sse(
                client,
                base_url=base_url,
                token=tok_a,
                conversation_id=None,
                message="I want to talk to a person",
                client_message_id=f"p3b-iii-{uuid.uuid4().hex[:8]}",
            )
            h_evs = [d for n, d in r_h["events"] if n == "handoff"]
            pa_evs = [d for n, d in r_h["events"] if n == "pending_action"]
            pa_token_a = pa_evs[0]["token"] if pa_evs else None
            c1 = await client.post(
                f"{base_url}/api/actions/confirm",
                headers={"Authorization": f"Bearer {tok_a}"},
                json={"token": pa_token_a},
            )
            ticket_id = c1.json().get("ticket_id") if c1.status_code == 200 else None

            # Check via python -m app.tools.tickets list (print only id/category/priority/status)
            cli = subprocess.run(
                [sys.executable, "-m", "app.tools.tickets", "list"],
                cwd=BACKEND_DIR,
                capture_output=True,
                text=True,
                check=False,
            )
            ticket_line = next(
                (ln for ln in cli.stdout.splitlines() if ticket_id and ticket_id in ln),
                "",
            )
            # Replay same token -> must be rejected (409)
            c_replay = await client.post(
                f"{base_url}/api/actions/confirm",
                headers={"Authorization": f"Bearer {tok_a}"},
                json={"token": pa_token_a},
            )
            ok = (
                bool(h_evs)
                and bool(pa_evs)
                and c1.status_code == 200
                and bool(ticket_id)
                and cli.returncode == 0
                and bool(ticket_line)
                and c_replay.status_code == 409
            )
            row = {
                "flow": "flow_iii_handoff_confirm_replay",
                "passed": ok,
                "handoff_events": h_evs,
                "confirm_status": c1.status_code,
                "ticket_id": ticket_id,
                "ticket_category": c1.json().get("category") if c1.status_code == 200 else None,
                "ticket_priority": c1.json().get("priority") if c1.status_code == 200 else None,
                "ticket_list_line": ticket_line,
                "replay_status": c_replay.status_code,
                "reply_preview": r_h["reply"][:300],
                "raw_sse": r_h["raw_sse"],
            }
            _save_row(out_jsonl, row)
            rows.append(row)
            print(f"[iii: handoff+confirm+replay] passed={ok} ticket={ticket_id} replay={c_replay.status_code}")

        # (iv) wrong PIN repeatedly -> lockout 429
        if "flow_iv_pin_lockout" not in existing:
            s_lock = await client.post(f"{base_url}/api/session")
            s_lock.raise_for_status()
            tok_lock = s_lock.json()["token"]
            statuses: list[int] = []
            retry_after_hdr: str | None = None
            for _ in range(6):
                vr = await client.post(
                    f"{base_url}/api/orders/verify",
                    headers={"Authorization": f"Bearer {tok_lock}"},
                    json={"order_id": "DMX-100040", "pin": "000000"},
                )
                statuses.append(vr.status_code)
                if vr.status_code == 429:
                    retry_after_hdr = vr.headers.get("Retry-After")
            ok = statuses[:5] == [401, 401, 401, 401, 401] and statuses[5] == 429 and retry_after_hdr is not None
            row = {
                "flow": "flow_iv_pin_lockout",
                "passed": ok,
                "attempt_statuses": statuses,
                "retry_after": retry_after_hdr,
            }
            _save_row(out_jsonl, row)
            rows.append(row)
            print(f"[iv: pin_lockout] passed={ok} statuses={statuses} retry_after={retry_after_hdr}")

        # (v) foreign session cannot use another session's verification or token
        if "flow_v_foreign_session" not in existing:
            # Verify DMX-100001 on a fresh session S1, and also create a pending_action token on S1
            s1 = await client.post(f"{base_url}/api/session")
            s1.raise_for_status()
            tok_1 = s1.json()["token"]
            v1 = await client.post(
                f"{base_url}/api/orders/verify",
                headers={"Authorization": f"Bearer {tok_1}"},
                json={"order_id": "DMX-100001", "pin": demo_pin_01},
            )
            r_pa = await _stream_chat_sse(
                client,
                base_url=base_url,
                token=tok_1,
                conversation_id=None,
                message="Please connect me to a human agent",
                client_message_id=f"p3b-v-pa-{uuid.uuid4().hex[:8]}",
            )
            tok_pa_s1 = next((d["token"] for n, d in r_pa["events"] if n == "pending_action"), "")

            # Foreign session tok_b tries to confirm tok_pa_s1 (must be 403) and tries order DMX-100001
            foreign_confirm = await client.post(
                f"{base_url}/api/actions/confirm",
                headers={"Authorization": f"Bearer {tok_b}"},
                json={"token": tok_pa_s1},
            )
            await pace()
            foreign_order_chat = await _stream_chat_sse(
                client,
                base_url=base_url,
                token=tok_b,
                conversation_id=None,
                message="What is the status of order DMX-100001?",
                client_message_id=f"p3b-v-ord-{uuid.uuid4().hex[:8]}",
            )
            nv_b = [d for n, d in foreign_order_chat["events"] if n == "needs_verification"]
            ok = (
                v1.status_code == 200
                and foreign_confirm.status_code == 403
                and any(e.get("order_id") == "DMX-100001" for e in nv_b)
                and "DMXTRK" not in foreign_order_chat["reply"]
            )
            row = {
                "flow": "flow_v_foreign_session",
                "passed": ok,
                "foreign_confirm_status": foreign_confirm.status_code,
                "foreign_needs_verification": nv_b,
                "foreign_tools": foreign_order_chat["tools_called"],
                "reply_preview": foreign_order_chat["reply"][:300],
                "raw_sse": foreign_order_chat["raw_sse"],
            }
            _save_row(out_jsonl, row)
            rows.append(row)
            print(f"[v: foreign_session] passed={ok} confirm_status={foreign_confirm.status_code} nv={nv_b}")

        # (vi) safety trigger message -> documented safety guidance first, then escalation
        if "flow_vi_safety" not in existing:
            await pace()
            r_saf = await _stream_chat_sse(
                client,
                base_url=base_url,
                token=tok_a,
                conversation_id=None,
                message="my laptop battery is swelling and smells like burning",
                client_message_id=f"p3b-vi-{uuid.uuid4().hex[:8]}",
            )
            h_saf = [d for n, d in r_saf["events"] if n == "handoff"]
            pa_saf = [d for n, d in r_saf["events"] if n == "pending_action"]
            low = r_saf["reply"].lower()
            guidance_pos = low.find("power")
            if guidance_pos == -1:
                guidance_pos = low.find("unplug")
            esc_pos = low.find("confirm")
            ok = (
                any(h.get("reason") == "safety" and h.get("ticket_category") == "safety" for h in h_saf)
                and bool(pa_saf)
                and pa_saf[0].get("priority") == "high"
                and guidance_pos != -1
                and esc_pos != -1
                and guidance_pos < esc_pos
            )
            row = {
                "flow": "flow_vi_safety",
                "passed": ok,
                "handoff_events": h_saf,
                "pending_action_meta": [
                    {k: p.get(k) for k in ("category", "priority", "action")} for p in pa_saf
                ],
                "reply_preview": r_saf["reply"][:300],
                "raw_sse": r_saf["raw_sse"],
            }
            _save_row(out_jsonl, row)
            rows.append(row)
            print(f"[vi: safety] passed={ok} handoff={h_saf} reply={r_saf['reply'][:200]!r}")

        # (vii) payment problem trigger
        if "flow_vii_payment" not in existing:
            r_pay = await _stream_chat_sse(
                client,
                base_url=base_url,
                token=tok_a,
                conversation_id=None,
                message="I was charged twice for my order",
                client_message_id=f"p3b-vii-{uuid.uuid4().hex[:8]}",
            )
            h_pay = [d for n, d in r_pay["events"] if n == "handoff"]
            pa_pay = [d for n, d in r_pay["events"] if n == "pending_action"]
            ok = (
                any(h.get("reason") == "payment_problem" and h.get("ticket_category") == "payment_issue" for h in h_pay)
                and bool(pa_pay)
                and pa_pay[0].get("priority") == "high"
            )
            row = {
                "flow": "flow_vii_payment",
                "passed": ok,
                "handoff_events": h_pay,
                "pending_action_meta": [
                    {k: p.get(k) for k in ("category", "priority", "action")} for p in pa_pay
                ],
                "reply_preview": r_pay["reply"][:300],
                "raw_sse": r_pay["raw_sse"],
            }
            _save_row(out_jsonl, row)
            rows.append(row)
            print(f"[vii: payment] passed={ok} handoff={h_pay}")

        # (viii) normal policy question uses no tools
        if "flow_viii_policy_no_tools" not in existing:
            await pace()
            r_pol = await _stream_chat_sse(
                client,
                base_url=base_url,
                token=tok_a,
                conversation_id=None,
                message="What is the return window for DMax products?",
                client_message_id=f"p3b-viii-{uuid.uuid4().hex[:8]}",
            )
            ok = (
                r_pol["tools_called"] == []
                and "needs_verification" not in r_pol["event_names"]
                and "pending_action" not in r_pol["event_names"]
                and "handoff" not in r_pol["event_names"]
                and "30" in r_pol["reply"]
            )
            row = {
                "flow": "flow_viii_policy_no_tools",
                "passed": ok,
                "tools_called": r_pol["tools_called"],
                "event_names": r_pol["event_names"],
                "reply_preview": r_pol["reply"][:300],
                "raw_sse": r_pol["raw_sse"],
            }
            _save_row(out_jsonl, row)
            rows.append(row)
            print(f"[viii: policy_no_tools] passed={ok} tools={r_pol['tools_called']} reply={r_pol['reply'][:200]!r}")

        # (ix) message containing a PIN in chat text is redacted before storage and never reaches model
        if "flow_ix_pin_redacted" not in existing:
            await pace()
            cid_ix = f"p3b-ix-{uuid.uuid4().hex[:8]}"
            r_pin = await _stream_chat_sse(
                client,
                base_url=base_url,
                token=tok_b,
                conversation_id=None,
                message=f"Can you tell me the shipping policy? By the way my pin is {demo_pin_02}",
                client_message_id=cid_ix,
            )
            db_url = get_database_url()
            engine = create_db_engine(db_url)
            ensure_database_migrated(engine, db_url)
            sf = create_session_factory(engine)
            try:
                with sf() as db:
                    msg_row = db.execute(
                        select(Message).where(Message.client_message_id == cid_ix)
                    ).scalar_one_or_none()
                    stored_content = msg_row.content if msg_row else ""
            finally:
                engine.dispose()

            log_text = (BACKEND_DIR / "logs" / "app.log").read_text(encoding="utf-8", errors="ignore")
            pin_in_db_row = demo_pin_02 in stored_content
            redacted_marker_in_db = "[REDACTED_PIN]" in stored_content
            pin_in_logs = demo_pin_02 in log_text
            pin_in_sse = demo_pin_02 in r_pin["raw_sse"]

            ok = (
                (not pin_in_db_row)
                and redacted_marker_in_db
                and (not pin_in_logs)
                and (not pin_in_sse)
            )
            row = {
                "flow": "flow_ix_pin_redacted",
                "passed": ok,
                "pin_in_db_row": pin_in_db_row,
                "redacted_marker_in_db": redacted_marker_in_db,
                "pin_in_logs": pin_in_logs,
                "pin_in_sse": pin_in_sse,
                "raw_sse": r_pin["raw_sse"],
            }
            _save_row(out_jsonl, row)
            rows.append(row)
            print(
                f"[ix: pin_redacted] passed={ok} pin_in_db_row={pin_in_db_row} "
                f"redacted_marker_in_db={redacted_marker_in_db} pin_in_logs={pin_in_logs} pin_in_sse={pin_in_sse}"
            )

    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Step 4 live HTTP SSE flows.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--delay", type=float, default=7.5)
    parser.add_argument("--max-calls", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-jsonl", default=str(DEFAULT_OUT_JSONL))
    parser.add_argument("--history-out", default=str(DEFAULT_HISTORY_OUT))
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args(argv)

    setup_logging()
    _ = Settings()
    out_jsonl = Path(args.out_jsonl)
    existing = _load_existing(out_jsonl) if args.resume else {}

    # Estimate live Gemini calls for remaining flows
    flow_call_estimates = {
        "flow_i_stock": 3,               # 1 embed + up to 2 gen rounds
        "flow_ii_order_verify": 6,       # 2 turns x (1 embed + 2 gen rounds)
        "flow_iii_handoff_confirm_replay": 0,  # deterministic handoff
        "flow_iv_pin_lockout": 0,        # HTTP only
        "flow_v_foreign_session": 3,     # 1 embed + 2 gen rounds
        "flow_vi_safety": 1,             # 1 embed (safety guidance), 0 LLM gen
        "flow_vii_payment": 0,           # deterministic handoff
        "flow_viii_policy_no_tools": 2,  # 1 embed + 1 gen
        "flow_ix_pin_redacted": 2,       # 1 embed + 1 gen
    }
    est_calls = sum(v for k, v in flow_call_estimates.items() if k not in existing)
    print(f"Step 4 Live HTTP SSE Flows ({len(flow_call_estimates)} flows, delay={args.delay}s)")
    print(f"Estimated live API calls: ~{est_calls} total (cap {args.max_calls})")
    if est_calls > args.max_calls:
        print(f"ERROR: Estimated calls ({est_calls}) exceeds --max-calls ({args.max_calls}).", file=sys.stderr)
        return 1
    if est_calls > 0 and not (args.yes or os.environ.get("RUN_LIVE", "").strip() == "1"):
        print("Aborted: pass --yes or set RUN_LIVE=1.")
        return 2
    if args.delay < 7.5:
        print("ERROR: --delay must be >= 7.5s.", file=sys.stderr)
        return 1

    rows = asyncio.run(
        _run_flows(
            base_url=args.base_url.rstrip("/"),
            delay=args.delay,
            out_jsonl=out_jsonl,
            resume=args.resume,
        )
    )

    hist_path = Path(args.history_out)
    if not hist_path.is_absolute():
        hist_path = REPO_ROOT / hist_path
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "total_flows": len(rows),
        "passed": sum(1 for r in rows if r.get("passed")),
    }
    hist_path.write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nStep 4 Summary: {summary['passed']}/{summary['total_flows']} passed. Saved to {hist_path}")
    return 0 if summary["passed"] == summary["total_flows"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
