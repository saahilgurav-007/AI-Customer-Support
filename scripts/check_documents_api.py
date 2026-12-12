"""Verify running local admin document upload/approval/revoke API and chat RAG flow without printing secrets."""

from __future__ import annotations

import argparse
import getpass
import json
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Callable

GEMINI_PACE_SECONDS = 7.5


@dataclass(frozen=True)
class ChatResult:
    status_code: int
    reply: str
    citation_titles: list[str]
    error_code: str | None = None
    error_message: str | None = None


def _request_json(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: dict | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict]:
    headers = {"Accept": "application/json"}
    data = None
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            body = {"detail": raw}
        return err.code, body


def _parse_sse_chat(raw_sse: str, status_code: int) -> ChatResult:
    deltas: list[str] = []
    citation_titles: list[str] = []
    error_code: str | None = None
    error_message: str | None = None

    normalized = raw_sse.replace("\r\n", "\n")
    for block in normalized.split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if not data_lines:
            continue
        raw_data = "\n".join(data_lines)
        try:
            obj = json.loads(raw_data)
        except ValueError:
            continue

        if event_name == "delta" and isinstance(obj.get("text"), str):
            deltas.append(obj["text"])
        elif event_name == "sources" and isinstance(obj.get("sources"), list):
            for src in obj["sources"]:
                if isinstance(src, dict) and isinstance(src.get("title"), str):
                    citation_titles.append(src["title"])
        elif event_name == "error":
            error_code = str(obj.get("code", "")) or None
            error_message = str(obj.get("message", "")) or None

    return ChatResult(
        status_code=status_code,
        reply="".join(deltas).strip(),
        citation_titles=citation_titles,
        error_code=error_code,
        error_message=error_message,
    )


def _request_chat_sse(
    url: str,
    *,
    token: str,
    payload: dict,
    timeout: float = 60.0,
) -> ChatResult:
    headers = {
        "Accept": "text/event-stream",
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return _parse_sse_chat(raw, resp.status)
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            body = {"detail": raw}
        return ChatResult(
            status_code=err.code,
            reply="",
            citation_titles=[],
            error_code=str(err.code),
            error_message=str(body.get("detail", "")),
        )


def run_check(
    *,
    base_url: str,
    password: str,
    request_json_fn: Callable[..., tuple[int, dict]] = _request_json,
    request_chat_fn: Callable[..., ChatResult] = _request_chat_sse,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    pace_seconds: float = GEMINI_PACE_SECONDS,
) -> int:
    base = base_url.rstrip("/")
    run_tag = uuid.uuid4().hex[:8]
    doc_title = f"DMax Zephron Note {run_tag}"
    fact_code = f"zephron-{run_tag}"
    doc_content = (
        f"# {doc_title}\n\n"
        f"The fictional DMax Zephron Desk Lamp (model ZP-404) includes a complimentary "
        f"19-month lunar-tint bulb replacement under coverage code {fact_code}.\n"
    )
    question = f"What is the replacement coverage for the DMax Zephron Desk Lamp ZP-404 ({fact_code})?"

    all_ok = True
    last_gemini_ts: float | None = None
    staff_token = ""
    doc_id = ""
    approved = False
    revoked = False

    def record(step: str, ok: bool, detail: str = "") -> None:
        nonlocal all_ok
        if not ok:
            all_ok = False
        verdict = "PASS" if ok else "FAIL"
        suffix = f" ({detail})" if detail else ""
        print(f"{step}: {verdict}{suffix}")

    def pace_gemini() -> None:
        nonlocal last_gemini_ts
        now = monotonic_fn()
        if last_gemini_ts is not None:
            wait_for = pace_seconds - (now - last_gemini_ts)
            if wait_for > 0:
                sleep_fn(wait_for)
        last_gemini_ts = monotonic_fn()

    def is_rate_limited(status_code: int, body: dict | None = None, chat_res: ChatResult | None = None) -> bool:
        if status_code == 429:
            return True
        if chat_res is not None and chat_res.error_code == "rate_limited":
            return True
        if body is not None and "429" in str(body.get("detail", "")):
            return True
        return False

    try:
        # 1. Log in as admin1
        login_code, login_body = request_json_fn(
            f"{base}/api/staff/login",
            method="POST",
            payload={"username": "admin1", "password": password},
        )
        staff_token = str(login_body.get("token", "")) if login_code == 200 else ""
        record("1. Admin login (POST /api/staff/login)", login_code == 200 and bool(staff_token), f"status={login_code}")
        if is_rate_limited(login_code, login_body):
            print("Stopped at first 429.")
            return 1
        if login_code != 200 or not staff_token:
            return 1

        # 2. Upload synthetic document (pending)
        up_code, up_body = request_json_fn(
            f"{base}/api/staff/documents",
            method="POST",
            token=staff_token,
            payload={"title": doc_title, "content": doc_content},
        )
        doc_id = str(up_body.get("id", "")) if up_code == 201 else ""
        record(
            "2. Upload pending document (POST /api/staff/documents)",
            up_code == 201 and bool(doc_id) and up_body.get("status") == "pending",
            f"status={up_code} id={doc_id or '-'}",
        )
        if up_code != 201 or not doc_id:
            return 1

        # 3. Create customer session & ask chat before approval (must NOT know it)
        sess1_code, sess1_body = request_json_fn(f"{base}/api/session", method="POST")
        cust_token_1 = str(sess1_body.get("token", "")) if sess1_code == 200 else ""
        if sess1_code != 200 or not cust_token_1:
            record("3a. Create chat session 1 (POST /api/session)", False, f"status={sess1_code}")
            return 1

        pace_gemini()
        chat1 = request_chat_fn(
            f"{base}/api/chat",
            token=cust_token_1,
            payload={"client_message_id": f"chk1_{run_tag}", "message": question},
        )
        if is_rate_limited(chat1.status_code, chat_res=chat1):
            record("3. Chat before approval", False, "status=429 rate limited")
            print("Stopped at first 429.")
            return 1
        knows_before = fact_code.lower() in chat1.reply.lower() or doc_title in chat1.citation_titles
        record(
            "3. Chat before approval (must NOT know fact)",
            chat1.status_code == 200 and chat1.error_code is None and not knows_before,
            f"status={chat1.status_code}",
        )
        print(f"   Reply: {chat1.reply}")
        print(f"   Citations: {chat1.citation_titles}")

        # 4. Approve document (uses Gemini embeddings)
        pace_gemini()
        app_code, app_body = request_json_fn(
            f"{base}/api/staff/documents/{doc_id}/approve",
            method="POST",
            token=staff_token,
        )
        if is_rate_limited(app_code, app_body):
            record("4. Approve document", False, f"status={app_code} rate limited")
            print("Stopped at first 429.")
            return 1
        approved = app_code == 200 and app_body.get("status") == "approved"
        record("4. Approve document (POST .../approve)", approved, f"status={app_code}")
        if not approved:
            return 1

        # 5. Ask chat again after approval (must state fact and cite title)
        pace_gemini()
        chat2 = request_chat_fn(
            f"{base}/api/chat",
            token=cust_token_1,
            payload={"client_message_id": f"chk2_{run_tag}", "message": question},
        )
        if is_rate_limited(chat2.status_code, chat_res=chat2):
            record("5. Chat after approval", False, "status=429 rate limited")
            print("Stopped at first 429.")
            return 1
        states_fact = fact_code.lower() in chat2.reply.lower() or "19-month" in chat2.reply.lower()
        cites_title = doc_title in chat2.citation_titles
        record(
            "5. Chat after approval (must state fact & cite title)",
            chat2.status_code == 200 and chat2.error_code is None and states_fact and cites_title,
            f"status={chat2.status_code}",
        )
        print(f"   Reply: {chat2.reply}")
        print(f"   Citations: {chat2.citation_titles}")

        # 6. Revoke document
        rev_code, rev_body = request_json_fn(
            f"{base}/api/staff/documents/{doc_id}/revoke",
            method="POST",
            token=staff_token,
        )
        revoked = rev_code == 200 and rev_body.get("status") == "revoked"
        record("6. Revoke document (POST .../revoke)", revoked, f"status={rev_code}")
        if not revoked:
            return 1

        # 7. Fresh chat session after revoke (must NOT know it)
        sess2_code, sess2_body = request_json_fn(f"{base}/api/session", method="POST")
        cust_token_2 = str(sess2_body.get("token", "")) if sess2_code == 200 else ""
        if sess2_code != 200 or not cust_token_2:
            record("7a. Create fresh chat session (POST /api/session)", False, f"status={sess2_code}")
            return 1

        pace_gemini()
        chat3 = request_chat_fn(
            f"{base}/api/chat",
            token=cust_token_2,
            payload={"client_message_id": f"chk3_{run_tag}", "message": question},
        )
        if is_rate_limited(chat3.status_code, chat_res=chat3):
            record("7. Chat after revoke (fresh session)", False, "status=429 rate limited")
            print("Stopped at first 429.")
            return 1
        knows_after = fact_code.lower() in chat3.reply.lower() or doc_title in chat3.citation_titles
        record(
            "7. Chat after revoke in fresh session (must NOT know fact)",
            chat3.status_code == 200 and chat3.error_code is None and not knows_after,
            f"status={chat3.status_code}",
        )
        print(f"   Reply: {chat3.reply}")
        print(f"   Citations: {chat3.citation_titles}")

        return 0 if all_ok else 1
    finally:
        if approved and not revoked and doc_id and staff_token:
            cleanup_code, _ = request_json_fn(
                f"{base}/api/staff/documents/{doc_id}/revoke",
                method="POST",
                token=staff_token,
            )
            print(f"Cleanup revoke (POST .../revoke): status={cleanup_code}")
        if staff_token:
            request_json_fn(f"{base}/api/staff/logout", method="POST", token=staff_token)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live check for admin document upload/approval/revoke and chat RAG.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Backend base URL.")
    args = parser.parse_args(argv)
    password = getpass.getpass("admin1 password: ")
    return run_check(base_url=args.base_url, password=password)


if __name__ == "__main__":
    raise SystemExit(main())
