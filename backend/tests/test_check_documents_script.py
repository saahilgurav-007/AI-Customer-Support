"""Mock-only unit tests for scripts/check_documents_api.py (no live API calls)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.check_documents_api import ChatResult, _parse_sse_chat, run_check


def test_parse_sse_chat_extracts_reply_and_citations():
    raw = (
        'event: meta\ndata: {"conversation_id":"c1"}\n\n'
        'event: sources\ndata: {"sources":[{"n":1,"doc_id":"upl_1","title":"Doc A","section":"Main"}]}\n\n'
        'event: delta\ndata: {"text":"Hello "}\n\n'
        'event: delta\ndata: {"text":"world [S1]."}\n\n'
        'event: done\ndata: {"status":"complete"}\n\n'
    )
    res = _parse_sse_chat(raw, 200)
    assert res.status_code == 200
    assert res.reply == "Hello world [S1]."
    assert res.citation_titles == ["Doc A"]
    assert res.error_code is None


def test_run_check_happy_path_pacing_and_secret_redaction(capsys):
    secret_pw = "SuperSecretAdminPw99!"
    staff_tok = "dmax_staff_SECRETTOKEN123"
    cust_tok_1 = "cust_tok_1"
    cust_tok_2 = "cust_tok_2"

    uploaded: dict[str, str] = {}
    session_counter = 0
    chat_counter = 0
    sleeps: list[float] = []
    clock = [100.0]

    def fake_monotonic() -> float:
        return clock[0]

    def fake_sleep(secs: float) -> None:
        sleeps.append(secs)
        clock[0] += secs

    def fake_request_json(url: str, *, method: str = "GET", token: str | None = None, payload: dict | None = None):
        nonlocal session_counter
        if url.endswith("/api/staff/login"):
            assert payload == {"username": "admin1", "password": secret_pw}
            return 200, {"token": staff_tok}
        if url.endswith("/api/staff/documents") and method == "POST":
            assert token == staff_tok
            uploaded["title"] = payload["title"]
            uploaded["content"] = payload["content"]
            return 201, {"id": "upl_abc123", "status": "pending"}
        if url.endswith("/api/session"):
            session_counter += 1
            return 200, {"token": cust_tok_1 if session_counter == 1 else cust_tok_2}
        if url.endswith("/api/staff/documents/upl_abc123/approve"):
            assert token == staff_tok
            return 200, {"id": "upl_abc123", "status": "approved"}
        if url.endswith("/api/staff/documents/upl_abc123/revoke"):
            assert token == staff_tok
            return 200, {"id": "upl_abc123", "status": "revoked"}
        if url.endswith("/api/staff/logout"):
            return 200, {"status": "logged_out"}
        raise AssertionError(f"Unexpected call: {method} {url}")

    def fake_request_chat(url: str, *, token: str, payload: dict) -> ChatResult:
        nonlocal chat_counter
        chat_counter += 1
        if chat_counter == 1:
            assert token == cust_tok_1
            return ChatResult(status_code=200, reply="I don't have information about that.", citation_titles=[])
        if chat_counter == 2:
            assert token == cust_tok_1
            return ChatResult(
                status_code=200,
                reply="It includes 19-month lunar-tint bulb replacement [S1].",
                citation_titles=[uploaded["title"]],
            )
        assert token == cust_tok_2
        return ChatResult(status_code=200, reply="I don't have information about that.", citation_titles=[])

    rc = run_check(
        base_url="http://127.0.0.1:8000",
        password=secret_pw,
        request_json_fn=fake_request_json,
        request_chat_fn=fake_request_chat,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_monotonic,
        pace_seconds=7.5,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert len(sleeps) == 3  # between 4 Gemini calls: chat1 -> approve -> chat2 -> chat3
    assert all(s >= 7.5 for s in sleeps)
    assert secret_pw not in out
    assert staff_tok not in out
    assert cust_tok_1 not in out
    assert cust_tok_2 not in out
    assert "FAIL" not in out


def test_run_check_stops_on_429_and_revokes_if_after_approval(capsys):
    calls: list[str] = []

    def fake_request_json(url: str, *, method: str = "GET", token: str | None = None, payload: dict | None = None):
        calls.append(f"{method} {url}")
        if url.endswith("/api/staff/login"):
            return 200, {"token": "staff_tok"}
        if url.endswith("/api/staff/documents") and method == "POST":
            return 201, {"id": "upl_999", "status": "pending"}
        if url.endswith("/api/session"):
            return 200, {"token": "cust_tok"}
        if url.endswith("/api/staff/documents/upl_999/approve"):
            return 200, {"id": "upl_999", "status": "approved"}
        if url.endswith("/api/staff/documents/upl_999/revoke"):
            return 200, {"id": "upl_999", "status": "revoked"}
        if url.endswith("/api/staff/logout"):
            return 200, {"status": "logged_out"}
        raise AssertionError(f"Unexpected: {method} {url}")

    chat_n = 0

    def fake_request_chat(url: str, *, token: str, payload: dict) -> ChatResult:
        nonlocal chat_n
        chat_n += 1
        if chat_n == 1:
            return ChatResult(status_code=200, reply="Unknown.", citation_titles=[])
        # Second chat (after approval) hits 429 -> must stop immediately with no retry and still revoke!
        return ChatResult(status_code=429, reply="", citation_titles=[], error_code="429", error_message="Rate limit")

    rc = run_check(
        base_url="http://127.0.0.1:8000",
        password="pw",
        request_json_fn=fake_request_json,
        request_chat_fn=fake_request_chat,
        sleep_fn=lambda _: None,
        monotonic_fn=lambda: 0.0,
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert chat_n == 2  # no retry on 429
    assert "Stopped at first 429." in out
    assert "POST http://127.0.0.1:8000/api/staff/documents/upl_999/revoke" in calls
