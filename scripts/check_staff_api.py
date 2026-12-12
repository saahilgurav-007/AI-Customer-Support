"""Verify running local staff API endpoints without printing secrets or tokens."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
import urllib.error
import urllib.request


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: dict | None = None,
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
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            body = {}
        return err.code, body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check local staff API endpoints.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Backend base URL.")
    args = parser.parse_args(argv)
    base = args.base_url.rstrip("/")

    username = input("Username: ").strip()
    password = getpass.getpass("Password: ")

    all_ok = True

    def record(name: str, status_code: int, expected: int) -> None:
        nonlocal all_ok
        ok = status_code == expected
        if not ok:
            all_ok = False
        verdict = "PASS" if ok else "FAIL"
        print(f"{name}: status={status_code} expected={expected} {verdict}")

    login_code, login_body = _request(
        f"{base}/api/staff/login",
        method="POST",
        payload={"username": username, "password": password},
    )
    record("POST /api/staff/login", login_code, 200)
    token = str(login_body.get("token", ""))
    if login_code != 200 or not token:
        return 1

    me_code, me_body = _request(f"{base}/api/staff/me", method="GET", token=token)
    record("GET /api/staff/me", me_code, 200)
    role = str(me_body.get("role", ""))

    tickets_code, _ = _request(f"{base}/api/staff/tickets", method="GET", token=token)
    record("GET /api/staff/tickets", tickets_code, 200)

    expected_audit = 200 if role == "admin" else 403
    audit_code, _ = _request(f"{base}/api/staff/audit", method="GET", token=token)
    record("GET /api/staff/audit", audit_code, expected_audit)

    logout_code, _ = _request(f"{base}/api/staff/logout", method="POST", token=token)
    record("POST /api/staff/logout", logout_code, 200)

    revoked_code, _ = _request(f"{base}/api/staff/me", method="GET", token=token)
    record("GET /api/staff/me (after logout)", revoked_code, 401)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
