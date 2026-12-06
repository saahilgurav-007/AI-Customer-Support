"""Verify GEMINI_API_KEY from Settings with one minimal authenticated API call."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from google import genai  # noqa: E402

from app.config import Settings  # noqa: E402
from app.llm.gemini import is_auth_error, is_rate_limit_error  # noqa: E402
from app.security import register_secret  # noqa: E402


def classify_key_type(key: str) -> str:
    if key.startswith("AIza"):
        return "AIza"
    if key.startswith("AQ."):
        return "AQ."
    return "unknown"


def classify_error(exc: Exception) -> str:
    if is_auth_error(exc):
        return "auth_failed"
    if is_rate_limit_error(exc):
        return "quota_429"
    msg = str(exc).lower()
    if isinstance(exc, (TimeoutError, OSError, ConnectionError)) or any(
        tok in msg for tok in ("timeout", "timed out", "connection", "network", "dns")
    ):
        return "network"
    return "other"


def main() -> int:
    try:
        settings = Settings()  # type: ignore[call-arg]
    except Exception as exc:
        print(f"ERROR: Failed to load Settings: {exc}", file=sys.stderr)
        return 1

    api_key = settings.GEMINI_API_KEY
    register_secret(api_key)
    key_type = classify_key_type(api_key)
    print(f"Key length: {len(api_key)}, TYPE: {key_type}")

    client = genai.Client(api_key=api_key)
    try:
        next(iter(client.models.list(config={"page_size": 1})), None)
    except Exception as exc:
        category = classify_error(exc)
        print(category)
        if category == "auth_failed":
            print("Hints:")
            print('  - Re-copy the key using the "Copy key" button in Google AI Studio')
            print("  - Remove any surrounding quotes or spaces in backend/.env")
            print("  - Upgrade the SDK: pip install -U google-genai")
            print("  - Create a new API key if the current key was revoked or suspended")
        return 1

    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
