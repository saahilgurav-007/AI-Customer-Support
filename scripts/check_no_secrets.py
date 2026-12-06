"""Scan tracked files and staged changes for configured secrets or Gemini API key patterns.

Prints only file names and True/False (True = secret detected, False = clean), never matched text.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_ENV = REPO_ROOT / "backend" / ".env"

_AIZA_RE = re.compile(r"AIza[0-9A-Za-z_-]{20,}")
_AQ_RE = re.compile(r"AQ\.[0-9A-Za-z_.-]{20,}")
_FAKE_MARKERS = ("FAKE", "DUMMY", "EXAMPLE", "PLACEHOLDER")
_SECRET_KEY_NAMES = ("GEMINI_API_KEY", "SESSION_SECRET")


def _clean_value(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    return s


def load_env_secrets(env_path: Path = BACKEND_ENV) -> list[str]:
    """Load exact secret values from backend/.env without printing them."""
    if not env_path.exists():
        return []
    secrets: list[str] = []
    raw_text = env_path.read_text(encoding="utf-8-sig", errors="ignore")
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        key_name = key.strip()
        cleaned = _clean_value(val)
        if not cleaned or len(cleaned) < 8:
            continue
        if key_name in _SECRET_KEY_NAMES or any(
            tok in key_name.upper() for tok in ("KEY", "SECRET", "TOKEN", "PASSWORD")
        ):
            secrets.append(cleaned)
    return secrets


def text_has_secret(text: str, exact_secrets: list[str]) -> bool:
    """Return True if text contains any exact secret or non-placeholder Gemini key pattern."""
    for secret in exact_secrets:
        if secret in text:
            return True
    for pattern in (_AIZA_RE, _AQ_RE):
        for match in pattern.finditer(text):
            token = match.group(0).upper()
            if not any(marker in token for marker in _FAKE_MARKERS):
                return True
    return False


def _git_paths(args: list[str]) -> list[str]:
    res = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        return []
    return [p for p in res.stdout.decode("utf-8", errors="ignore").split("\0") if p]


def _git_staged_diff() -> str:
    res = subprocess.run(
        ["git", "diff", "--cached", "--no-color"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        return ""
    return res.stdout.decode("utf-8", errors="ignore")


def main() -> int:
    exact_secrets = load_env_secrets()
    tracked = _git_paths(["ls-files", "-z"])
    staged = _git_paths(["diff", "--cached", "--name-only", "-z"])
    targets = sorted(set(tracked) | set(staged))

    any_found = False
    for rel_path in targets:
        file_path = REPO_ROOT / rel_path
        if not file_path.is_file():
            continue
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        found = text_has_secret(content, exact_secrets)
        if found:
            any_found = True
        print(f"{rel_path}: {found}")

    staged_diff = _git_staged_diff()
    if staged_diff:
        diff_found = text_has_secret(staged_diff, exact_secrets)
        if diff_found:
            any_found = True
        print(f"<staged-diff>: {diff_found}")

    return 1 if any_found else 0


if __name__ == "__main__":
    raise SystemExit(main())
