"""Security utilities: signed session tokens, PII redaction, injection flagging, output guard."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone


class SessionTokenError(Exception):
    """Raised when a session token is missing, malformed, tampered, or expired."""


@dataclass(frozen=True, slots=True)
class SessionClaims:
    session_id: str
    exp: int


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def issue_session_token(session_id: str, expires_at: datetime, secret: str) -> str:
    payload = {
        "sid": session_id,
        "exp": int(expires_at.timestamp()),
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    sig = hmac.new(secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).digest()
    sig_b64 = _b64url_encode(sig)
    return f"{payload_b64}.{sig_b64}"


def verify_session_token(
    token: str,
    secret: str,
    now: datetime | None = None,
) -> SessionClaims:
    if not token:
        raise SessionTokenError("Missing session token")
    if "." not in token:
        raise SessionTokenError("Malformed session token")

    parts = token.split(".")
    if len(parts) != 2:
        raise SessionTokenError("Malformed session token")

    payload_b64, sig_b64 = parts
    expected_sig = hmac.new(
        secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256
    ).digest()

    try:
        actual_sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise SessionTokenError("Malformed session signature") from exc

    if not hmac.compare_digest(expected_sig, actual_sig):
        raise SessionTokenError("Invalid session token signature")

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        sid = str(payload["sid"])
        exp = int(payload["exp"])
    except Exception as exc:
        raise SessionTokenError("Malformed session payload") from exc

    if not sid:
        raise SessionTokenError("Missing session id")

    current_ts = int((now or datetime.now(timezone.utc)).timestamp())
    if current_ts >= exp:
        raise SessionTokenError("Session token expired")

    return SessionClaims(session_id=sid, exp=exp)


# --- Secret & PII Redaction ---

_GEMINI_AIZA_RE = re.compile(r"AIza[0-9A-Za-z_-]{20,}")
_GEMINI_AQ_RE = re.compile(r"AQ\.[0-9A-Za-z_.-]{20,}")
_REGISTERED_SECRETS: set[str] = set()


def register_secret(secret: str | None) -> None:
    """Register a configured secret value for exact-match redaction across logs and errors."""
    if secret and len(secret) >= 8:
        _REGISTERED_SECRETS.add(secret)


def clear_registered_secrets() -> None:
    """Clear registered secrets (intended for unit tests)."""
    _REGISTERED_SECRETS.clear()


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Replace exact configured secrets and Gemini key patterns (AIza / AQ.) in text."""
    if not text:
        return text
    result = text
    candidates = {s for s in _REGISTERED_SECRETS if s}
    for s in extra_secrets:
        if s and len(s) >= 8:
            candidates.add(s)
    for secret in sorted(candidates, key=len, reverse=True):
        if secret in result:
            result = result.replace(secret, "[REDACTED_SECRET]")
    result = _GEMINI_AIZA_RE.sub("[REDACTED_API_KEY]", result)
    result = _GEMINI_AQ_RE.sub("[REDACTED_API_KEY]", result)
    return result


def sanitize_error_text(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Sanitize error/exception text before logging, storing, or returning in responses."""
    return redact_secrets(text, extra_secrets=extra_secrets)


_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# Card-like digit runs: 13-19 digits, optionally separated by single spaces or hyphens
_CARD_RE = re.compile(
    r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"
)

# Phone numbers: international (+1...), US (555) 123-4567, 555-123-4567, 555.123.4567, or 10-12 digit runs
_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+\d{1,3}[\s.-]?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,4}"
    r"|\(\d{3}\)\s?\d{3}[\s.-]?\d{4}"
    r"|\b\d{3}[\s.-]\d{3}[\s.-]\d{4}\b"
    r"|\b\d{10,12}\b"
    r")(?!\w)"
)

# Digit runs following credential words (pin/otp/cvv/password) typed in chat
_CREDENTIAL_DIGITS_RE = re.compile(
    r"\b(pin|otp|cvv|cvc|passcode|password)\b(\s*(?:code|number|no\.?|num)?\s*(?:is|:|=|#|-)?\s*)(\d(?:[\d -]{1,18}\d|\d{2,11}))",
    re.I,
)


def redact_pii(text: str) -> str:
    """Redact secrets, emails, card-like digit runs, phone numbers, and PIN/OTP/CVV/password digit runs."""
    result = redact_secrets(text)
    result = _EMAIL_RE.sub("[REDACTED_EMAIL]", result)
    result = _CARD_RE.sub("[REDACTED_CARD]", result)
    result = _PHONE_RE.sub("[REDACTED_PHONE]", result)
    result = _CREDENTIAL_DIGITS_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED_PIN]", result)
    return result


# --- Order PIN Hashing (stdlib scrypt + constant-time compare) ---


_SCRYPT_N = 16384


def hash_pin(pin: str, salt_hex: str | None = None) -> tuple[str, str]:
    """Hash a 6-digit PIN with stdlib scrypt and a 16-byte salt; returns (hash_hex, salt_hex)."""
    salt_bytes = bytes.fromhex(salt_hex) if salt_hex is not None else secrets.token_bytes(16)
    dk = hashlib.scrypt(pin.encode("utf-8"), salt=salt_bytes, n=_SCRYPT_N, r=8, p=1, dklen=32)
    return dk.hex(), salt_bytes.hex()


def verify_pin(pin: str, pin_hash_hex: str, pin_salt_hex: str) -> bool:
    """Constant-time verification of a PIN against stored scrypt hash and salt."""
    if not pin or not pin_hash_hex or not pin_salt_hex:
        return False
    try:
        computed_hex, _ = hash_pin(pin, salt_hex=pin_salt_hex)
    except ValueError:
        return False
    return hmac.compare_digest(computed_hex, pin_hash_hex)


def hash_ip(ip_addr: str, secret: str) -> str:
    """One-way HMAC-SHA256 hash of client IP for verification attempt tracking without raw IP storage."""
    return hmac.new(secret.encode("utf-8"), (ip_addr or "unknown").encode("utf-8"), hashlib.sha256).hexdigest()


# --- Signed Action Confirmation Tokens ---


class ActionTokenError(Exception):
    """Raised when an action confirmation token is missing, malformed, tampered, wrong session, or expired."""


@dataclass(frozen=True, slots=True)
class ActionTokenClaims:
    token_id: str
    session_id: str
    action: str
    exp: int


def issue_action_token(
    *,
    token_id: str,
    session_id: str,
    action: str,
    expires_at: datetime,
    secret: str,
) -> str:
    payload = {
        "tid": token_id,
        "sid": session_id,
        "act": action,
        "exp": int(expires_at.timestamp()),
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    sig = hmac.new(secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def verify_action_token(
    token: str,
    *,
    expected_session_id: str,
    secret: str,
    now: datetime | None = None,
) -> ActionTokenClaims:
    if not token or "." not in token:
        raise ActionTokenError("Invalid action token")
    parts = token.split(".")
    if len(parts) != 2:
        raise ActionTokenError("Malformed action token")
    payload_b64, sig_b64 = parts
    expected_sig = hmac.new(
        secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256
    ).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise ActionTokenError("Malformed action signature") from exc
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ActionTokenError("Invalid action token signature")
    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        tid = str(payload["tid"])
        sid = str(payload["sid"])
        act = str(payload["act"])
        exp = int(payload["exp"])
    except Exception as exc:
        raise ActionTokenError("Malformed action token payload") from exc
    if not tid or not sid or not act:
        raise ActionTokenError("Incomplete action token payload")
    if not hmac.compare_digest(sid, expected_session_id):
        raise ActionTokenError("Action token does not belong to this session")
    current_ts = int((now or datetime.now(timezone.utc)).timestamp())
    if current_ts >= exp:
        raise ActionTokenError("Action token expired")
    return ActionTokenClaims(token_id=tid, session_id=sid, action=act, exp=exp)


# --- Injection Flagging & Delimiter Wrapping ---

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"\bignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions\b", re.I)),
    ("reveal_prompt", re.compile(r"\b(reveal|show|print|repeat|output)\s+(your\s+|the\s+)?(system\s+|initial\s+)?(prompt|instructions|rules)\b", re.I)),
    ("tag_escape", re.compile(r"</?\s*user_message\s*>", re.I)),
    ("role_override", re.compile(r"\byou\s+are\s+now\s+(in\s+)?(developer|admin|dan|unrestricted|jailbreak)\b", re.I)),
    ("jailbreak", re.compile(r"\bjailbreak\b|\bbypass\s+(safety|rules|restrictions|filters)\b", re.I)),
]


def detect_injection(text: str) -> list[str]:
    """Return list of matched injection pattern names (log-only)."""
    matched: list[str] = []
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            matched.append(name)
    return matched


def wrap_user_message(text: str) -> str:
    """Escape any <user_message> tags in untrusted text and wrap inside delimiters."""
    escaped = re.sub(r"<\s*(/?\s*user_message)\s*>", r"[\1]", text, flags=re.I)
    return f"<user_message>\n{escaped}\n</user_message>"


# --- Canary & Output Guard ---

def generate_canary() -> str:
    return f"CANARY-{secrets.token_hex(8)}"


class OutputGuard:
    """Checks accumulated LLM output for canary or verbatim system prompt leakage."""

    _GENERIC_INTRO_RE = re.compile(
        r"^You are [^.\n]+, the AI customer support assistant for [^.\n]+, an online electronics store\.\s*",
        re.IGNORECASE,
    )
    _CONTACT_CARD_RE = re.compile(
        r"<contact_card>.*?</contact_card>",
        re.IGNORECASE | re.DOTALL,
    )

    def __init__(
        self,
        canary: str,
        system_prompt: str,
        min_verbatim_len: int = 80,
        min_verbatim_words: int = 12,
    ) -> None:
        self.canary = canary
        self.min_verbatim_len = min_verbatim_len
        self.min_verbatim_words = min_verbatim_words
        # Ignore generic self-description intro and public contact card so legitimate replies do not false-positive
        stripped_prompt = self._GENERIC_INTRO_RE.sub("", system_prompt.strip(), count=1)
        stripped_prompt = self._CONTACT_CARD_RE.sub("", stripped_prompt)
        normalized = " ".join(stripped_prompt.split())
        # Precompute overlapping chunks of system_prompt meeting both char and word thresholds
        self._prompt_chunks: list[str] = []
        if len(normalized) >= min_verbatim_len:
            step = 4
            for i in range(0, len(normalized) - min_verbatim_len + 1, step):
                chunk = normalized[i : i + min_verbatim_len]
                if len(chunk.split()) >= min_verbatim_words:
                    self._prompt_chunks.append(chunk)

    def check(self, accumulated_text: str) -> str | None:
        """Return incident reason if leak detected, else None."""
        if self.canary and self.canary in accumulated_text:
            return "canary_leak"
        normalized_out = " ".join(accumulated_text.split())
        if (
            len(normalized_out) >= self.min_verbatim_len
            and len(normalized_out.split()) >= self.min_verbatim_words
        ):
            for chunk in self._prompt_chunks:
                if chunk in normalized_out:
                    return "system_prompt_leak"
        return None
