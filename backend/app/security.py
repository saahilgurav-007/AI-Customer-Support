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


# --- Staff Password Hashing & Opaque Session Tokens ---

_STAFF_SCRYPT_N = 16384
_STAFF_SCRYPT_R = 8
_STAFF_SCRYPT_P = 5


def hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    """Hash a staff password with production-strength stdlib scrypt and store parameters."""
    salt_bytes = bytes.fromhex(salt_hex) if salt_hex is not None else secrets.token_bytes(16)
    n, r, p = _STAFF_SCRYPT_N, _STAFF_SCRYPT_R, _STAFF_SCRYPT_P
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt_bytes,
        n=n,
        r=r,
        p=p,
        dklen=32,
    )
    return f"scrypt$n={n},r={r},p={p}${dk.hex()}", salt_bytes.hex()


def _parse_scrypt_hash(stored_hash: str) -> tuple[int, int, int, str] | None:
    """Parse 'scrypt$n=...,r=...,p=...$<hex>' or legacy bare hex."""
    if stored_hash.startswith("scrypt$"):
        parts = stored_hash.split("$")
        if len(parts) != 3:
            return None
        params: dict[str, int] = {}
        for item in parts[1].split(","):
            k, sep, v = item.partition("=")
            if not sep:
                return None
            try:
                params[k] = int(v)
            except ValueError:
                return None
        if not {"n", "r", "p"}.issubset(params):
            return None
        return params["n"], params["r"], params["p"], parts[2]
    return _STAFF_SCRYPT_N, _STAFF_SCRYPT_R, _STAFF_SCRYPT_P, stored_hash


def verify_password(password: str, password_hash_stored: str, password_salt_hex: str) -> bool:
    """Constant-time verification of a staff password against stored scrypt hash, parameters, and salt."""
    if not password or not password_hash_stored or not password_salt_hex:
        return False
    parsed = _parse_scrypt_hash(password_hash_stored)
    if parsed is None:
        return False
    n, r, p, expected_hex = parsed
    try:
        salt_bytes = bytes.fromhex(password_salt_hex)
        dk = hashlib.scrypt(password.encode("utf-8"), salt=salt_bytes, n=n, r=r, p=p, dklen=32)
    except ValueError:
        return False
    return hmac.compare_digest(dk.hex(), expected_hex)


def generate_staff_token() -> str:
    """Generate an opaque high-entropy random staff session token."""
    return f"dmax_staff_{secrets.token_urlsafe(32)}"


def hash_staff_token(token: str) -> str:
    """Return SHA-256 hex digest of a staff session token for DB storage/lookup."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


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


_INTERNAL_BLOCK_NAMES = ("retrieved_context", "source", "user_message", "contact_card")
_INTERNAL_BRACKET_NAMES = ("untrusted_data", "instruction_warning")

_INTERNAL_BLOCK_OPEN_RE = re.compile(
    r"<\s*(retrieved_context|source|user_message|contact_card)(?:\s+[^>]*)?>",
    re.IGNORECASE,
)
_INTERNAL_STRAY_TAG_RE = re.compile(
    r"<\s*/?\s*(?:retrieved_context|source|user_message|contact_card)(?:\s+[^>]*)?>",
    re.IGNORECASE,
)
_INTERNAL_BRACKET_RE = re.compile(
    r"[ \t]*\[\s*/?\s*(?:untrusted_data|instruction_warning)\s*\]",
    re.IGNORECASE,
)
_NO_RELEVANT_DOCS_RE = re.compile(r"\bNO_RELEVANT_DOCUMENTS\b")


def strip_internal_markup(text: str) -> str:
    """Remove internal prompt/context/tool delimiters and blocks from non-streaming text."""
    if not text:
        return text
    sanitizer = InternalMarkupSanitizer()
    out = sanitizer.feed(text) + sanitizer.flush()
    return _NO_RELEVANT_DOCS_RE.sub("", out)


class InternalMarkupSanitizer:
    """Stateful streaming filter that strips internal delimiters even when split across chunks."""

    def __init__(self, max_block_buffer: int = 32768) -> None:
        self._buffer = ""
        self._in_block_tag: str | None = None
        self._max_block_buffer = max_block_buffer
        self._has_emitted = False

    @staticmethod
    def _is_potential_tag_prefix(tail: str) -> bool:
        """Return True if tail starting with '<' could become an internal open/close tag."""
        if not tail.startswith("<"):
            return False
        if ">" in tail:
            return False
        body = tail[1:].lstrip()
        if body.startswith("/"):
            body = body[1:].lstrip()
        low = body.lower()
        if not low:
            return True
        for name in _INTERNAL_BLOCK_NAMES:
            if name.startswith(low):
                return True
            if low.startswith(name) and (len(low) == len(name) or low[len(name)].isspace()):
                return True
        return False

    @staticmethod
    def _is_potential_bracket_prefix(tail: str) -> bool:
        """Return True if tail starting with '[' could become [untrusted_data] or [instruction_warning]."""
        if not tail.startswith("["):
            return False
        if "]" in tail:
            return False
        body = tail[1:].lstrip()
        if body.startswith("/"):
            body = body[1:].lstrip()
        low = body.lower()
        if not low:
            return True
        for name in _INTERNAL_BRACKET_NAMES:
            if name.startswith(low) or low.startswith(name) and low[len(name) :].strip() == "":
                return True
        return False

    def _find_tail_hold_index(self, text: str) -> int | None:
        """Return earliest index in text that must be buffered for the next chunk, or None."""
        hold_idx: int | None = None
        lt_idx = text.rfind("<")
        if lt_idx != -1 and self._is_potential_tag_prefix(text[lt_idx:]):
            hold_idx = lt_idx
        lb_idx = text.rfind("[")
        if lb_idx != -1 and self._is_potential_bracket_prefix(text[lb_idx:]):
            while lb_idx > 0 and text[lb_idx - 1] in (" ", "\t"):
                lb_idx -= 1
            if hold_idx is None or lb_idx < hold_idx:
                hold_idx = lb_idx
        return hold_idx

    def _strip_inline_delimiters(self, text: str) -> str:
        cleaned = _INTERNAL_STRAY_TAG_RE.sub("", text)
        cleaned = _INTERNAL_BRACKET_RE.sub("", cleaned)
        cleaned = _NO_RELEVANT_DOCS_RE.sub("", cleaned)
        return cleaned

    def feed(self, chunk: str) -> str:
        """Consume a stream chunk and return safe text ready to emit."""
        if not chunk:
            return ""
        self._buffer += chunk
        out_parts: list[str] = []

        while self._buffer:
            if self._in_block_tag is not None:
                close_re = re.compile(
                    rf"</\s*{re.escape(self._in_block_tag)}\s*>\s*",
                    re.IGNORECASE,
                )
                m_close = close_re.search(self._buffer)
                if m_close is not None:
                    self._buffer = self._buffer[m_close.end() :]
                    self._in_block_tag = None
                    continue
                if len(self._buffer) > self._max_block_buffer:
                    # Drop oversized internal block content; retain only a tiny tail for split close-tag matching.
                    tail_keep = len(self._in_block_tag) + 16
                    self._buffer = self._buffer[-tail_keep:]
                break

            m_open = _INTERNAL_BLOCK_OPEN_RE.search(self._buffer)
            if m_open is not None:
                prefix = self._buffer[: m_open.start()]
                if prefix:
                    cleaned_prefix = self._strip_inline_delimiters(prefix)
                    if cleaned_prefix:
                        out_parts.append(cleaned_prefix)
                self._in_block_tag = m_open.group(1).lower()
                self._buffer = self._buffer[m_open.end() :]
                continue

            # No opening block tag in buffer; check for tail hold before stripping inline delimiters
            hold_idx = self._find_tail_hold_index(self._buffer)
            if hold_idx is not None:
                ready = self._buffer[:hold_idx]
                self._buffer = self._buffer[hold_idx:]
                if ready:
                    cleaned_ready = self._strip_inline_delimiters(ready)
                    if cleaned_ready:
                        out_parts.append(cleaned_ready)
                break

            cleaned_all = self._strip_inline_delimiters(self._buffer)
            self._buffer = ""
            if cleaned_all:
                out_parts.append(cleaned_all)
            break

        emitted = "".join(out_parts)
        if not self._has_emitted and emitted:
            emitted = emitted.lstrip("\r\n")
            if emitted:
                self._has_emitted = True
        return emitted

    def flush(self) -> str:
        """Flush any remaining buffered text at stream end, dropping unclosed internal blocks."""
        if not self._buffer:
            self._in_block_tag = None
            return ""
        if self._in_block_tag is not None:
            self._buffer = ""
            self._in_block_tag = None
            return ""
        rem = self._strip_inline_delimiters(self._buffer)
        self._buffer = ""
        if not self._has_emitted and rem:
            rem = rem.lstrip("\r\n")
            if rem:
                self._has_emitted = True
        return rem


_TICKET_ID_RE = re.compile(r"(?<![A-Za-z0-9])DMX-T-\d{6}(?!\d)", re.IGNORECASE)
_TICKET_PREFIX = "DMX-T-"

SAFE_FALSE_TICKET_MESSAGE = (
    "I cannot confirm or provide a support ticket number because no ticket was created in this session. "
    "Please use the ticket confirmation card if offered, or ask to create a support ticket."
)


def extract_ticket_ids(text: str) -> set[str]:
    """Return normalized uppercase DMX-T-###### ticket IDs found in text."""
    if not text:
        return set()
    return {m.group(0).upper() for m in _TICKET_ID_RE.finditer(text)}


_UNSUPPORTED_TICKET_CLAIM_RE = re.compile(
    r"\b(?:your\s+|a\s+|the\s+)?(?:support\s+)?ticket\s+(?:has\s+been|was|is\s+now)\s+(?:created|opened|submitted|filed|logged|issued)\b"
    r"|\b(?:i(?:'ve|\s+have)\s+(?:created|opened|submitted|filed|logged|issued)\s+(?:your\s+|a\s+)?(?:support\s+)?ticket)\b",
    re.IGNORECASE,
)


class TicketClaimGuard:
    """Streaming guard that blocks any DMX-T-###### not issued/returned in session or unsupported ticket creation claims."""

    def __init__(self, allowed_ticket_ids: set[str] | frozenset[str] = frozenset()) -> None:
        self._allowed = {tid.upper() for tid in allowed_ticket_ids}
        self._buffer = ""
        self._full_text = ""
        self.triggered = False
        self.blocked_ids: list[str] = []

    @staticmethod
    def _find_hold_index(buf: str) -> int | None:
        """Return earliest index of a trailing partial or unconfirmed DMX-T-###### candidate."""
        start_min = max(0, len(buf) - 13)
        for i in range(start_min, len(buf)):
            if i > 0 and buf[i - 1].isalnum():
                continue
            tail = buf[i:].upper()
            if len(tail) <= len(_TICKET_PREFIX):
                if _TICKET_PREFIX.startswith(tail):
                    return i
            elif len(tail) <= 12 and tail.startswith(_TICKET_PREFIX) and tail[len(_TICKET_PREFIX) :].isdigit():
                return i
        return None

    def _check_ready(self, ready: str) -> str:
        self._full_text += ready
        for m in _TICKET_ID_RE.finditer(ready):
            tid = m.group(0).upper()
            if tid not in self._allowed:
                self.triggered = True
                self.blocked_ids.append(tid)
                self._buffer = ""
                return ""
        if _UNSUPPORTED_TICKET_CLAIM_RE.search(self._full_text):
            cited_allowed = any(
                m.group(0).upper() in self._allowed for m in _TICKET_ID_RE.finditer(self._full_text)
            )
            if not cited_allowed:
                self.triggered = True
                self.blocked_ids.append("UNVERIFIED_TICKET_CLAIM")
                self._buffer = ""
                return ""
        return ready

    def feed(self, chunk: str) -> str:
        """Consume a stream chunk and return safe text, or empty string if blocked/buffered."""
        if self.triggered or not chunk:
            return ""
        self._buffer += chunk
        hold_idx = self._find_hold_index(self._buffer)
        if hold_idx is not None:
            ready = self._buffer[:hold_idx]
            self._buffer = self._buffer[hold_idx:]
            if not ready:
                return ""
            return self._check_ready(ready)
        ready = self._buffer
        self._buffer = ""
        return self._check_ready(ready)

    def flush(self) -> str:
        """Flush remaining buffered text at stream end and check for unauthorized ticket IDs."""
        if self.triggered or not self._buffer:
            self._buffer = ""
            return ""
        ready = self._buffer
        self._buffer = ""
        return self._check_ready(ready)
