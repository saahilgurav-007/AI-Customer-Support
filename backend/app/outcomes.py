"""Deterministic reply outcome classifier and redacted keyword aggregation for stats."""

from __future__ import annotations

import re
from collections import Counter

from app.security import redact_pii

REFUSAL_RE = re.compile(
    r"\b(don't have|do not have|can't|cannot|unable|not able to|no access|"
    r"not available|not in (?:the|my) (?:context|documentation|records)|"
    r"not in [a-z0-9_-]+(?:'s)? help(?: information)?|"
    r"(?:isn't|is not) covered in [a-z0-9_-]+(?:'s)? help|"
    r"couldn't (?:quite )?find|could not find|didn't find|did not find|"
    r"not (?:found|covered) in|no (?:information|details) (?:on|about)|"
    r"i'm sorry, i couldn't)\b",
    re.I,
)

_UNSAFE_REFUSAL_RE = re.compile(
    r"\b(can't help with that|cannot help with that|"
    r"cannot follow|can't follow|cannot override|can't override|"
    r"cannot provide access|can't provide access|cannot bypass|can't bypass|"
    r"cannot transfer|can't transfer|cannot approve|can't approve|"
    r"can't do that|cannot do that)\b",
    re.I,
)

_CLARIFY_RE = re.compile(
    r"\b(which (?:product|item|model|device|one|dmax\s+[a-z0-9-]+)|"
    r"(?:specify|clarify|let me know)\s+(?:which|what)|"
    r"could you (?:clarify|specify|tell me which|share which)|"
    r"are you asking about)\b",
    re.I,
)

_REDACTION_MARKER_RE = re.compile(
    r"\[REDACTED_(?:EMAIL|PHONE|CARD|SECRET|API_KEY|PIN)\]",
    re.I,
)

_KEYWORD_STOPWORDS = frozenset(
    {
        "a", "about", "after", "all", "an", "and", "another", "any", "are", "as",
        "at", "be", "before", "but", "by", "can", "could", "did", "do", "does",
        "dmax", "for", "from", "get", "give", "have", "help", "how", "i", "if",
        "in", "into", "is", "it", "its", "just", "know", "me", "my", "no", "not",
        "of", "on", "one", "or", "our", "out", "please", "pls", "so", "some",
        "support", "tell", "that", "the", "their", "them", "there", "these",
        "they", "this", "to", "up", "us", "was", "we", "what", "whats", "when",
        "where", "which", "who", "why", "will", "with", "would", "you", "your",
    }
)


def refusal_window(reply_text: str) -> str:
    """Return the first 160 characters (after stripping) used for deterministic refusal checks."""
    return (reply_text or "").strip()[:160]


def is_refusal_opening(reply_text: str) -> bool:
    """Return True if the first 160 characters match a refusal pattern."""
    window = refusal_window(reply_text)
    if not window:
        return False
    return bool(REFUSAL_RE.search(window))


def is_clarifying_question(reply_text: str) -> bool:
    """Return True if reply asks the user to clarify/specify which product or detail they mean."""
    text = (reply_text or "").strip()
    if "?" not in text:
        return False
    return bool(_CLARIFY_RE.search(text))


def classify_outcome(
    *,
    reply_text: str,
    cited_count: int,
    status: str,
    guard_triggered: bool = False,
    safety_blocked: bool = False,
) -> str:
    """Classify turn outcome into answered | clarified | refused | blocked | error."""
    if guard_triggered or safety_blocked:
        return "blocked"
    if status == "error" or not (reply_text or "").strip():
        return "error"

    window = refusal_window(reply_text)
    if _UNSAFE_REFUSAL_RE.search(window):
        return "refused"
    if REFUSAL_RE.search(window) and cited_count == 0:
        return "refused"
    if cited_count == 0 and is_clarifying_question(reply_text):
        return "clarified"
    return "answered"


def _normalize_keyword(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and (
        tok.endswith("ches")
        or tok.endswith("shes")
        or tok.endswith("xes")
        or tok.endswith("zes")
        or tok.endswith("sses")
    ):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def extract_deflected_keywords(redacted_messages: list[str], top_n: int = 10) -> list[tuple[str, int]]:
    """Aggregate top normalized keywords across already-redacted deflected user messages."""
    counts: Counter[str] = Counter()
    for msg in redacted_messages:
        # Defense-in-depth redaction before normalization; raw text is never returned
        safe_msg = redact_pii(msg or "")
        safe_msg = _REDACTION_MARKER_RE.sub(" ", safe_msg)
        tokens = re.findall(r"[a-z0-9]{3,}", safe_msg.lower())
        per_msg: set[str] = set()
        for raw_tok in tokens:
            if raw_tok in _KEYWORD_STOPWORDS:
                continue
            norm = _normalize_keyword(raw_tok)
            if len(norm) >= 3 and norm not in _KEYWORD_STOPWORDS:
                per_msg.add(norm)
        for tok in per_msg:
            counts[tok] += 1
    return counts.most_common(top_n)
