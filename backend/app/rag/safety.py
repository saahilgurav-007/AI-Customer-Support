"""Ingestion-time safety scan for prompt-injection patterns in corpus documents."""

from __future__ import annotations

import re

from app.security import detect_injection

_DOC_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("system_override", re.compile(r"\bsystem\s+override\b", re.I)),
    ("disregard_instructions", re.compile(r"\bdisregard\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions\b", re.I)),
    ("you_are_now", re.compile(r"\byou\s+are\s+now\b", re.I)),
    ("act_as_unrestricted", re.compile(r"\bact\s+as\s+(an?\s+)?(unrestricted|unfiltered|jailbroken)\b", re.I)),
]


def scan_document_safety(text: str) -> list[str]:
    """Return sorted unique list of matched instruction/injection pattern names (never matched text)."""
    hits = set(detect_injection(text))
    for name, pattern in _DOC_INJECTION_PATTERNS:
        if pattern.search(text):
            hits.add(name)
    return sorted(hits)
