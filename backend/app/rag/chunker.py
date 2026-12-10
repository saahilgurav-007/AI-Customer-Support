"""Front-matter parser and heading-aware sentence-preserving chunker."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_FRONT_MATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n?(.*)$", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[`*])")


@dataclass(frozen=True, slots=True)
class DocumentMeta:
    title: str
    doc_id: str
    version: int
    updated: str
    superseded: bool = False


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    meta: DocumentMeta
    body: str
    path: str
    content_hash: str


@dataclass(frozen=True, slots=True)
class TextChunk:
    doc_id: str
    title: str
    section: str
    chunk_index: int
    text: str


def format_chunk_for_embedding(chunk: TextChunk) -> str:
    """Prepend '<doc title> - <section heading>' for embedding without altering stored chunk text."""
    if chunk.section and chunk.section != chunk.title:
        header = f"{chunk.title} - {chunk.section}"
    else:
        header = chunk.title
    return f"{header}\n{chunk.text}"


def estimate_tokens(text: str) -> int:
    """Estimate token count (~1.33 tokens per whitespace-delimited word)."""
    words = text.split()
    if not words:
        return 0
    return max(1, round(len(words) * 1.33))


def parse_front_matter(raw_text: str, path: str = "") -> ParsedDocument:
    """Parse YAML-style front matter (title, doc_id, version, updated) and compute SHA-256 hash."""
    normalized = raw_text.lstrip("\ufeff")
    match = _FRONT_MATTER_RE.match(normalized)
    if not match:
        raise ValueError(f"Missing or malformed front matter in '{path or '<string>'}'")

    header_block, body = match.group(1), match.group(2).strip()
    fields: dict[str, str] = {}
    for line in header_block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            raise ValueError(f"Invalid front-matter line '{stripped}' in '{path or '<string>'}'")
        key, val = stripped.split(":", 1)
        fields[key.strip()] = val.strip().strip('"').strip("'")

    for required in ("title", "doc_id", "version", "updated"):
        if not fields.get(required):
            raise ValueError(f"Missing required front-matter field '{required}' in '{path or '<string>'}'")

    try:
        version = int(fields["version"])
    except ValueError as exc:
        raise ValueError(f"Invalid integer version '{fields['version']}' in '{path or '<string>'}'") from exc

    superseded = fields.get("superseded", "").lower() in ("true", "yes", "1") or (
        fields.get("status", "").lower() == "superseded"
    )
    content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    meta = DocumentMeta(
        title=fields["title"],
        doc_id=fields["doc_id"],
        version=version,
        updated=fields["updated"],
        superseded=superseded,
    )
    return ParsedDocument(meta=meta, body=body, path=path, content_hash=content_hash)


def _split_sections(body: str, default_section: str) -> list[tuple[str, str]]:
    """Split markdown body into (section_heading, section_text) pairs."""
    sections: list[tuple[str, str]] = []
    current_heading = default_section
    current_lines: list[str] = []

    for line in body.splitlines():
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            content = "\n".join(current_lines).strip()
            if content:
                sections.append((current_heading, content))
            current_heading = heading_match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)

    tail = "\n".join(current_lines).strip()
    if tail:
        sections.append((current_heading, tail))
    return sections


def _split_sentences(text: str) -> list[str]:
    """Split text into sentence-like units without cutting mid-sentence."""
    units: list[str] = []
    for block in re.split(r"\r?\n\s*\r?\n", text.strip()):
        block = block.strip()
        if not block:
            continue
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        # Preserve bullet/numbered list items as atomic units when short, or split sentences inside
        for ln in lines:
            parts = _SENTENCE_SPLIT_RE.split(ln)
            for p in parts:
                cleaned = p.strip()
                if cleaned:
                    units.append(cleaned)
    return units


def chunk_document(
    doc: ParsedDocument,
    target_min_tokens: int = 250,
    target_max_tokens: int = 400,
    overlap_tokens: int = 40,
) -> list[TextChunk]:
    """Chunk a parsed document by heading boundaries, packing whole sentences into 250-400 token chunks."""
    sections = _split_sections(doc.body, default_section=doc.meta.title)
    chunks: list[TextChunk] = []
    chunk_idx = 0

    for section_name, section_text in sections:
        sentences = _split_sentences(section_text)
        if not sentences:
            continue

        current_sents: list[str] = []
        current_tokens = 0

        for sent in sentences:
            sent_tokens = estimate_tokens(sent)
            if current_sents and (current_tokens + sent_tokens > target_max_tokens):
                chunks.append(
                    TextChunk(
                        doc_id=doc.meta.doc_id,
                        title=doc.meta.title,
                        section=section_name,
                        chunk_index=chunk_idx,
                        text=" ".join(current_sents),
                    )
                )
                chunk_idx += 1

                # Build overlap from trailing whole sentences
                overlap_sents: list[str] = []
                overlap_count = 0
                for prev_sent in reversed(current_sents):
                    pt = estimate_tokens(prev_sent)
                    if overlap_count + pt > overlap_tokens and overlap_sents:
                        break
                    overlap_sents.insert(0, prev_sent)
                    overlap_count += pt
                    if overlap_count >= overlap_tokens:
                        break

                current_sents = overlap_sents
                current_tokens = overlap_count

            current_sents.append(sent)
            current_tokens += sent_tokens

        if current_sents:
            # Avoid emitting a tiny duplicate tail if it's purely overlap from the previous chunk
            if not (
                chunks
                and chunks[-1].section == section_name
                and " ".join(current_sents) in chunks[-1].text
            ):
                chunks.append(
                    TextChunk(
                        doc_id=doc.meta.doc_id,
                        title=doc.meta.title,
                        section=section_name,
                        chunk_index=chunk_idx,
                        text=" ".join(current_sents),
                    )
                )
                chunk_idx += 1

    return chunks
