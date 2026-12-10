"""Token-aware chunking that keeps page and section provenance.

Chunk size and overlap are expressed in tokens (assignment experiment:
256 / 512 / 1024 tokens, 0 / 10 / 20 % overlap).  ``cl100k_base`` is used as
a deterministic, dependency-light proxy tokenizer; the embedding model uses
its own WordPiece tokenizer, so the same text is what gets embedded.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import tiktoken

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;:])\s+(?=[A-Z0-9(\"'])|(?<=\n)\s*(?=[A-Z0-9])")
_HEADING = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?[A-Z][A-Za-z0-9 ,/&()'\-]{2,78}\s*$")
_SECTION_HINTS = ("exclusion", "definition", "coverage", "claim", "benefit", "condition", "general", "schedule", "limit")
_WS = re.compile(r"[ \t\x0b\f\r]+")


@lru_cache
def tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(tokenizer().encode(text, disallowed_special=()))


def normalize_text(text: str) -> str:
    """Repair PDF/OCR line breaks while preserving paragraph structure."""
    text = text.replace("\u00ad", "").replace("\uf0b7", "-").replace("\u2022", "-")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # de-hyphenate across lines
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = _WS.sub(" ", text)
    # Drop bare page-number lines such as "12" or "Page 12 of 19".
    text = re.sub(r"(?m)^\s*(?:page\s*)?\d{1,3}(?:\s*of\s*\d{1,3})?\s*$", "", text, flags=re.I)
    return text.strip()


@dataclass
class PageText:
    page: int
    text: str


@dataclass
class Sentence:
    text: str
    page: int
    section: str


@dataclass
class Chunk:
    index: int
    text: str
    page: int
    page_end: int
    section: str
    tokens: int
    pages: list[int] = field(default_factory=list)


def _looks_like_heading(line: str) -> bool:
    stripped = line.strip()
    if not (3 <= len(stripped) <= 80):
        return False
    if stripped.endswith((".", ",", ";", ":")) and not stripped.lower().startswith(("section", "part")):
        return False
    if stripped.isupper():
        return True
    if any(hint in stripped.lower() for hint in _SECTION_HINTS) and len(stripped.split()) <= 9:
        return True
    return bool(_HEADING.match(stripped))


def split_sentences(pages: list[PageText], doc_title: str) -> list[Sentence]:
    sentences: list[Sentence] = []
    section = doc_title
    for page in pages:
        for raw_line in page.text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if _looks_like_heading(line):
                section = line[:120]
                continue
            for piece in _SENTENCE_SPLIT.split(line):
                piece = piece.strip()
                if len(piece) < 15:
                    continue
                sentences.append(Sentence(text=piece, page=page.page, section=section))
    return sentences


def _hard_split(text: str, size: int) -> list[str]:
    ids = tokenizer().encode(text, disallowed_special=())
    return [tokenizer().decode(ids[i : i + size]) for i in range(0, len(ids), size)]


def chunk_document(
    pages: list[PageText],
    doc_title: str,
    size: int = 512,
    overlap_pct: int = 10,
    min_tokens: int = 40,
) -> list[Chunk]:
    """Pack sentences into token-bounded chunks with sentence-level overlap."""
    size = max(64, size)
    overlap_pct = max(0, min(90, overlap_pct))
    overlap_tokens = int(size * overlap_pct / 100)
    sentences = split_sentences(pages, doc_title)

    chunks: list[Chunk] = []
    buffer: list[Sentence] = []
    buffer_tokens = 0

    def flush() -> None:
        nonlocal buffer, buffer_tokens
        if not buffer:
            return
        text = " ".join(s.text for s in buffer).strip()
        tokens = count_tokens(text)
        if tokens >= min_tokens or not chunks:
            page_list = sorted({s.page for s in buffer})
            chunks.append(
                Chunk(
                    index=len(chunks),
                    text=text,
                    page=buffer[0].page,
                    page_end=buffer[-1].page,
                    section=buffer[0].section,
                    tokens=tokens,
                    pages=page_list,
                )
            )
        if overlap_tokens <= 0:
            buffer = []
            buffer_tokens = 0
            return
        carried: list[Sentence] = []
        carried_tokens = 0
        for sentence in reversed(buffer):
            cost = count_tokens(sentence.text)
            if carried_tokens + cost > overlap_tokens:
                break
            carried.insert(0, sentence)
            carried_tokens += cost
        buffer = carried
        buffer_tokens = carried_tokens

    for sentence in sentences:
        cost = count_tokens(sentence.text)
        if cost > size:
            # Rare: a table row or clause longer than the chunk budget.
            flush()
            for piece in _hard_split(sentence.text, size):
                if buffer_tokens + count_tokens(piece) > size and buffer:
                    flush()
                buffer.append(Sentence(piece, sentence.page, sentence.section))
                buffer_tokens += count_tokens(piece)
                if buffer_tokens >= size:
                    flush()
            continue

        if buffer_tokens + cost > size and buffer:
            flush()
        buffer.append(sentence)
        buffer_tokens += cost

    flush()
    # Remove accidental duplicate carry-over at the very end.
    deduped: list[Chunk] = []
    seen: set[str] = set()
    for chunk in chunks:
        key = chunk.text[:200]
        if key in seen:
            continue
        seen.add(key)
        chunk.index = len(deduped)
        deduped.append(chunk)
    return deduped
