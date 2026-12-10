"""Deterministic identifiers for idempotent indexing."""

from __future__ import annotations

import hashlib
import uuid

_NAMESPACE = uuid.UUID("5f2c1a2e-0d7b-4e8c-9a41-8f6a0c3b7d11")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_point_id(doc_sha256: str, page: int, index: int, pipeline_version: str) -> str:
    """Stable id: re-ingesting the same document never creates duplicates."""
    return str(uuid.uuid5(_NAMESPACE, f"{doc_sha256}:{pipeline_version}:{page}:{index}"))


def document_key(doc_id: str, doc_sha256: str) -> str:
    return f"{doc_id}:{doc_sha256[:12]}"
