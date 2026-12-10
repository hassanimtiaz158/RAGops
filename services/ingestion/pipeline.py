"""Offline ingestion pipeline: parse -> chunk -> embed -> upsert -> cleanup.

Design notes
------------
* **Idempotent**: point ids are derived from (document hash, pipeline version,
  page, chunk index), so re-running ingestion cannot create duplicates.
* **Version-aware**: a document re-indexed with different chunking parameters
  is written first and the superseded points are deleted afterwards, so the
  online query path never observes an empty collection.
* **Failure-isolated**: a bad document fails its own job with a structured
  error; the worker keeps running.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import anyio
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm

from ragops_common.chunking import chunk_document
from ragops_common.config import Settings
from ragops_common.ids import chunk_point_id
from ragops_common.logging import get_logger
from ragops_common.metrics import (
    INGESTION_CHUNKS,
    INGESTION_DOCUMENTS,
    INGESTION_ERRORS,
    INGESTION_PAGES_OCR,
    INGESTION_STAGE,
)
from ragops_common.service_http import ServiceClient, UpstreamError

from parsers import ParseError, extract_document

log = get_logger("ingestion.pipeline")


@dataclass
class ChunkingOverrides:
    chunk_size_tokens: int
    chunk_overlap_pct: int
    pipeline_version: str


def resolve_overrides(settings: Settings, request_overrides: dict | None) -> ChunkingOverrides:
    values = request_overrides or {}
    size = int(values.get("chunk_size_tokens") or settings.chunk_size_tokens)
    overlap = int(values.get("chunk_overlap_pct") if values.get("chunk_overlap_pct") is not None else settings.chunk_overlap_pct)
    version = str(
        values.get("pipeline_version")
        or settings.pipeline_version
        or f"c{size}-o{overlap}"
    )
    size = max(128, min(2048, size))
    overlap = max(0, min(50, overlap))
    return ChunkingOverrides(size, overlap, version)


async def ingest_document(
    path: Path,
    *,
    settings: Settings,
    embedder: ServiceClient,
    qdrant: AsyncQdrantClient,
    overrides: ChunkingOverrides,
) -> dict:
    started = time.perf_counter()
    result: dict = {
        "path": str(path),
        "doc_id": None,
        "status": "failed",
        "chunks": 0,
        "tokens": 0,
        "ocr_pages": 0,
        "stage_ms": {},
        "error": None,
    }

    # 1) parse (text layer or OCR; CPU bound -> thread) ----------------------
    parse_started = time.perf_counter()
    try:
        parsed = await anyio.to_thread.run_sync(lambda: extract_document(path, settings), abandon_on_cancel=True)
    except ParseError as exc:
        INGESTION_ERRORS.labels("ingestion", "parse").inc()
        INGESTION_DOCUMENTS.labels("ingestion", "rejected").inc()
        result["error"] = str(exc)
        result["stage_ms"]["parse"] = round((time.perf_counter() - parse_started) * 1000, 2)
        log.error("ingestion_rejected", extra={"file": path.name, "stage": "parse", "error": str(exc)})
        return result
    except Exception as exc:  # noqa: BLE001
        INGESTION_ERRORS.labels("ingestion", "parse").inc()
        INGESTION_DOCUMENTS.labels("ingestion", "failed").inc()
        result["error"] = f"{type(exc).__name__}: {exc}"[:300]
        result["stage_ms"]["parse"] = round((time.perf_counter() - parse_started) * 1000, 2)
        log.exception("ingestion_parse_failed", extra={"file": path.name})
        return result

    result["doc_id"] = parsed.doc_id
    result["title"] = parsed.title
    result["sha256"] = parsed.sha256
    result["pages"] = len(parsed.pages)
    result["ocr_pages"] = parsed.ocr_pages
    result["ocr_confidence"] = parsed.ocr_confidence
    result["stage_ms"]["parse"] = round((time.perf_counter() - parse_started) * 1000, 2)
    INGESTION_STAGE.labels("ingestion", "parse").observe(time.perf_counter() - parse_started)
    if parsed.ocr_pages:
        INGESTION_PAGES_OCR.labels("ingestion").inc(parsed.ocr_pages)

    # 2) duplicate check ---------------------------------------------------
    duplicate = await anyio.to_thread.run_sync(
        lambda: _already_indexed(settings, qdrant, parsed.sha256, overrides, parsed.doc_id)
    )
    if duplicate:
        INGESTION_DOCUMENTS.labels("ingestion", "duplicate").inc()
        result.update({"status": "duplicate", "stage_ms_total": round((time.perf_counter() - started) * 1000, 2)})
        log.info("ingestion_duplicate_skipped", extra={"doc_id": parsed.doc_id, "sha256": parsed.sha256[:12]})
        return result

    # 3) chunk -------------------------------------------------------------
    chunk_started = time.perf_counter()
    try:
        chunks = await anyio.to_thread.run_sync(
            lambda: chunk_document(
                parsed.pages,
                parsed.title,
                overrides.chunk_size_tokens,
                overrides.chunk_overlap_pct,
                settings.min_chunk_tokens,
            ),
            abandon_on_cancel=True,
        )
    except Exception as exc:  # noqa: BLE001
        INGESTION_ERRORS.labels("ingestion", "chunk").inc()
        INGESTION_DOCUMENTS.labels("ingestion", "failed").inc()
        result["error"] = f"chunking failed: {type(exc).__name__}"
        log.exception("ingestion_chunk_failed", extra={"doc_id": parsed.doc_id})
        return result
    INGESTION_STAGE.labels("ingestion", "chunk").observe(time.perf_counter() - chunk_started)
    result["stage_ms"]["chunk"] = round((time.perf_counter() - chunk_started) * 1000, 2)
    result["chunks"] = len(chunks)

    if not chunks:
        INGESTION_DOCUMENTS.labels("ingestion", "empty").inc()
        result["status"] = "empty"
        result["error"] = "No chunks produced"
        return result

    # 4) embed in batches --------------------------------------------------
    embed_started = time.perf_counter()
    vectors: list[list[float]] = []
    batch_size = settings.embedding_batch_size
    try:
        for offset in range(0, len(chunks), batch_size):
            batch = chunks[offset : offset + batch_size]
            response = await embedder.post_json(
                "/embed",
                {"texts": [c.text for c in batch], "kind": "passage"},
                timeout=120.0,
            )
            vectors.extend(response["vectors"])
    except (UpstreamError, KeyError, ValueError) as exc:
        INGESTION_ERRORS.labels("ingestion", "embed").inc()
        INGESTION_DOCUMENTS.labels("ingestion", "failed").inc()
        result["error"] = f"embedding failed: {getattr(exc, 'reason', type(exc).__name__)}"
        log.error("ingestion_embed_failed", extra={"doc_id": parsed.doc_id, "chunks": len(chunks),
                                                   "error": str(exc)[:200]})
        return result
    INGESTION_STAGE.labels("ingestion", "embed").observe(time.perf_counter() - embed_started)
    result["stage_ms"]["embed"] = round((time.perf_counter() - embed_started) * 1000, 2)

    if len(vectors) != len(chunks):
        INGESTION_ERRORS.labels("ingestion", "embed").inc()
        INGESTION_DOCUMENTS.labels("ingestion", "failed").inc()
        result["error"] = f"vector count mismatch ({len(vectors)} != {len(chunks)})"
        return result

    # 5) upsert ------------------------------------------------------------
    upsert_started = time.perf_counter()
    ingested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    points = []
    for chunk, vector in zip(chunks, vectors):
        points.append(
            qm.PointStruct(
                id=chunk_point_id(parsed.sha256, chunk.page, chunk.index, overrides.pipeline_version),
                vector=vector,
                payload={
                    "doc_id": parsed.doc_id,
                    "doc_title": parsed.title,
                    "doc_path": parsed.path.name,
                    "doc_sha256": parsed.sha256,
                    "page": chunk.page,
                    "page_end": chunk.page_end,
                    "pages": chunk.pages,
                    "section": chunk.section,
                    "chunk_index": chunk.index,
                    "text": chunk.text,
                    "tokens": chunk.tokens,
                    "pipeline_version": overrides.pipeline_version,
                    "chunk_size_tokens": overrides.chunk_size_tokens,
                    "chunk_overlap_pct": overrides.chunk_overlap_pct,
                    "embedding_model": settings.embedding_model,
                    "ingested_at": ingested_at,
                },
            )
        )
    try:
        for offset in range(0, len(points), 128):
            await qdrant.upsert(
                collection_name=settings.collection_name,
                points=points[offset : offset + 128],
                wait=True,
            )
    except Exception as exc:  # noqa: BLE001
        INGESTION_ERRORS.labels("ingestion", "upsert").inc()
        INGESTION_DOCUMENTS.labels("ingestion", "failed").inc()
        result["error"] = f"qdrant upsert failed: {type(exc).__name__}"
        log.exception("ingestion_upsert_failed", extra={"doc_id": parsed.doc_id})
        return result
    INGESTION_STAGE.labels("ingestion", "upsert").observe(time.perf_counter() - upsert_started)
    result["stage_ms"]["upsert"] = round((time.perf_counter() - upsert_started) * 1000, 2)

    # 6) remove superseded versions of this document -----------------------
    cleanup_started = time.perf_counter()
    try:
        await qdrant.delete(
            collection_name=settings.collection_name,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=parsed.doc_id))],
                    must_not=[
                        qm.FieldCondition(key="doc_sha256", match=qm.MatchValue(value=parsed.sha256)),
                        qm.FieldCondition(
                            key="pipeline_version",
                            match=qm.MatchValue(value=overrides.pipeline_version),
                        ),
                    ],
                )
            ),
            wait=True,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("ingestion_cleanup_failed", extra={"doc_id": parsed.doc_id, "error": str(exc)[:200]})
    INGESTION_STAGE.labels("ingestion", "cleanup").observe(time.perf_counter() - cleanup_started)
    result["stage_ms"]["cleanup"] = round((time.perf_counter() - cleanup_started) * 1000, 2)

    INGESTION_DOCUMENTS.labels("ingestion", "indexed").inc()
    INGESTION_CHUNKS.labels("ingestion", "indexed").inc(len(chunks))
    result["status"] = "indexed"
    result["tokens"] = sum(c.tokens for c in chunks)
    result["stage_ms"]["total"] = round((time.perf_counter() - started) * 1000, 2)

    log.info(
        "document_indexed",
        extra={
            "doc_id": parsed.doc_id,
            "sha256": parsed.sha256[:12],
            "pages": len(parsed.pages),
            "ocr_pages": parsed.ocr_pages,
            "chunks": len(chunks),
            "tokens": result["tokens"],
            "chunk_size_tokens": overrides.chunk_size_tokens,
            "chunk_overlap_pct": overrides.chunk_overlap_pct,
            "pipeline_version": overrides.pipeline_version,
            "duration_ms": result["stage_ms"]["total"],
        },
    )
    return result


def _already_indexed(
    settings: Settings,
    qdrant: AsyncQdrantClient,
    doc_sha256: str,
    overrides: ChunkingOverrides,
    doc_id: str,
) -> bool:
    """Blocking helper run in a worker thread (uses a sync client)."""

    from ragops_common.qdrant_store import get_client

    client = get_client(settings, timeout=5.0)
    try:
        count = client.count(
            collection_name=settings.collection_name,
            count_filter=qm.Filter(
                must=[
                    qm.FieldCondition(key="doc_sha256", match=qm.MatchValue(value=doc_sha256)),
                    qm.FieldCondition(
                        key="pipeline_version",
                        match=qm.MatchValue(value=overrides.pipeline_version),
                    ),
                ]
            ),
            exact=True,
        )
        return count.count > 0
    finally:
        client.close()
