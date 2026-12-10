"""Retrieval service: query embedding + Qdrant vector search (+ optional rerank)."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

import anyio
from fastapi import FastAPI, HTTPException
from qdrant_client import AsyncQdrantClient

from ragops_common.app_factory import instrument_app
from ragops_common.config import get_settings
from ragops_common.logging import get_logger
from ragops_common.metrics import (
    RETRIEVAL_ABSTAIN_HINTS,
    RETRIEVAL_CHUNKS,
    RETRIEVAL_LATENCY,
    RETRIEVAL_STAGE,
    RETRIEVAL_TOP_SCORE,
)
from ragops_common.qdrant_store import build_filter, ensure_collection, get_client
from ragops_common.schemas import RetrieveRequest, RetrieveResponse, RetrievedChunk
from ragops_common.service_http import ServiceClient, UpstreamError

settings = get_settings()
log = get_logger("retrieval")
state: dict = {"qdrant": None, "embedder": None, "reranker": None, "rerank_limiter": None}


def _load_reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    log.info("reranker_loading", extra={"model": settings.rerank_model})
    model = TextCrossEncoder(model_name=settings.rerank_model, cache_dir=settings.embedding_cache_dir)
    list(model.rerank("warmup", ["warmup document"]))
    log.info("reranker_loaded", extra={"model": settings.rerank_model})
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    await anyio.to_thread.run_sync(lambda: ensure_collection(get_client(settings), settings))
    state["qdrant"] = AsyncQdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=settings.qdrant_timeout_s)
    state["embedder"] = ServiceClient(settings.embedding_url, timeout=30.0, service="retrieval")
    if settings.rerank_enabled:
        state["reranker"] = await anyio.to_thread.run_sync(_load_reranker)
        state["rerank_limiter"] = anyio.CapacityLimiter(1)
    yield
    await state["embedder"].aclose()
    await state["qdrant"].close()


app = FastAPI(
    title="RAGOps Retrieval Service",
    version="1.0.0",
    description="Embeds the query, searches Qdrant (cosine), optionally reranks with a cross-encoder.",
    lifespan=lifespan,
)


async def readiness() -> dict:
    from ragops_common.qdrant_store import healthcheck as qdrant_health

    ok, detail = await anyio.to_thread.run_sync(qdrant_health)
    embedder_ok, embedder_payload = await state["embedder"].health("/ready") if state.get("embedder") else (False, None)
    return {
        "ready": ok and embedder_ok,
        "qdrant": detail if ok else detail,
        "embedding": embedder_payload,
        "rerank_enabled": settings.rerank_enabled,
        "collection": settings.collection_name,
    }


instrument_app(app, "retrieval", ready_check=readiness)


@app.post("/retrieve", response_model=RetrieveResponse, tags=["retrieval"])
async def retrieve(payload: RetrieveRequest) -> RetrieveResponse:
    started = time.perf_counter()
    top_k = payload.top_k or settings.top_k
    use_rerank = settings.rerank_enabled if payload.rerank is None else payload.rerank
    fetch_k = max(top_k, settings.candidate_k) if use_rerank else top_k

    # 1) query embedding ---------------------------------------------------
    embed_started = time.perf_counter()
    try:
        embedded = await state["embedder"].post_json(
            "/embed", {"texts": [payload.query], "kind": "query"}, timeout=20.0
        )
    except UpstreamError as exc:
        log.error("query_embedding_failed", extra={"reason": exc.reason, "status": exc.status})
        raise HTTPException(status_code=503, detail="Embedding service unavailable") from exc
    vector = embedded["vectors"][0]
    embed_ms = (time.perf_counter() - embed_started) * 1000
    RETRIEVAL_STAGE.labels("retrieval", "embed").observe(embed_ms / 1000)

    # 2) vector search -----------------------------------------------------
    qdrant_started = time.perf_counter()
    try:
        response = await state["qdrant"].query_points(
            collection_name=settings.collection_name,
            query=vector,
            limit=min(fetch_k, 64),
            with_payload=True,
            with_vectors=False,
            query_filter=build_filter(payload.doc_ids, payload.sections),
        )
        points = response.points
    except Exception as exc:  # noqa: BLE001
        log.error("qdrant_search_failed", extra={"error": str(exc)[:300]})
        raise HTTPException(status_code=503, detail="Vector store unavailable") from exc
    qdrant_ms = (time.perf_counter() - qdrant_started) * 1000
    RETRIEVAL_STAGE.labels("retrieval", "vector_search").observe(qdrant_ms / 1000)

    chunks = [_to_chunk(p) for p in points]

    # 3) optional cross-encoder rerank ------------------------------------
    rerank_ms = 0.0
    rerank_used = False
    if use_rerank and state.get("reranker") and chunks:
        rerank_started = time.perf_counter()
        try:
            scores = await _rerank(payload.query, [c.text for c in chunks])
            for chunk, score in zip(chunks, scores):
                chunk.score = float(score)
            chunks.sort(key=lambda c: c.score, reverse=True)
            rerank_used = True
        except Exception as exc:  # noqa: BLE001
            log.warning("rerank_failed_falling_back", extra={"error": str(exc)[:200]})
        rerank_ms = (time.perf_counter() - rerank_started) * 1000
        RETRIEVAL_STAGE.labels("retrieval", "rerank").observe(rerank_ms / 1000)

    chunks = chunks[:top_k]
    top_score = chunks[0].score if chunks else 0.0
    elapsed = time.perf_counter() - started

    RETRIEVAL_LATENCY.labels("retrieval").observe(elapsed)
    RETRIEVAL_CHUNKS.labels("retrieval").observe(len(chunks))
    RETRIEVAL_TOP_SCORE.labels("retrieval").observe(max(0.0, min(1.0, top_score)))
    # Cross-encoder scores are logits, not cosine similarity, so the cosine
    # threshold is only meaningful on the vector-search path.
    abstain_hint = (not rerank_used) and top_score < settings.min_score
    if abstain_hint:
        RETRIEVAL_ABSTAIN_HINTS.labels("retrieval").inc()

    log.info(
        "retrieved",
        extra={
            "query_chars": len(payload.query),
            "top_k": top_k,
            "returned": len(chunks),
            "top_score": round(top_score, 4),
            "abstain_hint": abstain_hint,
            "rerank": rerank_used,
            "doc_ids": [c.doc_id for c in chunks[: top_k]],
            "duration_ms": round(elapsed * 1000, 2),
        },
    )

    return RetrieveResponse(
        query=payload.query,
        chunks=chunks,
        top_score=round(top_score, 4),
        abstain_hint=abstain_hint,
        embedding_model=embedded["model"],
        rerank_used=rerank_used,
        timings_ms={
            "embed": round(embed_ms, 2),
            "vector_search": round(qdrant_ms, 2),
            "rerank": round(rerank_ms, 2),
        },
    )


async def _rerank(query: str, documents: list[str]) -> list[float]:
    limiter = state["rerank_limiter"]
    assert limiter is not None
    async with limiter:
        return await anyio.to_thread.run_sync(
            lambda: list(state["reranker"].rerank(query, documents)),
            abandon_on_cancel=True,
        )


def _to_chunk(point) -> RetrievedChunk:
    payload = point.payload or {}
    return RetrievedChunk(
        chunk_id=str(point.id),
        score=float(point.score),
        text=payload.get("text", ""),
        doc_id=payload.get("doc_id", "unknown"),
        doc_title=payload.get("doc_title", payload.get("doc_id", "unknown")),
        page=int(payload.get("page", 0)),
        page_end=int(payload["page_end"]) if payload.get("page_end") is not None else None,
        section=payload.get("section"),
        doc_sha256=payload.get("doc_sha256"),
    )
