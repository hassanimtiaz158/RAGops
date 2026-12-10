"""Embedding service: the single source of truth for vectorisation.

Both the offline (ingestion) and online (query) pipelines call this service,
which guarantees identical preprocessing, prefix handling and model version
for indexing and retrieval - a common source of silent RAG quality loss.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

import anyio
import numpy as np
from fastapi import FastAPI, HTTPException
from fastembed import TextEmbedding

from ragops_common.app_factory import instrument_app
from ragops_common.config import get_settings
from ragops_common.logging import get_logger
from ragops_common.metrics import (
    EMBEDDING_BATCH,
    EMBEDDING_LATENCY,
    EMBEDDING_TEXTS,
)
from ragops_common.schemas import EmbedRequest, EmbedResponse

settings = get_settings()
log = get_logger("embedding")
state: dict = {"model": None, "limiter": None}


def load_model() -> TextEmbedding:
    log.info("embedding_model_loading", extra={"model": settings.embedding_model})
    started = time.perf_counter()
    model = TextEmbedding(
        model_name=settings.embedding_model,
        cache_dir=settings.embedding_cache_dir,
        threads=settings.embedding_threads,
    )
    list(model.embed(["warmup query"]))  # force graph initialisation
    log.info(
        "embedding_model_loaded",
        extra={"model": settings.embedding_model, "load_ms": round((time.perf_counter() - started) * 1000, 1)},
    )
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = await anyio.to_thread.run_sync(load_model)
    state["limiter"] = anyio.CapacityLimiter(max(1, settings.embedding_concurrency))
    yield
    state["model"] = None


app = FastAPI(
    title="RAGOps Embedding Service",
    version="1.0.0",
    description="ONNX CPU embeddings (bge-small-en-v1.5, 384-d) for indexing and querying.",
    lifespan=lifespan,
)


async def readiness() -> dict:
    from ragops_common.qdrant_store import healthcheck as qdrant_health

    model_ready = state.get("model") is not None
    qdrant_ok, qdrant_detail = await anyio.to_thread.run_sync(qdrant_health)
    return {
        "ready": model_ready,
        "model": settings.embedding_model,
        "vector_size": settings.vector_size,
        "qdrant": "ok" if qdrant_ok else qdrant_detail,
    }


instrument_app(app, "embedding", ready_check=readiness)


@app.post("/embed", response_model=EmbedResponse, tags=["inference"])
async def embed(payload: EmbedRequest) -> EmbedResponse:
    model: TextEmbedding = state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Embedding model is still loading")

    texts = [t[: settings.embedding_max_chars].strip() or " " for t in payload.texts]
    if len(texts) > settings.embedding_max_texts:
        raise HTTPException(
            status_code=413,
            detail=f"At most {settings.embedding_max_texts} texts per request",
        )
    total_chars = sum(len(t) for t in texts)
    if total_chars > settings.embedding_max_chars * settings.embedding_max_texts:
        raise HTTPException(status_code=413, detail="Embedding payload too large")

    started = time.perf_counter()
    try:
        async with state["limiter"]:
            vectors = await anyio.to_thread.run_sync(
                lambda: _run(model, texts, payload.kind), abandon_on_cancel=True
            )
    except Exception as exc:  # noqa: BLE001
        log.exception("embedding_failed", extra={"kind": payload.kind, "batch": len(texts)})
        raise HTTPException(status_code=500, detail=f"Embedding failed: {type(exc).__name__}") from exc

    elapsed = time.perf_counter() - started
    EMBEDDING_LATENCY.labels("embedding", settings.embedding_model, payload.kind).observe(elapsed)
    EMBEDDING_TEXTS.labels("embedding", payload.kind).inc(len(texts))
    EMBEDDING_BATCH.labels("embedding").observe(len(texts))
    log.info(
        "embedded",
        extra={"kind": payload.kind, "batch": len(texts), "chars": total_chars,
               "duration_ms": round(elapsed * 1000, 2)},
    )
    return EmbedResponse(
        vectors=vectors,
        dim=len(vectors[0]) if vectors else 0,
        model=settings.embedding_model,
        count=len(vectors),
    )


def _run(model: TextEmbedding, texts: list[str], kind: str) -> list[list[float]]:
    if kind == "query":
        vectors = list(model.query_embed(texts, batch_size=settings.embedding_batch_size))
    else:
        vectors = list(model.passage_embed(texts, batch_size=settings.embedding_batch_size))
    return [np.asarray(v, dtype=np.float32).tolist() for v in vectors]
