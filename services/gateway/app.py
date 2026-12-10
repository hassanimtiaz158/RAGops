"""API gateway: the only public entry point.

Responsibilities: orchestration, request identity, timeouts, graceful
degradation and end-to-end metrics. Keeping this logic here means retrieval
and generation stay independently scalable and reusable by evaluation and
load-testing clients.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from ragops_common.app_factory import instrument_app
from ragops_common.config import get_settings
from ragops_common.logging import get_logger, request_id_ctx
from ragops_common.metrics import (
    RAG_CONTEXT_CHUNKS,
    RAG_LATENCY,
    RAG_REQUESTS,
    RAG_STAGE,
)
from ragops_common.qdrant_store import collection_stats, get_client
from ragops_common.schemas import QueryRequest, QueryResponse, Timings
from ragops_common.service_http import ServiceClient, UpstreamError

settings = get_settings()
log = get_logger("gateway")
state: dict = {"retrieval": None, "generation": None}

ABSTAIN_LOW_CONFIDENCE = (
    "I could not find sufficient information in the available policy wordings to answer this "
    "question confidently. Please consult the relevant policy document or contact the insurer."
)

# Obvious policy mentions are routed to that document so a broad question does
# not pull chunks from unrelated policies. An explicit doc_ids filter wins.
_DOC_ROUTES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("personal accident", "muhafiz", "24 hour personal accident", "accidental death",
         "permanent disablement"),
        "personal-accident-insurance-policy-wording",
    ),
    (
        ("motor insurance", "motor policy", "car insurance", "vehicle insurance", "motor claim"),
        "motor-insurance-policy-wording",
    ),
    (
        ("home insurance", "home policy", "house insurance", "household insurance"),
        "home-insurance-policy-wording",
    ),
    (
        ("domestic air", "domestic travel", "local flight"),
        "domestic-air-travel-policy-wording",
    ),
    (
        ("international travel", "travel insurance", "trip cancellation", "covered trip",
         "schedule of countries", "medical evacuation", "baggage"),
        "policy-wording-scheduleex-countries",
    ),
)


def route_doc_ids(question: str) -> list[str] | None:
    lowered = question.lower()
    for keywords, doc_id in _DOC_ROUTES:
        if any(keyword in lowered for keyword in keywords):
            return [doc_id]
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["retrieval"] = ServiceClient(
        settings.retrieval_url, timeout=settings.retrieval_timeout_s, service="gateway"
    )
    state["generation"] = ServiceClient(
        settings.generation_url, timeout=settings.generation_timeout_s, service="gateway"
    )
    yield
    await state["retrieval"].aclose()
    await state["generation"].aclose()


app = FastAPI(
    title="RAGOps API Gateway",
    version="1.0.0",
    description=(
        "Insurance policy question answering. Retrieves from Qdrant, generates with an LLM, "
        "cites page-level sources and abstains when the corpus lacks evidence."
    ),
    lifespan=lifespan,
)


async def readiness() -> dict:
    retrieval_ok, retrieval_payload = (
        await state["retrieval"].health("/ready") if state.get("retrieval") else (False, None)
    )
    generation_ok, generation_payload = (
        await state["generation"].health("/ready") if state.get("generation") else (False, None)
    )
    return {
        "ready": retrieval_ok and generation_ok,
        "retrieval": retrieval_payload,
        "generation": generation_payload,
    }


instrument_app(app, "gateway", ready_check=readiness)

_STATIC = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
async def home() -> HTMLResponse:
    if _STATIC.exists():
        return HTMLResponse(_STATIC.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>RAGOps gateway</h1><p>See <a href='/docs'>/docs</a>.</p>")


@app.post("/v1/query", response_model=QueryResponse, tags=["rag"])
async def query(payload: QueryRequest) -> QueryResponse:
    request_id = request_id_ctx.get()
    started = time.perf_counter()
    top_k = payload.top_k or settings.top_k

    # --- retrieval --------------------------------------------------------
    retrieval_started = time.perf_counter()
    try:
        doc_ids = payload.doc_ids if payload.doc_ids is not None else route_doc_ids(payload.question)
        retrieval = await state["retrieval"].post_json(
            "/retrieve",
            {
                "query": payload.question,
                "top_k": top_k,
                "doc_ids": doc_ids,
                "sections": payload.sections,
                "rerank": payload.rerank,
            },
            timeout=settings.retrieval_timeout_s,
        )
    except UpstreamError as exc:
        RAG_REQUESTS.labels("gateway", "retrieval_error").inc()
        RAG_STAGE.labels("gateway", "retrieval").observe(time.perf_counter() - retrieval_started)
        log.error("retrieval_unavailable", extra={"reason": exc.reason, "status": exc.status})
        raise HTTPException(
            status_code=503, detail="Retrieval service unavailable, please retry"
        ) from exc

    retrieval_s = time.perf_counter() - retrieval_started
    RAG_STAGE.labels("gateway", "retrieval").observe(retrieval_s)
    chunks = retrieval["chunks"]
    RAG_CONTEXT_CHUNKS.labels("gateway").observe(len(chunks))

    # --- abstain before spending tokens ----------------------------------
    if not chunks or retrieval.get("abstain_hint"):
        reason = "no_context" if not chunks else "low_retrieval_confidence"
        elapsed = time.perf_counter() - started
        RAG_REQUESTS.labels("gateway", "abstained").inc()
        RAG_LATENCY.labels("gateway").observe(elapsed)
        log.info(
            "query_abstained",
            extra={"reason": reason, "top_score": retrieval.get("top_score"), "chunks": len(chunks)},
        )
        return QueryResponse(
            request_id=request_id,
            question=payload.question,
            answer=ABSTAIN_LOW_CONFIDENCE,
            abstained=True,
            abstain_reason=reason,
            citations=[],
            context=chunks if payload.include_context else None,
            timings=Timings(
                embed_ms=retrieval.get("timings_ms", {}).get("embed", 0.0),
                retrieve_ms=retrieval_s * 1000,
                generate_ms=0.0,
                total_ms=elapsed * 1000,
            ),
            usage={"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
            model="none",
        )

    # --- generation -------------------------------------------------------
    generation_started = time.perf_counter()
    try:
        generation = await state["generation"].post_json(
            "/generate",
            {"query": payload.question, "chunks": chunks, "request_id": request_id},
            timeout=settings.generation_timeout_s,
        )
    except UpstreamError as exc:
        RAG_REQUESTS.labels("gateway", "generation_error").inc()
        RAG_STAGE.labels("gateway", "generation").observe(time.perf_counter() - generation_started)
        log.error("generation_unavailable", extra={"reason": exc.reason, "status": exc.status})
        raise HTTPException(
            status_code=502, detail="Answer generation temporarily unavailable, please retry"
        ) from exc

    generation_s = time.perf_counter() - generation_started
    RAG_STAGE.labels("gateway", "generation").observe(generation_s)
    elapsed = time.perf_counter() - started

    outcome = "abstained" if generation.get("abstained") else "answered"
    RAG_REQUESTS.labels("gateway", outcome).inc()
    RAG_LATENCY.labels("gateway").observe(elapsed)

    response = QueryResponse(
        request_id=request_id,
        question=payload.question,
        answer=generation["answer"],
        abstained=bool(generation.get("abstained")),
        abstain_reason=generation.get("reason"),
        citations=generation.get("citations", []),
        context=chunks if payload.include_context else None,
        timings=Timings(
            embed_ms=retrieval.get("timings_ms", {}).get("embed", 0.0),
            retrieve_ms=retrieval_s * 1000,
            generate_ms=generation_s * 1000,
            total_ms=elapsed * 1000,
        ),
        usage=generation.get("usage", {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}),
        model=generation.get("model", "unknown"),
    )

    log.info(
        "query_completed",
        extra={
            "outcome": outcome,
            "top_score": retrieval.get("top_score"),
            "chunks": len(chunks),
            "cited": len(response.citations),
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "cost_usd": response.usage.cost_usd,
            "total_ms": round(elapsed * 1000, 1),
        },
    )
    return response


@app.get("/v1/stats", tags=["ops"])
async def stats() -> dict:
    client = get_client(settings, timeout=3.0)
    try:
        qdrant = collection_stats(client, settings)
    finally:
        client.close()
    return {
        "collection": settings.collection_name,
        "vector_store": qdrant,
        "llm": {"provider": settings.llm_provider, "model": settings.resolved_llm_model},
        "chunking": {
            "chunk_size_tokens": settings.chunk_size_tokens,
            "chunk_overlap_pct": settings.chunk_overlap_pct,
            "top_k": settings.top_k,
            "min_score": settings.min_score,
            "rerank_enabled": settings.rerank_enabled,
        },
    }


@app.get("/v1/upstreams", tags=["ops"])
async def upstreams() -> dict:
    payload = {}
    for name in ("retrieval", "generation"):
        client: ServiceClient = state[name]
        payload[name] = {
            "target": f"{client.host}:{client.port}",
            "replicas": [ep.host for ep in client.endpoints()],
            "healthy": (await client.health("/health"))[0],
        }
    return payload
