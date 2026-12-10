"""Prometheus instrumentation shared by all services.

Every metric carries a ``service`` label so a single Grafana dashboard can
compare stages.  Histograms follow Prometheus conventions (seconds, not ms).
"""

from __future__ import annotations

import time

from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0, 6.0, 8.0, 12.0, 20.0, 35.0, 60.0)

HTTP_REQUESTS = Counter(
    "ragops_http_requests_total",
    "HTTP requests handled, by route and status code.",
    ["service", "method", "route", "status"],
)
HTTP_LATENCY = Histogram(
    "ragops_http_request_duration_seconds",
    "HTTP request latency per route.",
    ["service", "method", "route"],
    buckets=LATENCY_BUCKETS,
)
HTTP_IN_FLIGHT = Gauge(
    "ragops_http_in_flight",
    "Requests currently being processed.",
    ["service"],
)

EMBEDDING_LATENCY = Histogram(
    "ragops_embedding_duration_seconds",
    "Embedding inference latency.",
    ["service", "model", "kind"],
    buckets=(0.002, 0.005, 0.01, 0.02, 0.04, 0.06, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0),
)
EMBEDDING_TEXTS = Counter(
    "ragops_embedding_texts_total",
    "Texts embedded.",
    ["service", "kind"],
)
EMBEDDING_BATCH = Histogram(
    "ragops_embedding_batch_size",
    "Texts per embedding request.",
    ["service"],
    buckets=(1, 2, 4, 8, 16, 32, 64),
)

RETRIEVAL_LATENCY = Histogram(
    "ragops_retrieval_duration_seconds",
    "Total retrieval latency (embedding + vector search + rerank).",
    ["service"],
    buckets=LATENCY_BUCKETS,
)
RETRIEVAL_STAGE = Histogram(
    "ragops_retrieval_stage_duration_seconds",
    "Retrieval stage latency.",
    ["service", "stage"],
    buckets=(0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0),
)
RETRIEVAL_TOP_SCORE = Histogram(
    "ragops_retrieval_top_score",
    "Similarity score of the best retrieved chunk.",
    ["service"],
    buckets=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0),
)
RETRIEVAL_CHUNKS = Histogram(
    "ragops_retrieval_chunks_returned",
    "Number of chunks returned to the caller.",
    ["service"],
    buckets=(0, 1, 2, 3, 5, 8, 10, 15, 20, 30),
)
RETRIEVAL_ABSTAIN_HINTS = Counter(
    "ragops_retrieval_abstain_hints_total",
    "Retrievals whose best score fell below the abstention threshold.",
    ["service"],
)

LLM_LATENCY = Histogram(
    "ragops_llm_request_duration_seconds",
    "LLM API call latency.",
    ["service", "model", "mode"],
    buckets=(0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 35.0, 60.0),
)
LLM_TOKENS = Counter(
    "ragops_llm_tokens_total",
    "Tokens consumed or produced.",
    ["service", "model", "type"],
)
LLM_COST = Counter(
    "ragops_llm_cost_usd_total",
    "Estimated LLM spend in USD.",
    ["service", "model"],
)
LLM_ERRORS = Counter(
    "ragops_llm_errors_total",
    "LLM call failures by reason.",
    ["service", "model", "reason"],
)
LLM_ABSTENTIONS = Counter(
    "ragops_llm_abstentions_total",
    "Answers withheld because the context was insufficient.",
    ["service", "reason"],
)

RAG_REQUESTS = Counter(
    "ragops_rag_requests_total",
    "Public query outcomes.",
    ["service", "outcome"],
)
RAG_LATENCY = Histogram(
    "ragops_rag_end_to_end_seconds",
    "End-to-end query latency observed by the gateway.",
    ["service"],
    buckets=LATENCY_BUCKETS,
)
RAG_STAGE = Histogram(
    "ragops_rag_stage_seconds",
    "Per-stage latency observed by the gateway.",
    ["service", "stage"],
    buckets=LATENCY_BUCKETS,
)
RAG_CONTEXT_CHUNKS = Histogram(
    "ragops_rag_context_chunks",
    "Chunks placed in the prompt.",
    ["service"],
    buckets=(0, 1, 2, 3, 5, 8, 10, 15, 20),
)
UPSTREAM_ERRORS = Counter(
    "ragops_upstream_errors_total",
    "Failures calling an upstream service, by target and reason.",
    ["service", "target", "reason"],
)

INGESTION_DOCUMENTS = Counter(
    "ragops_ingestion_documents_total",
    "Documents processed by ingestion.",
    ["service", "status"],
)
INGESTION_CHUNKS = Counter(
    "ragops_ingestion_chunks_total",
    "Chunks written to the vector store.",
    ["service", "outcome"],
)
INGESTION_STAGE = Histogram(
    "ragops_ingestion_stage_duration_seconds",
    "Ingestion pipeline stage latency.",
    ["service", "stage"],
    buckets=(0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0),
)
INGESTION_ERRORS = Counter(
    "ragops_ingestion_errors_total",
    "Ingestion failures by stage.",
    ["service", "stage"],
)
INGESTION_QUEUE_DEPTH = Gauge(
    "ragops_ingestion_queue_depth",
    "Pending ingestion jobs.",
    ["service"],
)
INGESTION_PAGES_OCR = Counter(
    "ragops_ingestion_pages_ocr_total",
    "PDF pages that required OCR.",
    ["service"],
)

VECTOR_POINTS = Gauge(
    "ragops_vector_store_points",
    "Points stored in the collection.",
    ["service", "collection"],
)
VECTOR_INDEXED = Gauge(
    "ragops_vector_store_indexed_vectors",
    "Indexed vectors in the collection.",
    ["service", "collection"],
)
VECTOR_SEGMENTS = Gauge(
    "ragops_vector_store_segments",
    "Segments in the collection.",
    ["service", "collection"],
)
VECTOR_STORAGE = Gauge(
    "ragops_vector_store_storage_bytes",
    "On-disk vector storage size.",
    ["service", "collection"],
)

# Populated by create_app; used by domain metrics below.
SERVICE_NAME = "ragops"


class metrics_middleware:
    """ASGI middleware timing every request and counting status codes."""

    def __init__(self, app, service: str) -> None:
        self.app = app
        self.service = service

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start = time.perf_counter()
        status_holder = {"status": 500}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
            await send(message)

        HTTP_IN_FLIGHT.labels(self.service).inc()
        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            HTTP_IN_FLIGHT.labels(self.service).dec()
            elapsed = time.perf_counter() - start
            route = scope.get("route")
            path = getattr(route, "path", None) or _fallback_path(scope.get("path", "unknown"))
            HTTP_REQUESTS.labels(self.service, scope["method"], path, str(status_holder["status"])).inc()
            HTTP_LATENCY.labels(self.service, scope["method"], path).observe(elapsed)


def _fallback_path(path: str) -> str:
    """Avoid unbounded label cardinality for unmatched URLs."""
    return "/__unmatched__" if path not in ("/", "/metrics", "/health", "/ready") else path


def mount_metrics(app: FastAPI) -> None:
    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
