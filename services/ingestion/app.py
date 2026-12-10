"""Ingestion service: offline pipeline exposed as a REST API.

Endpoints
---------
POST /ingest            enqueue documents already on the shared volume
POST /ingest/upload     upload a PDF (validated) and enqueue it
GET  /ingest/jobs       recent jobs
GET  /ingest/jobs/{id}  one job, with per-document results
GET  /ingest/documents  indexed documents and chunk counts from Qdrant
POST /admin/reset       drop + recreate the collection (experiments)

The service is horizontally scalable by running multiple containers, and
vertically by ``INGESTION_WORKERS`` concurrent workers inside one container.
Because Qdrant is the source of truth for duplicate detection, workers can
run in parallel without coordination.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import anyio
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm

from ragops_common.app_factory import instrument_app
from ragops_common.config import get_settings
from ragops_common.logging import get_logger
from ragops_common.metrics import INGESTION_QUEUE_DEPTH
from ragops_common.qdrant_store import collection_stats, ensure_collection, get_client
from ragops_common.service_http import ServiceClient

from pipeline import ChunkingOverrides, ingest_document, resolve_overrides

settings = get_settings()
log = get_logger("ingestion")
state: dict = {
    "queue": None,
    "jobs": {},
    "workers": [],
    "qdrant": None,
    "embedder": None,
    "boot_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
}
MAX_JOBS = 100


@dataclass
class Job:
    overrides: ChunkingOverrides
    documents: list[dict] = field(default_factory=list)
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "queued"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    started_at: str | None = None
    finished_at: str | None = None
    event: asyncio.Event = field(default_factory=asyncio.Event)

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "overrides": {
                "chunk_size_tokens": self.overrides.chunk_size_tokens,
                "chunk_overlap_pct": self.overrides.chunk_overlap_pct,
                "pipeline_version": self.overrides.pipeline_version,
            },
            "documents": self.documents,
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    await anyio.to_thread.run_sync(lambda: ensure_collection(get_client(settings), settings))
    state["qdrant"] = AsyncQdrantClient(
        url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=settings.qdrant_timeout_s
    )
    state["embedder"] = ServiceClient(settings.embedding_url, timeout=120.0, service="ingestion")
    state["queue"] = asyncio.Queue(maxsize=settings.ingestion_queue_size)

    workers = settings.ingestion_workers
    state["workers"] = [asyncio.create_task(_worker_loop(i), name=f"ingest-worker-{i}") for i in range(workers)]
    log.info("ingestion_ready", extra={"workers": workers, "queue_size": settings.ingestion_queue_size})

    stats_task = asyncio.create_task(_stats_loop())

    if settings.ingest_on_startup:
        asyncio.create_task(_startup_scan())

    yield

    stats_task.cancel()
    for task in state["workers"]:
        task.cancel()
    await asyncio.gather(*state["workers"], return_exceptions=True)
    await state["embedder"].aclose()
    await state["qdrant"].close()


app = FastAPI(
    title="RAGOps Ingestion Service",
    version="1.0.0",
    description="Parses (with OCR fallback), chunks, embeds and indexes policy PDFs into Qdrant.",
    lifespan=lifespan,
)


async def readiness() -> dict:
    from ragops_common.qdrant_store import healthcheck as qdrant_health

    qdrant_ok, detail = await anyio.to_thread.run_sync(qdrant_health)
    embedder_ok, _ = await state["embedder"].health("/ready") if state.get("embedder") else (False, None)
    queue = state.get("queue")
    return {
        "ready": qdrant_ok and embedder_ok,
        "qdrant": "ok" if qdrant_ok else detail,
        "embedding": "ok" if embedder_ok else "unavailable",
        "queue_depth": queue.qsize() if queue else 0,
        "workers": len(state["workers"]),
        "ocr_backend": settings.ocr_backend,
    }


instrument_app(app, "ingestion", ready_check=readiness)


async def _worker_loop(index: int) -> None:
    queue: asyncio.Queue = state["queue"]
    while True:
        item = await queue.get()
        INGESTION_QUEUE_DEPTH.labels("ingestion").set(queue.qsize())
        job: Job = item["job"]
        doc: dict = item["document"]
        try:
            job.status = "running"
            job.started_at = job.started_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
            log.info("ingestion_started", extra={"job_id": job.job_id, "file": Path(doc["path"]).name,
                                                 "worker": index})
            result = await ingest_document(
                Path(doc["path"]),
                settings=settings,
                embedder=state["embedder"],
                qdrant=state["qdrant"],
                overrides=job.overrides,
            )
            doc.update(result)
            if result["status"] == "indexed":
                _append_manifest(result)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            doc.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:300]})
            log.exception("ingestion_worker_crash", extra={"job_id": job.job_id, "file": doc.get("path")})
        finally:
            queue.task_done()
            INGESTION_QUEUE_DEPTH.labels("ingestion").set(queue.qsize())
            if all(d.get("status") not in ("queued", "running") for d in job.documents):
                job.status = _job_status(job.documents)
                job.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                job.event.set()
                log.info("ingestion_job_finished", extra={"job_id": job.job_id, "status": job.status,
                                                          "documents": len(job.documents)})


def _job_status(documents: list[dict]) -> str:
    statuses = {d.get("status") for d in documents}
    if statuses <= {"indexed", "duplicate"}:
        return "completed"
    if "indexed" in statuses or "duplicate" in statuses:
        return "partial"
    return "failed"


def _append_manifest(result: dict) -> None:
    import json

    path = settings.processed_path / "manifest.jsonl"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({**result, "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
    except Exception as exc:  # noqa: BLE001
        log.warning("manifest_write_failed", extra={"error": str(exc)[:150]})


def _new_job(overrides: ChunkingOverrides) -> Job:
    job = Job(overrides=overrides)
    state["jobs"][job.job_id] = job
    while len(state["jobs"]) > MAX_JOBS:
        oldest = next(iter(state["jobs"]))
        state["jobs"].pop(oldest, None)
    return job


async def _enqueue(paths: list[Path], overrides: ChunkingOverrides, wait: bool) -> dict:
    job = _new_job(overrides)
    for path in paths:
        job.documents.append({"path": str(path), "status": "queued"})
    for index, path in enumerate(paths):
        try:
            state["queue"].put_nowait({"job": job, "document": job.documents[index]})
        except asyncio.QueueFull as exc:
            job.documents[index]["status"] = "failed"
            job.documents[index]["error"] = "ingestion queue full (backpressure)"
            log.error("ingestion_queue_full", extra={"file": path.name})
            if not any(d["status"] == "queued" for d in job.documents):
                job.status = "failed"
                job.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                job.event.set()
            raise HTTPException(status_code=429, detail="Ingestion queue is full, retry later") from exc
    INGESTION_QUEUE_DEPTH.labels("ingestion").set(state["queue"].qsize())

    if not wait:
        return {"job": job.to_dict(), "accepted": len(paths)}

    try:
        await asyncio.wait_for(job.event.wait(), timeout=900)
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Ingestion job did not finish within 15 minutes") from exc
    return {"job": job.to_dict()}


def _safe_path(raw: str) -> Path:
    root = settings.raw_dir.resolve()
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if root not in resolved.parents and resolved != root:
        raise HTTPException(status_code=400, detail="Path must be inside the data directory")
    if resolved.suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Only PDF documents are supported")
    if not resolved.exists():
        raise HTTPException(status_code=404, detail=f"Document not found: {Path(raw).name}")
    return resolved


@app.post("/ingest", tags=["ingestion"])
async def ingest(
    request: Request,
    paths: list[str] | None = Query(default=None, description="PDF paths inside DATA_DIR"),
    scan: bool = Query(default=False, description="Ingest every PDF in DATA_DIR"),
    wait: bool = Query(default=True, description="Return after the job finishes"),
    chunk_size_tokens: int | None = Query(default=None, ge=128, le=2048),
    chunk_overlap_pct: int | None = Query(default=None, ge=0, le=50),
    pipeline_version: str | None = Query(default=None, max_length=40),
) -> dict:
    _authorise(request)
    if scan:
        targets = sorted(settings.raw_dir.glob("*.pdf"))
        if not targets:
            raise HTTPException(status_code=404, detail="No PDFs found in the data directory")
    elif paths:
        targets = [_safe_path(p) for p in paths]
    else:
        raise HTTPException(status_code=400, detail="Provide paths or scan=true")

    overrides = resolve_overrides(
        settings,
        {
            "chunk_size_tokens": chunk_size_tokens,
            "chunk_overlap_pct": chunk_overlap_pct,
            "pipeline_version": pipeline_version,
        },
    )
    log.info("ingestion_job_created", extra={"documents": len(targets), "wait": wait,
                                             "chunk_size_tokens": overrides.chunk_size_tokens,
                                             "chunk_overlap_pct": overrides.chunk_overlap_pct})
    return await _enqueue(targets, overrides, wait)


@app.post("/ingest/upload", tags=["ingestion"])
async def upload(
    request: Request,
    file: UploadFile = File(...),
    wait: bool = Query(default=True),
    chunk_size_tokens: int | None = Query(default=None, ge=128, le=2048),
    chunk_overlap_pct: int | None = Query(default=None, ge=0, le=50),
    pipeline_version: str | None = Query(default=None, max_length=40),
) -> dict:
    _authorise(request)
    name = os.path.basename(file.filename or "upload.pdf")
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Only .pdf uploads are accepted")

    data = await file.read()
    if not data.startswith(b"%PDF"):
        log.warning("upload_rejected", extra={"file": name, "reason": "not_a_pdf", "bytes": len(data)})
        raise HTTPException(status_code=422, detail="Uploaded file is not a valid PDF")
    if len(data) > settings.max_pdf_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"PDF exceeds {settings.max_pdf_mb} MB")

    upload_dir = settings.raw_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    target = upload_dir / safe_name
    await anyio.to_thread.run_sync(lambda: target.write_bytes(data))

    overrides = resolve_overrides(
        settings,
        {"chunk_size_tokens": chunk_size_tokens, "chunk_overlap_pct": chunk_overlap_pct,
         "pipeline_version": pipeline_version},
    )
    return await _enqueue([target], overrides, wait)


@app.get("/ingest/jobs", tags=["ingestion"])
async def list_jobs() -> dict:
    jobs = list(state["jobs"].values())[-25:]
    return {"jobs": [j.to_dict() for j in reversed(jobs)]}


@app.get("/ingest/jobs/{job_id}", tags=["ingestion"])
async def get_job(job_id: str) -> dict:
    job = state["jobs"].get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()


@app.get("/ingest/documents", tags=["ingestion"])
async def documents() -> dict:
    client = get_client(settings, timeout=10.0)
    try:
        counts: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=settings.collection_name,
                limit=512,
                offset=offset,
                with_payload=["doc_id", "doc_title", "pages", "pipeline_version", "chunk_size_tokens",
                              "chunk_overlap_pct", "ocr_pages"],
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                key = payload.get("doc_id", "unknown")
                entry = counts.setdefault(
                    key,
                    {"doc_id": key, "title": payload.get("doc_title"), "chunks": 0,
                     "pages": payload.get("pages"), "pipeline_version": payload.get("pipeline_version"),
                     "chunk_size_tokens": payload.get("chunk_size_tokens"),
                     "chunk_overlap_pct": payload.get("chunk_overlap_pct")},
                )
                entry["chunks"] += 1
            if offset is None:
                break
        return {"documents": sorted(counts.values(), key=lambda d: d["doc_id"]),
                "collection": collection_stats(client, settings)}
    finally:
        client.close()


@app.post("/admin/reset", tags=["ops"])
async def reset(request: Request, confirm: bool = Query(default=False)) -> dict:
    _authorise(request)
    if not confirm:
        raise HTTPException(status_code=400, detail="Pass confirm=true to delete the collection")
    client = get_client(settings, timeout=30.0)
    try:
        if client.collection_exists(settings.collection_name):
            client.delete_collection(settings.collection_name)
        ensure_collection(client, settings)
        return {"reset": True, "collection": settings.collection_name}
    finally:
        client.close()


def _authorise(request: Request) -> None:
    if settings.admin_token and request.headers.get("x-admin-token") != settings.admin_token:
        raise HTTPException(status_code=401, detail="Invalid admin token")


async def _stats_loop() -> None:
    """Export Qdrant collection statistics as Prometheus gauges."""
    from ragops_common.metrics import VECTOR_INDEXED, VECTOR_POINTS, VECTOR_SEGMENTS, VECTOR_STORAGE

    while True:
        try:
            client = get_client(settings, timeout=5.0)
            try:
                stats = await anyio.to_thread.run_sync(lambda: collection_stats(client, settings))
            finally:
                client.close()
            collection = settings.collection_name
            if stats.get("points_count") is not None:
                VECTOR_POINTS.labels("ingestion", collection).set(stats["points_count"])
            if stats.get("indexed_vectors_count") is not None:
                VECTOR_INDEXED.labels("ingestion", collection).set(stats["indexed_vectors_count"])
            if stats.get("segments_count") is not None:
                VECTOR_SEGMENTS.labels("ingestion", collection).set(stats["segments_count"])
            if stats.get("disk_data_size_bytes") is not None:
                VECTOR_STORAGE.labels("ingestion", collection).set(stats["disk_data_size_bytes"])
        except Exception as exc:  # noqa: BLE001
            log.debug("stats_refresh_failed", extra={"error": str(exc)[:120]})
        await asyncio.sleep(15)


async def _startup_scan() -> None:
    """First boot: index the corpus without blocking readiness."""
    await asyncio.sleep(2)
    try:
        client = get_client(settings, timeout=5.0)
        try:
            stats = collection_stats(client, settings)
        finally:
            client.close()
        if (stats.get("points_count") or 0) > 0:
            log.info("startup_scan_skipped", extra={"points": stats.get("points_count")})
            return
        pdfs = sorted(settings.raw_dir.glob("*.pdf"))
        if not pdfs:
            log.warning("startup_scan_empty", extra={"dir": str(settings.raw_dir)})
            return
        log.info("startup_scan_started", extra={"documents": len(pdfs)})
        await _enqueue(pdfs, resolve_overrides(settings, None), wait=False)
    except Exception as exc:  # noqa: BLE001
        log.exception("startup_scan_failed", extra={"error": str(exc)[:200]})
