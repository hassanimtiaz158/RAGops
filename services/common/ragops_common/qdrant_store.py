"""Qdrant access: collection bootstrap, metadata indexes and stats."""

from __future__ import annotations

import logging

from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http import models as qm

from .config import Settings, get_settings

log = logging.getLogger("ragops.qdrant")

PAYLOAD_INDEXES: dict[str, str] = {
    "doc_id": "keyword",
    "doc_sha256": "keyword",
    "page": "integer",
    "section": "keyword",
}


def get_client(settings: Settings | None = None, timeout: float | None = None) -> QdrantClient:
    s = settings or get_settings()
    return QdrantClient(
        url=s.qdrant_url,
        api_key=s.qdrant_api_key,
        timeout=s.qdrant_timeout_s if timeout is None else timeout,
        prefer_grpc=False,
    )


def get_async_client(settings: Settings | None = None) -> AsyncQdrantClient:
    s = settings or get_settings()
    return AsyncQdrantClient(
        url=s.qdrant_url,
        api_key=s.qdrant_api_key,
        timeout=s.qdrant_timeout_s,
    )


def _distance(name: str) -> qm.Distance:
    return {
        "cosine": qm.Distance.COSINE,
        "dot": qm.Distance.DOT,
        "euclid": qm.Distance.EUCLID,
    }.get(name.lower(), qm.Distance.COSINE)


def ensure_collection(client: QdrantClient, settings: Settings | None = None) -> bool:
    """Create the collection and payload indexes if missing.

    Returns True when the collection was created by this call.  Safe to call
    concurrently from every replica: creation races are treated as success.
    """
    s = settings or get_settings()
    name = s.collection_name
    created = False
    try:
        exists = client.collection_exists(name)
    except Exception:  # older server / transient network
        exists = any(c.name == name for c in client.get_collections().collections)

    if not exists:
        try:
            client.create_collection(
                collection_name=name,
                vectors_config=qm.VectorParams(
                    size=s.vector_size,
                    distance=_distance(s.distance),
                    on_disk=False,
                ),
                shard_number=max(1, s.shard_number),
                replication_factor=max(1, s.replication_factor),
                write_consistency_factor=1,
                on_disk_payload=False,
            )
            created = True
            log.info("collection_created", extra={"collection": name, "vector_size": s.vector_size,
                                                  "shards": s.shard_number, "replicas": s.replication_factor})
        except Exception as exc:  # noqa: BLE001 - concurrent creation is expected
            if "already exists" not in str(exc).lower():
                raise

    for field, schema in PAYLOAD_INDEXES.items():
        try:
            client.create_payload_index(collection_name=name, field_name=field, field_schema=schema)
        except Exception as exc:  # noqa: BLE001
            message = str(exc).lower()
            if "already exists" not in message and "already indexed" not in message:
                log.warning("payload_index_failed", extra={"field": field, "error": str(exc)[:200]})

    return created


def build_filter(
    doc_ids: list[str] | None = None,
    sections: list[str] | None = None,
    doc_sha256: str | None = None,
) -> qm.Filter | None:
    must: list[qm.FieldCondition] = []
    if doc_ids:
        must.append(qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=doc_ids)))
    if sections:
        must.append(qm.FieldCondition(key="section", match=qm.MatchAny(any=sections)))
    if doc_sha256:
        must.append(qm.FieldCondition(key="doc_sha256", match=qm.MatchValue(value=doc_sha256)))
    return qm.Filter(must=must) if must else None


def collection_stats(client: QdrantClient, settings: Settings | None = None) -> dict:
    s = settings or get_settings()
    try:
        info = client.get_collection(s.collection_name)
    except Exception as exc:  # noqa: BLE001
        return {"status": "unavailable", "error": str(exc)[:200]}

    vectors = getattr(info.config.params, "vectors", None)
    size = getattr(vectors, "size", None) if vectors is not None and not isinstance(vectors, dict) else None
    return {
        "status": str(info.status).split(".")[-1],
        "points_count": info.points_count,
        "indexed_vectors_count": info.indexed_vectors_count,
        "segments_count": info.segments_count,
        "vector_size": size,
        "shard_number": getattr(info.config.params, "shard_number", None),
        "replication_factor": getattr(info.config.params, "replication_factor", None),
        "disk_data_size_bytes": getattr(info, "disk_data_size", None),
    }


def healthcheck(settings: Settings | None = None) -> tuple[bool, str]:
    s = settings or get_settings()
    try:
        client = get_client(s, timeout=3.0)
        try:
            client.get_collection(s.collection_name)
        finally:
            client.close()
        return True, "ok"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)[:200]
