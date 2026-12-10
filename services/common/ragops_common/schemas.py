"""Wire contracts shared by the services and the evaluation/load tools."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=256)
    kind: Literal["passage", "query"] = "passage"


class EmbedResponse(BaseModel):
    vectors: list[list[float]]
    dim: int
    model: str
    count: int


class RetrievedChunk(BaseModel):
    chunk_id: str
    score: float
    text: str
    doc_id: str
    doc_title: str
    page: int
    page_end: int | None = None
    section: str | None = None
    doc_sha256: str | None = None


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_ids: list[str] | None = None
    sections: list[str] | None = None
    rerank: bool | None = None


class RetrieveResponse(BaseModel):
    query: str
    chunks: list[RetrievedChunk]
    top_score: float
    abstain_hint: bool
    embedding_model: str
    rerank_used: bool
    timings_ms: dict[str, float]


class GenerateRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    request_id: str | None = None
    max_tokens: int | None = Field(default=None, ge=32, le=2000)


class Citation(BaseModel):
    marker: int
    chunk_id: str
    doc_id: str
    doc_title: str
    page: int
    section: str | None = None
    score: float
    snippet: str


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class GenerateResponse(BaseModel):
    answer: str
    abstained: bool
    reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    model: str
    provider: str
    latency_ms: float


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_ids: list[str] | None = None
    sections: list[str] | None = None
    rerank: bool | None = None
    include_context: bool = False


class Timings(BaseModel):
    embed_ms: float = 0.0
    retrieve_ms: float = 0.0
    generate_ms: float = 0.0
    total_ms: float = 0.0


class QueryResponse(BaseModel):
    request_id: str
    question: str
    answer: str
    abstained: bool
    abstain_reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    context: list[RetrievedChunk] | None = None
    timings: Timings
    usage: Usage
    model: str


class ErrorEnvelope(BaseModel):
    error: dict
