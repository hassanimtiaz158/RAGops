"""Generation service: prompt construction, LLM call, citations, abstention."""

from __future__ import annotations

import re
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from ragops_common.app_factory import instrument_app
from ragops_common.config import get_settings
from ragops_common.logging import get_logger
from ragops_common.metrics import LLM_ABSTENTIONS
from ragops_common.schemas import Citation, GenerateRequest, GenerateResponse, Usage

from llm import LLMError, build_llm
from prompts import build_context_block, build_user_prompt, system_prompt

settings = get_settings()
log = get_logger("generation")
state: dict = {"llm": None, "config_error": None}

_MARKER = re.compile(r"\[(\d{1,2})\]")
ABSTAIN_MESSAGE = (
    "I could not find sufficient information in the available policy wordings to answer this "
    "question. Please consult the relevant policy document or contact the insurer."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["llm"] = build_llm(settings)
    except Exception as exc:  # noqa: BLE001 - start degraded instead of crash-looping
        state["config_error"] = str(exc)[:300]
        log.error("llm_initialisation_failed", extra={"error": state["config_error"]})
    yield
    if state["llm"]:
        await state["llm"].aclose()


app = FastAPI(
    title="RAGOps Generation Service",
    version="1.0.0",
    description="Builds a grounded prompt, calls an OpenAI-compatible LLM, returns citations or abstains.",
    lifespan=lifespan,
)


async def readiness() -> dict:
    return {
        "ready": state["llm"] is not None,
        "provider": settings.llm_provider,
        "model": settings.resolved_llm_model,
        "llm_configured": settings.llm_configured,
        "config_error": state["config_error"],
        "mock_latency_ms": settings.mock_llm_latency_ms,
    }


instrument_app(app, "generation", ready_check=readiness)


@app.post("/generate", response_model=GenerateResponse, tags=["generation"])
async def generate(payload: GenerateRequest) -> GenerateResponse:
    started = time.perf_counter()
    model_name = settings.resolved_llm_model
    max_tokens = payload.max_tokens or settings.llm_max_tokens

    if state["llm"] is None:
        raise HTTPException(status_code=503, detail=f"LLM unavailable: {state['config_error']}")

    if not payload.chunks:
        LLM_ABSTENTIONS.labels("generation", "no_context").inc()
        log.info("abstained", extra={"reason": "no_context", "question_chars": len(payload.query)})
        return GenerateResponse(
            answer=ABSTAIN_MESSAGE,
            abstained=True,
            reason="no_context",
            citations=[],
            usage=Usage(),
            model=model_name,
            provider=settings.llm_provider,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    context, used_chunks = build_context_block(payload.chunks, settings.max_context_chars)
    system = system_prompt(settings.abstain_token)
    user = build_user_prompt(payload.query, context)

    try:
        result = await state["llm"].complete(
            system=system,
            user=user,
            context_texts=[c.text for c in used_chunks],
            question=payload.query,
            max_tokens=max_tokens,
        )
    except LLMError as exc:
        log.error("llm_call_failed", extra={"reason": exc.reason, "status": exc.status,
                                            "chunks": len(used_chunks)})
        raise HTTPException(
            status_code=503 if exc.reason in ("rate_limited", "timeout", "connection") else 502,
            detail=f"LLM call failed ({exc.reason})",
        ) from exc

    answer = result.text.strip()
    abstained = _is_abstention(answer)

    citations: list[Citation] = []
    if not abstained:
        citations = _collect_citations(answer, used_chunks)

    if abstained:
        LLM_ABSTENTIONS.labels("generation", "insufficient_context").inc()
        answer = ABSTAIN_MESSAGE

    log.info(
        "generated",
        extra={
            "provider": result.provider,
            "model": result.model,
            "chunks": len(used_chunks),
            "context_chars": len(context),
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost_usd": round(result.cost_usd, 6),
            "abstained": abstained,
            "cited": [c.marker for c in citations],
            "latency_ms": round(result.latency_ms, 2),
        },
    )

    return GenerateResponse(
        answer=answer,
        abstained=abstained,
        reason="insufficient_context" if abstained else None,
        citations=citations,
        usage=Usage(
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cost_usd=round(result.cost_usd, 6),
        ),
        model=result.model,
        provider=result.provider,
        latency_ms=round(result.latency_ms, 2),
    )


def _is_abstention(answer: str) -> bool:
    if not answer:
        return True
    head = answer.strip().strip("`\"'.").upper()
    token = settings.abstain_token.upper()
    return head.startswith(token) or head in {"", "INSUFFICIENT CONTEXT"}


def _collect_citations(answer: str, chunks) -> list[Citation]:
    markers = sorted({int(m) for m in _MARKER.findall(answer)})
    citations: list[Citation] = []
    for marker in markers:
        if 1 <= marker <= len(chunks):
            chunk = chunks[marker - 1]
            citations.append(
                Citation(
                    marker=marker,
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    doc_title=chunk.doc_title,
                    page=chunk.page,
                    section=chunk.section,
                    score=round(float(chunk.score), 4),
                    snippet=chunk.text[:240].strip(),
                )
            )
    if not citations and chunks:
        top = chunks[0]
        citations.append(
            Citation(
                marker=1,
                chunk_id=top.chunk_id,
                doc_id=top.doc_id,
                doc_title=top.doc_title,
                page=top.page,
                section=top.section,
                score=round(float(top.score), 4),
                snippet=top.text[:240].strip(),
            )
        )
    return citations
