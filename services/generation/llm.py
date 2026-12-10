"""LLM adapters: any OpenAI-compatible API plus a deterministic mock.

``groq``, ``openai`` and ``gemini`` all expose an OpenAI-compatible
``/chat/completions`` endpoint, so one adapter covers all three.  ``mock`` is
used for infrastructure and load testing (separately reported, per the
assignment) and never for quality metrics.
"""

from __future__ import annotations

import asyncio
import random
import re
import time
from dataclasses import dataclass

import httpx

from ragops_common.config import Settings
from ragops_common.logging import get_logger
from ragops_common.metrics import LLM_COST, LLM_ERRORS, LLM_LATENCY, LLM_TOKENS

log = get_logger("generation.llm")


class LLMError(RuntimeError):
    def __init__(self, reason: str, detail: str = "", status: int | None = None) -> None:
        self.reason = reason
        self.status = status
        super().__init__(f"{reason}: {detail}"[:300])


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    provider: str
    latency_ms: float
    cost_usd: float


def estimate_tokens(text: str) -> int:
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(text, disallowed_special=()))
    except Exception:  # noqa: BLE001 - token accounting must never break a response
        return max(1, len(text) // 4)


def estimate_cost(settings: Settings, input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens / 1_000_000 * settings.price_input_per_mtok
        + output_tokens / 1_000_000 * settings.price_output_per_mtok
    )


class MockLLM:
    """Extractive answer generator used to exercise the infrastructure.

    It deliberately does *not* call any external API: results from it measure
    throughput/latency of our own services and are reported separately from
    real RAG quality.
    """

    provider = "mock"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = "mock-extractive-v1"

    async def complete(self, system: str, user: str, context_texts: list[str], question: str, max_tokens: int) -> LLMResult:
        started = time.perf_counter()
        if self.settings.mock_llm_latency_ms > 0:
            await asyncio.sleep(self.settings.mock_llm_latency_ms / 1000)
        answer = _extractive_answer(question, context_texts)
        input_tokens = estimate_tokens(system + user)
        output_tokens = estimate_tokens(answer)
        latency = (time.perf_counter() - started) * 1000
        LLM_LATENCY.labels("generation", self.model, "mock").observe(latency / 1000)
        LLM_TOKENS.labels("generation", self.model, "input").inc(input_tokens)
        LLM_TOKENS.labels("generation", self.model, "output").inc(output_tokens)
        return LLMResult(answer, input_tokens, output_tokens, self.model, self.provider, latency, 0.0)

    async def aclose(self) -> None:
        return None


class OpenAICompatibleLLM:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = settings.llm_provider
        self.model = settings.resolved_llm_model
        self.base_url = settings.resolved_llm_base_url.rstrip("/")
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.llm_timeout_s, connect=5.0),
            trust_env=False,
        )
        if not settings.llm_api_key:
            log.warning("llm_api_key_missing", extra={"provider": self.provider})
        if not self.base_url:
            raise LLMError("configuration", f"No base URL for provider {self.provider}")

    async def aclose(self) -> None:
        await self._http.aclose()

    async def complete(self, system: str, user: str, context_texts: list[str], question: str, max_tokens: int) -> LLMResult:
        started = time.perf_counter()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.settings.llm_temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        attempts = max(1, self.settings.llm_max_retries + 1)
        last_error: Exception | None = None

        for attempt in range(attempts):
            try:
                response = await self._http.post(
                    f"{self.base_url}/chat/completions", json=payload, headers=headers
                )
            except (httpx.ConnectTimeout, httpx.ReadTimeout) as exc:
                last_error = LLMError("timeout", str(exc))
                LLM_ERRORS.labels("generation", self.model, "timeout").inc()
            except httpx.HTTPError as exc:
                last_error = LLMError("connection", str(exc))
                LLM_ERRORS.labels("generation", self.model, "connection").inc()
            else:
                if response.status_code < 400:
                    data = response.json()
                    text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
                    usage = data.get("usage") or {}
                    input_tokens = int(usage.get("prompt_tokens") or estimate_tokens(system + user))
                    output_tokens = int(usage.get("completion_tokens") or estimate_tokens(text))
                    latency = (time.perf_counter() - started) * 1000
                    cost = estimate_cost(self.settings, input_tokens, output_tokens)
                    LLM_LATENCY.labels("generation", self.model, self.provider).observe(latency / 1000)
                    LLM_TOKENS.labels("generation", self.model, "input").inc(input_tokens)
                    LLM_TOKENS.labels("generation", self.model, "output").inc(output_tokens)
                    LLM_COST.labels("generation", self.model).inc(cost)
                    return LLMResult(text.strip(), input_tokens, output_tokens, self.model, self.provider, latency, cost)

                detail = response.text[:300]
                if response.status_code in (401, 403):
                    LLM_ERRORS.labels("generation", self.model, "auth").inc()
                    raise LLMError("auth", detail, response.status_code)
                if response.status_code == 404:
                    LLM_ERRORS.labels("generation", self.model, "not_found").inc()
                    raise LLMError("model_not_found", detail, 404)
                if response.status_code == 429:
                    LLM_ERRORS.labels("generation", self.model, "rate_limited").inc()
                    last_error = LLMError("rate_limited", detail, 429)
                elif response.status_code >= 500:
                    LLM_ERRORS.labels("generation", self.model, "server_error").inc()
                    last_error = LLMError("server_error", detail, response.status_code)
                else:
                    LLM_ERRORS.labels("generation", self.model, "api_error").inc()
                    raise LLMError("api_error", detail, response.status_code)

            if attempt < attempts - 1:
                pause = min(0.4 * (2**attempt) + random.random() * 0.3, 3.0)
                retry_after = None
                try:
                    retry_after = response.headers.get("Retry-After")  # type: ignore[possibly-undefined]
                except Exception:  # noqa: BLE001
                    retry_after = None
                if retry_after and str(retry_after).isdigit():
                    pause = min(float(retry_after), 5.0)
                log.warning(
                    "llm_retry",
                    extra={"attempt": attempt + 1, "reason": getattr(last_error, "reason", "unknown"),
                           "pause_s": round(pause, 2)},
                )
                await asyncio.sleep(pause)

        assert last_error is not None
        raise last_error


def _extractive_answer(question: str, context_texts: list[str]) -> str:
    """Cheap keyword-overlap extractor: deterministic answers for load tests."""
    if not context_texts:
        return ""
    query_terms = {w for w in re.findall(r"[a-z]{4,}", question.lower())}
    best_sentences: list[tuple[float, int, str, float]] = []
    for idx, text in enumerate(context_texts[:5]):
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            sentence = sentence.strip()
            if len(sentence) < 40:
                continue
            terms = set(re.findall(r"[a-z]{4,}", sentence.lower()))
            overlap = len(query_terms & terms) / max(1, len(query_terms))
            best_sentences.append((overlap + 0.01 * (5 - idx), idx + 1, sentence, overlap))
    if not best_sentences:
        return ""
    # No lexical support means the extractor has nothing grounded to quote;
    # behave like the real prompt contract and withhold the answer.
    if max(item[3] for item in best_sentences) < 0.18:
        return ""
    best_sentences.sort(reverse=True)
    picked = [f"{sentence} [{marker}]" for _, marker, sentence, _ in best_sentences[:3]]
    return " ".join(picked) if picked else context_texts[0][:300] + " [1]"


def build_llm(settings: Settings):
    if settings.llm_provider == "mock":
        return MockLLM(settings)
    return OpenAICompatibleLLM(settings)
