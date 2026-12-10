"""Typed, environment-driven configuration shared by every service.

All knobs are environment variables so that the same image can be tuned
per deployment without rebuilding (twelve-factor style).  Values are read
once and cached; tests can call ``get_settings.cache_clear()``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["mock", "groq", "openai", "gemini"]

PROVIDER_BASE_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
}

PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "groq": "llama-3.1-8b-instant",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.0-flash",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env",),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        protected_namespaces=(),
    )

    # --- service identity -------------------------------------------------
    service_name: str = "ragops"
    service_instance: str = Field(default_factory=lambda: os.getenv("HOSTNAME", "local"))
    log_level: str = "INFO"
    log_dir: str | None = None
    environment: str = "local"

    # --- Qdrant -----------------------------------------------------------
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_timeout_s: float = 10.0
    collection_name: str = "policy_chunks"
    vector_size: int = 384
    distance: str = "Cosine"
    shard_number: int = 1
    replication_factor: int = 1

    # --- embedding --------------------------------------------------------
    embedding_url: str = "http://localhost:8001"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32
    embedding_max_texts: int = 64
    embedding_max_chars: int = 6000
    embedding_cache_dir: str = "/models/fastembed"
    embedding_threads: int = 2
    embedding_concurrency: int = 2

    # --- retrieval --------------------------------------------------------
    retrieval_url: str = "http://localhost:8002"
    top_k: int = 5
    candidate_k: int = 20
    min_score: float = 0.30
    rerank_enabled: bool = False
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    max_context_chars: int = 12000

    # --- LLM / generation -------------------------------------------------
    generation_url: str = "http://localhost:8003"
    llm_provider: Provider = "mock"
    llm_model: str = ""
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_timeout_s: float = 45.0
    llm_max_retries: int = 2
    llm_temperature: float = 0.0
    llm_max_tokens: int = 700
    mock_llm_latency_ms: int = 0
    price_input_per_mtok: float = 0.05
    price_output_per_mtok: float = 0.08
    abstain_token: str = "INSUFFICIENT_CONTEXT"

    # --- gateway ----------------------------------------------------------
    gateway_url: str = "http://localhost:8000"
    retrieval_timeout_s: float = 15.0
    generation_timeout_s: float = 60.0

    # --- ingestion --------------------------------------------------------
    data_dir: str = "/data/raw"
    processed_dir: str = "/data/processed"
    ingestion_workers: int = 2
    ingestion_queue_size: int = 32
    chunk_size_tokens: int = 512
    chunk_overlap_pct: int = 10
    min_chunk_tokens: int = 40
    ocr_enabled: bool = True
    ocr_min_chars: int = 200
    ocr_dpi: int = 200
    ocr_languages: str = "en"
    ocr_backend: str = "tesseract"
    tesseract_cmd: str = ""
    max_pdf_mb: int = 60
    pipeline_version: str = "v1"
    ingest_on_startup: bool = True
    admin_token: str = ""

    # --- HTTP client ------------------------------------------------------
    http_connect_timeout_s: float = 2.0
    http_read_timeout_s: float = 10.0
    http_max_retries: int = 2
    dns_cache_ttl_s: float = 5.0

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _lower_provider(cls, value: object) -> object:
        return value.lower() if isinstance(value, str) else value

    @property
    def resolved_llm_model(self) -> str:
        return self.llm_model or PROVIDER_DEFAULT_MODELS.get(self.llm_provider, "unknown")

    @property
    def resolved_llm_base_url(self) -> str:
        return self.llm_base_url or PROVIDER_BASE_URLS.get(self.llm_provider, "")

    @property
    def llm_configured(self) -> bool:
        if self.llm_provider == "mock":
            return True
        return bool(self.llm_api_key)

    @property
    def raw_dir(self) -> Path:
        return Path(self.data_dir)

    @property
    def processed_path(self) -> Path:
        return Path(self.processed_dir)


@lru_cache
def get_settings() -> Settings:
    return Settings()
