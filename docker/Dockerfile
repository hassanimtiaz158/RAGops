# One parametrised image definition, one build target per service.
#   docker build -f docker/Dockerfile --build-arg SERVICE=gateway \
#       --build-arg REQUIREMENTS=gateway.txt .
ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim AS runtime

ARG SERVICE
ARG REQUIREMENTS=common.txt
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
ARG OCR_BACKEND=tesseract

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    TIKTOKEN_CACHE_DIR=/app/.tiktoken \
    FASTEMBED_CACHE_PATH=/models/fastembed \
    HF_HOME=/models/huggingface \
    SERVICE=${SERVICE} \
    EMBEDDING_MODEL=${EMBEDDING_MODEL} \
    RERANK_MODEL=${RERANK_MODEL} \
    OCR_BACKEND=${OCR_BACKEND}

WORKDIR /app

# OCR is only needed by ingestion; keep the other images small.
RUN if [ "$SERVICE" = "ingestion" ]; then \
        apt-get update && \
        apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng && \
        rm -rf /var/lib/apt/lists/*; \
    fi

COPY requirements/ /app/requirements/
RUN pip install --no-cache-dir --timeout 120 --retries 8 -r /app/requirements/${REQUIREMENTS}

COPY services/common /app/common
RUN pip install --no-cache-dir --timeout 120 --retries 8 /app/common

COPY services/${SERVICE} /app/service
COPY docker/prefetch.py /app/prefetch.py
RUN python /app/prefetch.py

ENV PYTHONPATH=/app/common:/app/service
WORKDIR /app/service

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser \
    && mkdir -p /models /var/log/ragops \
    && chown -R appuser:appuser /app /models /var/log/ragops /app/.tiktoken 2>/dev/null || true

USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--log-level", "warning"]
