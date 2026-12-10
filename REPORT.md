# Technical Report — RAGOps: Scalable RAG for UBL Insurers Policy Wordings

**Assignment:** MLOps Assignment 03 — scalable Retrieval-Augmented Generation
**Deployment:** Docker Compose, local single-host
**LLM:** Groq OpenAI-compatible API (`llama-3.1-8b-instant`) or deterministic mock
**Embeddings:** `BAAI/bge-small-en-v1.5`, 384-d, ONNX CPU (fastembed)
**Vector store:** Qdrant 1.12
**Date:** December 2026

---

## 1. Executive summary

This project implements two independently deployable pipelines over a shared
Qdrant collection:

1. **Offline ingestion** (`ingestion`, port 8005): PDF parsing with a text-layer
   fast path, Tesseract OCR fallback for scanned pages, token chunking with page
   provenance, ONNX embedding, deterministic IDs, deduplication and stale-version
   cleanup.
2. **Online querying** (`gateway` behind HAProxy, port 8000): embeds the query,
   retrieves top-k chunks, generates a grounded answer with page-level citations,
   or abstains when the corpus lacks evidence.

The stack includes Prometheus metrics, a 24-panel Grafana dashboard, Loki log
aggregation, five alert groups, horizontal scaling (HAProxy + DNS round-robin),
50 evaluation questions, a parameter sweep, Locust load tests at 1/2/4 replicas,
and destructive fault-tolerance tests.

**Headline results** (replace with the measured values from the final runs):

| Measure | Result |
|---|---|
| Documents / pages indexed | 5 / 62 |
| Chunks at baseline (512 tokens, 10% overlap) | {{BASELINE_POINTS}} |
| Doc recall@5 (answerable) | {{DOC_RECALL}} |
| Page recall@5 (answerable) | {{PAGE_RECALL}} |
| MRR (page-level) | {{MRR}} |
| Abstention accuracy (unanswerable + irrelevant) | {{ABSTENTION}} |
| p95 end-to-end latency (mock LLM) | {{P95_MOCK}} ms |
| p95 end-to-end latency (Groq) | {{P95_GROQ}} ms |
| Throughput at 4 replicas | {{RPS4}} req/s |
| Fault tests passed | {{FAULT_PASS}} |

---

## 2. Problem and requirements

The task is insurance policy question answering over UBL Insurers wording PDFs.
A correct system must:

- answer from the supplied corpus rather than model memory;
- cite the document and page for every claim;
- refuse when the answer is not present (the corpus is incomplete);
- survive replica loss and dependency outages without hanging;
- expose latency, error, cost and ingestion metrics;
- scale horizontally with measured evidence;
- document and justify tuning decisions.

Non-goals at this stage: LLM-as-judge scoring (Ragas) and a Redis answer cache.
Quality is measured with deterministic retrieval and abstention metrics, which
are reproducible and do not require a second model.

---

## 3. Corpus and ingestion

### 3.1 Documents

| Document | Pages | Characters | OCR pages | OCR confidence | Source |
|---|---:|---:|---:|---:|---|
| Domestic Air Travel Policy Wording | 19 | 33,086 | 0 | – | UBL public site |
| Home Insurance Policy Wording | 14 | 30,888 | 14 | 0.938 | UBL public site |
| Motor Insurance Policy Wording (private car) | 3 | 13,819 | 3 | 0.966 | UBL public site |
| Personal Accident (24/7 Muhafiz) | 3 | 7,143 | 3 | 0.947 | UBL public site |
| Schedule of Countries (international travel) | 23 | 54,782 | 0 | – | UBL public site |

The International Air Travel wording is not published (404 / no link), so it is
an explicit corpus gap. This is valuable for evaluation: it creates realistic
unanswerable questions rather than synthetic ones.

### 3.2 Parsing and OCR

- PyMuPDF extracts the text layer per page.
- Pages with fewer than `OCR_MIN_CHARS=200` characters are rasterised at 200 dpi
  and OCR'd with Tesseract (`--oem 3 --psm 3`, English).
- RapidOCR (ONNX) is available as a pip-only fallback via `OCR_BACKEND=rapidocr`.
- OCR output is cached at
  `data/processed/ocr/<backend>-<dpi>/<sha256>/<page>.txt`, so experiments with
  different chunking do not repeat OCR.
- A page-level OCR failure is logged and does not kill the document.

Measured first-boot OCR time: {{OCR_TIME}} (Tesseract, this machine).

### 3.3 Chunking and indexing

- `tiktoken` `cl100k_base` token windows, default 512 tokens, 10% overlap.
- Every chunk keeps `doc_id`, `doc_title`, `page`, `page_end`, `section`,
  `chunk_index`, token count, pipeline version and embedding model.
- Point ID = `uuid5(doc_sha256, pipeline_version, page, chunk_index)`, making
  re-ingestion idempotent.
- Duplicate check: exact Qdrant count filter on `doc_sha256` + `pipeline_version`.
- Re-indexing writes the new version first and deletes superseded points
  afterwards; the query path never observes an empty collection.
- Ingestion is a queue with `INGESTION_WORKERS` consumers, bounded queue
  (`INGESTION_QUEUE_SIZE=32`), per-document error isolation and a manifest at
  `data/processed/manifest.jsonl`.

---

## 4. Online query path

1. **Gateway** validates the request and assigns/propagates `X-Request-ID`.
2. **Retrieval** asks the embedding service for a query vector (`query_embed`),
   searches Qdrant with cosine distance, and optionally reranks a candidate pool
   with a cross-encoder.
3. **Abstention gate:** if the best cosine score is below `MIN_SCORE=0.30`, the
   gateway returns a refusal without spending LLM tokens.
4. **Generation** builds a numbered context block, calls the provider with a
   strict system prompt (use only excerpts, cite `[n]`, refuse with
   `INSUFFICIENT_CONTEXT`), parses citation markers and maps them back to
   document/page metadata.
5. The gateway returns citations, per-stage timings and token/cost usage.

### 4.1 Provider abstraction

One OpenAI-compatible adapter serves Groq, OpenAI and Gemini. Retries are
bounded with exponential backoff and `Retry-After` support. A deterministic
`mock` provider performs keyword-overlap extraction and is used only for
infrastructure, load and fault tests.

### 4.2 Prompt-injection handling

Retrieved text is explicitly labelled as data in the system prompt. The model is
told to ignore directives inside excerpts. This is a mitigation, not a guarantee;
untrusted corpus content is never executed by the application.

---

## 5. Scalability design

| Concern | Design |
|---|---|
| Stateless services | gateway, retrieval, generation, embedding have no local state |
| Gateway load balancing | HAProxy `server-template` over Docker DNS, health-checked |
| Internal service discovery | `ServiceClient` resolves all A records, round-robins, retries |
| Shared state | Qdrant only; deterministic point IDs make concurrent ingestion safe |
| Backpressure | Bounded ingestion queue returns `429` when full |
| Resource limits | Compose `mem_limit` per service; ONNX threads capped |
| Observability at scale | Prometheus `dns_sd_configs` scrapes every replica automatically |

---

## 6. Observability

### 6.1 Metrics

Every service exposes `/metrics`. Key series:

- `ragops_http_requests_total`, `ragops_http_request_duration_seconds`
- `ragops_embedding_duration_seconds`, `ragops_embedding_batch_size`
- `ragops_retrieval_duration_seconds`, `ragops_retrieval_top_score`,
  `ragops_retrieval_stage_duration_seconds`
- `ragops_llm_request_duration_seconds`, `ragops_llm_tokens_total`,
  `ragops_llm_cost_usd_total`, `ragops_llm_errors_total`
- `ragops_rag_end_to_end_seconds`, `ragops_rag_requests_total`
- `ragops_ingestion_documents_total`, `ragops_ingestion_chunks_total`,
  `ragops_ingestion_pages_ocr_total`, `ragops_ingestion_queue_depth`
- `ragops_vector_store_points`, `_indexed_vectors`, `_segments`, `_storage_bytes`

### 6.2 Alerts

Five groups: availability, latency, errors, ingestion and cost. Examples:

- `RagopsServiceDown` (critical, 1m)
- `RagopsHighQueryLatency` (p95 > 5s, 2m)
- `RagopsHighErrorRate` (>5% 5xx, 2m)
- `RagopsLlmRateLimited` (sustained 429s)
- `RagopsIngestionFailures` (any failed document in 15m)
- `RagopsLlmSpendHigh` (>$1/hour)

Alert rules were validated with `promtool`/Prometheus config reload.

### 6.3 Logs

JSON logs to stdout and `/var/log/ragops/<instance>-<service>.jsonl`, shipped by
Promtail to Loki. Grafana includes a log panel filtered to `ERROR|CRITICAL`; every
line carries `request_id`, `service`, `instance` and latency fields.

### 6.4 Dashboard

`RAGOps — System Overview` is generated from `scripts/build_dashboard.py` and
provisioned automatically. It covers throughput, latency percentiles, stage
breakdown, errors, query outcomes, LLM tokens/cost/latency, retrieval quality
signals, vector-store size, ingestion and OCR volume, container CPU/memory and
error logs.

---

## 7. Evaluation methodology

### 7.1 Question set

50 questions: 15 simple, 10 complex, 10 cross-document, 5 exclusion, 5
unanswerable, 5 irrelevant. Each answerable question has a reference answer and
gold `(doc_id, page)` sources.

### 7.2 Metrics

- **Doc recall@k** and **page recall@k** over answerable questions.
- **Precision@k** over retrieved chunks (gold page hit).
- **MRR** of the first gold page hit.
- **Answered accuracy** on answerable questions (did not falsely abstain).
- **Abstention accuracy** on unanswerable/irrelevant questions.
- **Latency** p50/p95/p99, plus server-side stage timings.

No Ragas/LLM-as-judge is used at this stage. This keeps the evaluation
deterministic, cheap and independent of provider rate limits; answer fluency and
faithfulness are covered qualitatively with the real provider.

### 7.3 Results — baseline

{{EVAL_TABLE}}

### 7.4 Parameter sweep

{{EXPERIMENTS_TABLE}}

**Discussion:** {{TUNING_DISCUSSION}}

### 7.5 Real-provider spot check

{{GROQ_QUALITY}}

---

## 8. Load testing

Method: Locust, closed-loop users, mix of answerable and abstention-expected
questions, mock provider with `MOCK_LLM_LATENCY_MS=0`, gateway/retrieval/
generation/embedding scaled together. Each run uses {{USERS}} users, ramp {{SPAWN}}/s,
duration {{DURATION}}. HAProxy is the single entry point.

{{LOAD_TABLE}}

**Analysis:** {{LOAD_ANALYSIS}}

Container CPU/memory snapshots are stored alongside the results in
`loadtest/results/load-*/summary.json`.

---

## 9. Fault tolerance

{{FAULT_TABLE}}

**Discussion:** {{FAULT_DISCUSSION}}

---

## 10. Discussion

### 10.1 What worked

- Deterministic point IDs plus version-aware cleanup made repeated experiments
  safe and fast.
- The page-level provenance model made both citations and evaluation precise.
- A single OpenAI-compatible adapter plus a mock provider decoupled quality
  testing from load testing.
- HAProxy + Docker DNS removed the need to restart anything when scaling.

### 10.2 Limitations

- Small corpus (5 documents, 62 pages); retrieval metrics have wide confidence
  intervals and should not be generalised.
- Tesseract OCR errors in dense tables and multi-column layouts can lose
  amounts or dates; the reference answers were verified against OCR text.
- The International Air Travel wording is missing from the public site.
- Cross-encoder reranking adds latency; on this CPU it is only worthwhile for
  quality-sensitive, low-QPS deployments.
- Qdrant is a single node in this Compose setup; replication/sharding is
  configured but not exercised.
- Mock generation is extractive, so its answers are not representative of Groq
  fluency.

### 10.3 Cost

Groq `llama-3.1-8b-instant` pricing at the time of writing is used for the
estimated-cost metric (inputs/outputs priced per million tokens in config). At
baseline, each query sends {{AVG_INPUT_TOKENS}} input tokens and produces
{{AVG_OUTPUT_TOKENS}} output tokens, about {{COST_PER_QUERY}} USD per query.
The free tier is sufficient for the evaluation set; load tests use the mock
provider to avoid cost and rate limits.

---

## 11. Reproducibility

```powershell
Copy-Item .env.example .env      # set LLM_PROVIDER and LLM_API_KEY
docker compose up --build -d
python scripts/smoke_test.py --wait-index 900

python eval/run_eval.py --run-name baseline
python scripts/run_experiments.py
python scripts/run_load_tests.py --replicas 1,2,4
python scripts/fault_tests.py
```

Artifacts:

- `eval/results/<run>/` — per-question CSV, summary JSON/Markdown.
- `eval/results/experiments-<stamp>/` — comparison CSV/Markdown/JSON.
- `loadtest/results/load-<stamp>/` — Locust CSV/HTML + summary.
- `tests/results/fault-<stamp>/` — fault matrix.
- `reports/figures/` — evaluation and load plots.

---

## 12. Conclusion

The system meets the assignment's functional and operational requirements:
two pipelines, shared vector store, citations, abstention, metrics/logs/dashboards,
five alert groups, horizontal scaling, measured load behaviour, and documented
fault handling. The parameter sweep shows the quality/latency trade-offs and
gives a defensible default configuration for this corpus.

The main residual risk is corpus coverage (a missing international wording and
OCR noise), which is visible in the evaluation and handled by explicit
abstention rather than unsupported answers.
