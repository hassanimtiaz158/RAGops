# RAGOps — Scalable RAG over UBL Insurers policy wordings

Production-style Retrieval-Augmented Generation for insurance policy Q&A. Two
independently deployable pipelines share one Qdrant collection:

- **Offline ingestion** — parse (text layer + OCR), chunk, embed, deduplicate, index.
- **Online query** — embed the question, retrieve, generate a cited answer, or abstain.

Everything runs with one command, scales horizontally behind HAProxy/DNS, and is
observable through Prometheus, Grafana and Loki.

---

## 1. Architecture

```mermaid
flowchart LR
    subgraph Client
        UI[Web UI / curl / eval / Locust]
    end
    UI --> LB[HAProxy :8000]
    LB --> GW[gateway ×N]

    GW --> RET[retrieval ×N]
    RET --> EMB[embedding ×N]
    RET --> QD[(Qdrant\npolicy_chunks)]
    GW --> GEN[generation ×N]
    GEN --> LLM[[Groq / OpenAI / Gemini\nor deterministic mock]]

    subgraph Offline pipeline
        ING[ingestion :8005] --> PARSE[PyMuPDF + Tesseract OCR]
        PARSE --> CHUNK[token chunker]
        CHUNK --> EMB
        CHUNK --> QD
    end

    subgraph Observability
        PROM[Prometheus] --> GRAF[Grafana]
        LOKI[Loki] --> GRAF
        PROM --> ALERTS[5 alert groups]
        CADV[cAdvisor] --> PROM
    end
    GW -. /metrics .-> PROM
    RET -. /metrics .-> PROM
    GEN -. /metrics .-> PROM
    EMB -. /metrics .-> PROM
    ING -. /metrics .-> PROM
    PROM --> LOKI
```

**Request path:** `gateway` calls `retrieval` (which calls `embedding` and Qdrant),
then `generation`. It returns per-stage timings, citations and token usage.
If retrieval's best cosine score is below `MIN_SCORE`, or the LLM emits
`INSUFFICIENT_CONTEXT`, the API returns a grounded refusal instead of guessing.

**Scaling:** the gateway, retrieval, generation and embedding services are
stateless. HAProxy discovers gateway replicas through Docker DNS
(`server-template`), and the internal HTTP client round-robins across DNS A
records with bounded retries, so `docker compose up -d --scale gateway=4 ...`
needs no configuration change. Qdrant is the only stateful service.

---

## 2. Quick start

Requirements: Docker Desktop (Compose v2), ~6 GB free RAM, and a Groq API key
for real answers. The stack also runs without a key using the deterministic
`mock` provider (used for load and fault tests).

```powershell
cd D:\RAG

# 1) Secrets (git-ignored). Leave LLM_PROVIDER=mock to run offline.
Copy-Item .env.example .env
#    then edit .env:  LLM_PROVIDER=groq  and  LLM_API_KEY=gsk_...

# 2) Local virtualenv for the evaluation / load / fault tooling
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/dev.txt

# 3) Build and start everything
docker compose up --build -d

# 4) Wait for OCR/indexing on first boot (scanned PDFs), then verify
.\.venv\Scripts\python.exe scripts\smoke_test.py --wait-index 600
```

First boot OCRs three scanned documents (Motor, Home, Personal Accident) with
Tesseract at 200 dpi. The cache lives in `data/processed/ocr/`, so later restarts
and re-indexing with different chunk sizes are fast.

### URLs

| Service | URL | Credentials |
|---|---|---|
| Web UI / API | http://localhost:8000 | – |
| API docs (OpenAPI) | http://localhost:8000/docs | – |
| HAProxy stats | http://localhost:8404/stats | – |
| Ingestion API | http://localhost:8005/docs | – |
| Qdrant dashboard | http://localhost:6333/dashboard | – |
| Prometheus | http://localhost:9090 | – |
| Grafana | http://localhost:3000 | `admin` / `ragops` |
| Loki | internal (Grafana data source) | – |

### Stop / reset

```powershell
docker compose down                 # keep volumes
docker compose down -v              # wipe Qdrant, Prometheus, Grafana, Loki
```

---

## 3. Configuration

All knobs are environment variables in `.env`; the same images are reused across
experiments. See `.env.example` for the full list.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `mock` in Compose | `groq`, `openai`, `gemini`, `mock` |
| `LLM_MODEL` | provider default | e.g. `llama-3.1-8b-instant` |
| `LLM_API_KEY` | empty | required for non-mock providers |
| `MOCK_LLM_LATENCY_MS` | `0` | emulate provider think-time in load tests |
| `CHUNK_SIZE_TOKENS` | `512` | target chunk size (tiktoken `cl100k_base`) |
| `CHUNK_OVERLAP_PCT` | `10` | overlap as a percentage of chunk size |
| `TOP_K` | `5` | chunks passed to generation |
| `MIN_SCORE` | `0.30` | cosine threshold for abstention |
| `RERANK_ENABLED` | `false` | cross-encoder reranking |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | 384-d ONNX, CPU |
| `OCR_BACKEND` | `tesseract` | `tesseract` or `rapidocr` |
| `OCR_DPI` | `200` | rasterisation resolution |
| `INGESTION_WORKERS` | `2` | concurrent documents per ingestion container |
| `ADMIN_TOKEN` | empty | guards `/admin/*` when set |

### API examples

```powershell
# Ask a question
curl.exe -s http://localhost:8000/v1/query `
  -H "Content-Type: application/json" `
  -d '{\"question\":\"What is the maximum duration of a covered trip under the domestic air travel policy?\",\"top_k\":5,\"include_context\":true}'

# Collection and model stats
curl.exe -s http://localhost:8000/v1/stats

# Re-index the corpus with experimental chunking
curl.exe -s -X POST "http://localhost:8005/ingest?scan=true&wait=true&chunk_size_tokens=256&chunk_overlap_pct=10&pipeline_version=exp-256"

# Drop the collection (experiments only)
curl.exe -s -X POST "http://localhost:8005/admin/reset?confirm=true"
```

`POST /v1/query` returns `answer`, `abstained`, `abstain_reason`, `citations`
(document, page, section, score, snippet), `timings` (`embed_ms`, `retrieve_ms`,
`generate_ms`, `total_ms`) and `usage` (tokens, estimated USD).

Ingestion endpoints: `POST /ingest`, `POST /ingest/upload`, `GET /ingest/jobs`,
`GET /ingest/documents`, `POST /admin/reset`. Uploads are validated (PDF magic
bytes, size limit) and ingestion failures are isolated per document.

---

## 4. Dataset and corpus

Five UBL Insurers documents were downloaded from the public site and indexed.
`data/snapshot.json` records the source URLs.

| Document | Pages | Characters | OCR pages | OCR confidence |
|---|---:|---:|---:|---:|
| Domestic Air Travel Policy Wording | 19 | 33,086 | 0 | – |
| Home Insurance Policy Wording (endorsements) | 14 | 30,888 | 14 | 0.938 |
| Motor Insurance Policy Wording (private car) | 3 | 13,819 | 3 | 0.966 |
| Personal Accident (24/7 Muhafiz) | 3 | 7,143 | 3 | 0.947 |
| Schedule of Countries (international travel) | 23 | 54,782 | 0 | – |

The **International Air Travel wording is not published** on the UBL site (the
card has no link and the direct URL returns 404). This is recorded as a corpus
gap; questions about it are deliberately in the *unanswerable* evaluation split.

Text-layer extraction uses PyMuPDF. Pages with fewer than 200 characters are
rasterised at 200 dpi and OCR'd. OCR output is cached per
`(backend, dpi, document SHA-256)`, so changing chunk size never repeats OCR.

---

## 5. Chunking and indexing

- Token-based chunking with `tiktoken` (`cl100k_base`) and configurable overlap.
- Page and section provenance are preserved on every chunk, which makes
  page-level citations and page-recall evaluation possible.
- Point IDs are deterministic: `uuid5(doc_sha256, pipeline_version, page, index)`.
- Deduplication is a Qdrant filter on `doc_sha256` + `pipeline_version`.
- Re-indexing upserts the new version first, then deletes superseded points, so
  the online query path never sees an empty collection.
- Per-request overrides (`chunk_size_tokens`, `chunk_overlap_pct`,
  `pipeline_version`) support experiments without a rebuild.

---

## 6. Evaluation

`data/eval/questions.jsonl` contains **50 hand-verified questions** with
reference answers and page-level gold sources:

| Split | Count | Purpose |
|---|---:|---|
| simple | 15 | single-fact retrieval |
| complex | 10 | multi-condition reasoning in one or two documents |
| cross_doc | 10 | compare facts across policies |
| exclusion | 5 | exclusions and non-covered property |
| unanswerable | 5 | insurance questions the corpus cannot answer |
| irrelevant | 5 | off-topic questions that must be refused |

Every row in the JSONL has `id`, `category`, `question`, `reference_answer`,
`answerable` and `gold_sources` (a list of `{doc_id, pages}` objects). Sample:

| ID | Category | Question (short) | Reference answer (short) | Gold source |
|---|---|---|---|---|
| S10 | simple | Max duration of a domestic trip? | 7 days. | domestic p1 |
| C01 | complex | Flood plus damaged tyres? | Flood is covered; tyres paid at 50% of replacement because the car is damaged at the same time. | motor p1 |
| X06 | cross_doc | Flight-delay benefits? | Domestic: 2 hours, reasonable meals/lodging; international: 8 hours, invoices up to USD 500. | domestic p7; countries p4 |
| S09 | exclusion | Terrorism under home policy? | Excluded, regardless of any other contributing cause. | home p4 |
| U01 | unanswerable | Baggage delay under International Air Travel wording? | Corpus lacks that wording; abstain. | – |
| I01 | irrelevant | Capital of France? | Out of scope; abstain. | – |

Run the evaluation against a live stack:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe eval\run_eval.py --run-name baseline
```

Metrics (no LLM-as-judge, no Ragas):

- **Doc recall@k** — fraction of answerable questions with a gold document in context.
- **Page recall@k** — fraction with at least one gold page in context.
- **Doc/page coverage@k** — fraction of *all* gold documents/pages retrieved
  (the meaningful metric for cross-document questions).
- **Precision@k** — share of retrieved chunks that hit a gold page.
- **MRR** — reciprocal rank of the first gold page hit.
- **Answered accuracy** — answerable questions that were not refused.
- **Abstention accuracy** — unanswerable/irrelevant questions correctly refused.
- **Latency** — p50/p95/p99 end-to-end, plus per-stage server timings.

Outputs: `eval/results/<run>/per_question.csv`, `summary.json`, `summary.md`, and
plots under `reports/figures/`.

### Parameter experiments

One command re-indexes and evaluates eight configurations:

```powershell
.\.venv\Scripts\python.exe scripts\run_experiments.py
```

Configurations: chunk size 256/512/1024, overlap 0/10/20%, top-k 3/5/10,
reranking on/off. Results are written to
`eval/results/experiments-<timestamp>/comparison.{csv,md,json}`.

---

## 7. Load testing

```powershell
# Mock provider: 1, 2 and 4 replicas of gateway/retrieval/generation/embedding
.\.venv\Scripts\python.exe scripts\run_load_tests.py --replicas 1,2,4 --users 20 --run-time 2m

# Real provider (watch rate limits and cost)
.\.venv\Scripts\python.exe scripts\run_load_tests.py --real-llm --users 4 --run-time 60s
```

The runner scales services with `docker compose --scale`, waits for HAProxy to
register the expected number of healthy gateways, executes a headless Locust
run, and records throughput, p50/p95/p99, failures and container CPU/memory.
Locust traffic mixes answerable and abstention-expected questions from the
evaluation set.

---

## 8. Fault tolerance

```powershell
.\.venv\Scripts\python.exe scripts\fault_tests.py
```

Checks include: invalid/oversize payloads, unknown routes, malformed PDF upload,
losing one retrieval replica, losing one generation replica, draining the whole
generation pool, stopping Qdrant, and recovery afterwards. Expected behaviour is
graceful degradation (`502`/`503` with a structured error) rather than a hang.
Results land in `tests/results/fault-<timestamp>/`.

### Regenerate the report

```powershell
.\.venv\Scripts\python.exe scripts\render_report.py
```

This fills the measured numbers and tables in `REPORT.md` from the artifacts
under `eval/results/`, `loadtest/results/` and `tests/results/`.

---

## 9. Observability

**Metrics** (all services expose `/metrics`):

- HTTP request counts/latency/in-flight per route and status.
- Embedding batch size and latency; retrieval stage latency, top score, chunk count.
- LLM latency, tokens, estimated cost, errors and abstentions.
- Gateway outcomes (`answered`/`abstained`), stage and end-to-end latency.
- Ingestion documents/chunks/OCR pages, queue depth and stage latency.
- Qdrant points, indexed vectors, segments and storage size (exported by ingestion).

**Alerts** (`monitoring/prometheus/alerts.yml`, 5 groups): service down, no
traffic, high query/LLM/embedding latency, gateway error rate > 5%, LLM rate
limits, upstream failures, ingestion backlog/failures, and hourly spend.

**Dashboards:** Grafana provisions `RAGOps — System Overview` (24 panels) with
Prometheus and Loki data sources. Logs are JSON lines collected by Promtail from
the shared `ragops_logs` volume (`<instance>-<service>.jsonl`, one file per
container); every request carries `X-Request-ID` and the same `request_id`
appears in gateway, retrieval and generation logs.

---

## 10. Repository layout

```
services/common/         shared config, logging, metrics, schemas, Qdrant, HTTP client
services/embedding/      fastembed ONNX embedding API
services/retrieval/      query embedding + Qdrant search (+ optional rerank)
services/generation/     prompt, LLM providers, citations, abstention
services/gateway/        public API + web UI
services/ingestion/      parsing/OCR, chunking, embedding, indexing, jobs
docker/                  parametrised Dockerfile + model prefetch
monitoring/              Prometheus, Grafana, Loki, Promtail, HAProxy
eval/                    question set runner and results
loadtest/                Locust profile and results
tests/                   Docker-free regression checks for pure logic
scripts/                 download, OCR precompute, experiments, load, fault, smoke
data/raw/                source PDFs; data/processed/ parsed text + OCR cache
```

---

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `/ready` returns 503 | Wait for model load; check `docker compose logs retrieval embedding generation` |
| Answers are refusals in mock mode | Mock is extractive; use `LLM_PROVIDER=groq` with a key for fluent answers |
| First boot slow | Expected: three PDFs are OCR'd. Watch `/ingest/documents` |
| Groq 429 | Free-tier rate limit; reduce load or add quota. Alert `RagopsLlmRateLimited` fires |
| Port already in use | Change `GATEWAY_PORT`, `INGESTION_PORT`, `HAPROXY_STATS_PORT` in `.env` |
| No gateway replicas in HAProxy | `docker compose logs haproxy`; confirm gateway health checks pass |
| Qdrant disk growth | `docker compose down -v` for a clean experiment environment |

## 12. Security notes

- `.env` is git-ignored; secrets are never baked into images.
- Containers run as a non-root user (`uid 10001`).
- Uploads are restricted to PDF, validated by magic bytes and size, and written
  to `data/raw/uploads`.
- Optional `ADMIN_TOKEN` guards ingestion admin endpoints.
- This is a local/demo deployment; TLS termination and authentication belong at
  the ingress layer in production.

---

## 13. CI/CD (GitHub Actions)

Workflows live in `.github/workflows/`:

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | PRs and pushes to `main`/`master`, manual | Unit tests, Compose/HAProxy config validation, Python syntax check, and a matrix build of all five application images (with GHA layer cache) — the required check for new commits |
| `integration.yml` | Manual only | Boots the full stack with `LLM_PROVIDER=mock`, waits for indexing, runs `scripts/smoke_test.py`, tears everything down |
| `cd.yml` | Pushes to `main`, manual | Builds and publishes the five images to GitHub Container Registry (tags: commit SHA, branch, `latest`), then optionally deploys over SSH |

### Local reproduction of CI

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/dev.txt
.\.venv\Scripts\python.exe -m pytest tests -q
docker compose -f docker-compose.yml config --quiet
docker compose -f docker-compose.yml -f docker-compose.prod.yml config --quiet
```

### Secrets and variables

No secrets are required for CI. For the CD deploy job:

- GitHub **Actions variable** `DEPLOY_ENABLED=true` enables the deploy job.
- GitHub **Actions secrets**:
  - `DEPLOY_HOST` — server hostname/IP
  - `DEPLOY_USER` — SSH user
  - `DEPLOY_SSH_KEY` — private SSH key
  - `DEPLOY_PATH` — directory containing `docker-compose.yml` and `docker-compose.prod.yml`
  - `DEPLOY_PORT` — optional, defaults to `22`

`GITHUB_TOKEN` is used for GHCR login by default; set the optional `GHCR_TOKEN`
secret (a PAT with `read:packages`) if the deploy host needs persistent registry
access. The deploy host needs Docker with Compose v2 and outbound access to `ghcr.io`.

`docker-compose.prod.yml` pins the five app services to
`ghcr.io/<owner>/ragops-<service>:${IMAGE_TAG}` (lowercase owner namespace). The CD job passes the
commit SHA as `IMAGE_TAG`, so deployments are immutable and rollbacks are just a
re-run with an older SHA.

### First-time setup

The repository currently has no commits. After committing, add a remote and push:

```powershell
git add .
git commit -m "Initial RAGOps stack with CI/CD"
git branch -M main
git remote add origin https://github.com/<owner>/<repo>.git
git push -u origin main
```

`.env` is git-ignored, so secrets stay local; CI uses `.env.example` with the
`mock` provider.

### Deploying to AWS

See [`docs/AWS_DEPLOYMENT.md`](docs/AWS_DEPLOYMENT.md) for a step-by-step EC2
deployment guide (instance sizing, security group, Docker install, GHCR pull,
Compose startup, embedding job, SSH tunnels and GitHub CD wiring).
