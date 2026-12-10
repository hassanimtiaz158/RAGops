"""Generate the provisioned Grafana dashboard (keeps the JSON maintainable)."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "monitoring" / "grafana" / "dashboards" / "ragops-overview.json"
DS = {"type": "prometheus", "uid": "prometheus"}
LOKI = {"type": "loki", "uid": "loki"}
_ref = 0


def rid() -> str:
    global _ref
    _ref += 1
    return f"q{_ref}"


def target(expr: str, legend: str, datasource=DS, instant: bool = False) -> dict:
    return {
        "refId": rid(),
        "expr": expr,
        "legendFormat": legend,
        "datasource": datasource,
        "instant": instant,
        "range": not instant,
    }


def timeseries(title: str, targets: list[dict], unit: str, pos: dict, desc: str = "") -> dict:
    return {
        "type": "timeseries",
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": pos,
        "targets": targets,
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "custom": {
                    "lineWidth": 2,
                    "fillOpacity": 8,
                    "showPoints": "never",
                    "spanNulls": True,
                    "axisPlacement": "auto",
                },
            },
            "overrides": [],
        },
        "options": {
            "tooltip": {"mode": "multi", "sort": "desc"},
            "legend": {"displayMode": "table", "placement": "bottom", "calcs": ["mean", "max"]},
        },
    }


def stat(title: str, targets: list[dict], unit: str, pos: dict, desc: str = "", thresholds: list | None = None) -> dict:
    steps = [{"color": "green", "value": None}]
    if thresholds:
        steps = [{"color": "green", "value": None}] + [
            {"color": "red" if i == len(thresholds) - 1 else "orange", "value": value}
            for i, (value, _) in enumerate(thresholds)
        ]
    return {
        "type": "stat",
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": pos,
        "targets": targets,
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "thresholds": {"mode": "absolute", "steps": steps},
                "color": {"mode": "thresholds"},
            },
            "overrides": [],
        },
        "options": {
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "orientation": "auto",
            "textMode": "auto",
            "colorMode": "value",
            "graphMode": "area",
            "justifyMode": "auto",
        },
    }


def log_panel(title: str, expr: str, pos: dict) -> dict:
    return {
        "type": "logs",
        "title": title,
        "datasource": LOKI,
        "gridPos": pos,
        "targets": [{"refId": rid(), "expr": expr, "datasource": LOKI}],
        "options": {"showTime": True, "sortOrder": "Descending", "wrapLogMessage": True, "enableLogDetails": True},
    }


panels: list[dict] = []

# --- headline stats ---------------------------------------------------------
panels += [
    stat("Query rate", [target('sum(rate(ragops_http_requests_total{service="gateway",route="/v1/query"}[1m]))', "queries/s", instant=True)], "reqps",
         {"x": 0, "y": 0, "w": 4, "h": 5}, "Current public query throughput."),
    stat("P95 end-to-end", [target('histogram_quantile(0.95, sum by (le) (rate(ragops_rag_end_to_end_seconds_bucket[5m])))', "p95", instant=True)], "s",
         {"x": 4, "y": 0, "w": 4, "h": 5}, "Gateway-observed query latency."),
    stat("Error rate (5xx)", [target('sum(rate(ragops_http_requests_total{service="gateway",status=~"5.."}[5m])) / clamp_min(sum(rate(ragops_http_requests_total{service="gateway"}[5m])), 0.001)', "error rate", instant=True)], "percentunit",
         {"x": 8, "y": 0, "w": 4, "h": 5}, "Failed requests as a share of all gateway requests."),
    stat("Abstention rate", [target('sum(rate(ragops_rag_requests_total{outcome="abstained"}[5m])) / clamp_min(sum(rate(ragops_rag_requests_total[5m])), 0.001)', "abstained", instant=True)], "percentunit",
         {"x": 12, "y": 0, "w": 4, "h": 5}, "Share of queries answered with an abstention."),
    stat("Retrieval P95", [target('histogram_quantile(0.95, sum by (le) (rate(ragops_retrieval_duration_seconds_bucket[5m])))', "p95", instant=True)], "s",
         {"x": 16, "y": 0, "w": 4, "h": 5}, "Embedding + vector search + optional rerank."),
    stat("LLM spend (1h)", [target("sum(increase(ragops_llm_cost_usd_total[1h]))", "USD", instant=True)], "currencyUSD",
         {"x": 20, "y": 0, "w": 4, "h": 5}, "Estimated provider cost from token usage."),
]

# --- traffic and latency ----------------------------------------------------
panels += [
    timeseries("Request throughput by service",
               [target("sum by (service) (rate(ragops_http_requests_total[1m]))", "{{service}}")],
               "reqps", {"x": 0, "y": 5, "w": 8, "h": 8},
               "HTTP requests/s handled by each internal service."),
    timeseries("End-to-end latency percentiles",
               [target("histogram_quantile(0.50, sum by (le) (rate(ragops_rag_end_to_end_seconds_bucket[2m])))", "p50"),
                target("histogram_quantile(0.95, sum by (le) (rate(ragops_rag_end_to_end_seconds_bucket[2m])))", "p95"),
                target("histogram_quantile(0.99, sum by (le) (rate(ragops_rag_end_to_end_seconds_bucket[2m])))", "p99")],
               "s", {"x": 8, "y": 5, "w": 8, "h": 8}, "Gateway query latency distribution."),
    timeseries("Stage latency P95",
               [target("histogram_quantile(0.95, sum by (le, stage) (rate(ragops_rag_stage_seconds_bucket[2m])))", "{{stage}}"),
                target("histogram_quantile(0.95, sum by (le, stage) (rate(ragops_retrieval_stage_duration_seconds_bucket[2m])))", "retrieval:{{stage}}")],
               "s", {"x": 16, "y": 5, "w": 8, "h": 8}, "Where query time is spent."),
]

# --- errors -----------------------------------------------------------------
panels += [
    timeseries("HTTP error rate by route",
               [target('sum by (route, status) (rate(ragops_http_requests_total{status=~"4..|5.."}[2m]))', "{{route}} {{status}}")],
               "reqps", {"x": 0, "y": 13, "w": 8, "h": 8}, "4xx/5xx responses per route."),
    timeseries("Query outcomes",
               [target("sum by (outcome) (rate(ragops_rag_requests_total[2m]))", "{{outcome}}")],
               "reqps", {"x": 8, "y": 13, "w": 8, "h": 8}, "answered / abstained / errors."),
    timeseries("Upstream and LLM failures",
               [target("sum by (target, reason) (rate(ragops_upstream_errors_total[2m]))", "{{target}} {{reason}}"),
                target("sum by (reason) (rate(ragops_llm_errors_total[2m]))", "llm {{reason}}")],
               "reqps", {"x": 16, "y": 13, "w": 8, "h": 8}, "Service-to-service and provider errors."),
]

# --- LLM --------------------------------------------------------------------
panels += [
    timeseries("LLM tokens per second",
               [target("sum by (type) (rate(ragops_llm_tokens_total[2m]))", "{{type}}")],
               "short", {"x": 0, "y": 21, "w": 8, "h": 7}, "Input and output token consumption."),
    timeseries("LLM latency P95",
               [target("histogram_quantile(0.95, sum by (le, model) (rate(ragops_llm_request_duration_seconds_bucket[5m])))", "{{model}}")],
               "s", {"x": 8, "y": 21, "w": 8, "h": 7}, "Provider latency including retries."),
    timeseries("Estimated LLM cost rate",
               [target("sum(rate(ragops_llm_cost_usd_total[5m])) * 60", "USD/min")],
               "currencyUSD", {"x": 16, "y": 21, "w": 8, "h": 7}, "Spend per minute from configured token prices."),
]

# --- retrieval --------------------------------------------------------------
panels += [
    timeseries("Embedding latency P95",
               [target("histogram_quantile(0.95, sum by (le, kind) (rate(ragops_embedding_duration_seconds_bucket[5m])))", "{{kind}}")],
               "s", {"x": 0, "y": 28, "w": 8, "h": 7}, "ONNX embedding inference time."),
    timeseries("Retrieval quality signals",
               [target("avg(rate(ragops_retrieval_top_score_sum[5m])) / clamp_min(avg(rate(ragops_retrieval_top_score_count[5m])), 0.001)", "avg top score"),
                target("avg(rate(ragops_retrieval_chunks_returned_sum[5m])) / clamp_min(avg(rate(ragops_retrieval_chunks_returned_count[5m])), 0.001)", "avg chunks")],
               "short", {"x": 8, "y": 28, "w": 8, "h": 7}, "Top similarity score and context size."),
    timeseries("Vector store size",
               [target("max(ragops_vector_store_points)", "points"),
                target("max(ragops_vector_store_storage_bytes)", "storage bytes")],
               "short", {"x": 16, "y": 28, "w": 8, "h": 7}, "Qdrant collection statistics exported by ingestion."),
]

# --- ingestion --------------------------------------------------------------
panels += [
    timeseries("Documents ingested",
               [target("sum by (status) (increase(ragops_ingestion_documents_total[15m]))", "{{status}}")],
               "short", {"x": 0, "y": 35, "w": 8, "h": 7}, "Per-document outcomes over 15 minutes."),
    timeseries("Chunk indexing rate and queue depth",
               [target("sum(rate(ragops_ingestion_chunks_total[2m]))", "chunks/s"),
                target("max(ragops_ingestion_queue_depth)", "queue depth")],
               "short", {"x": 8, "y": 35, "w": 8, "h": 7}, "Ingestion throughput and backpressure."),
    timeseries("OCR volume",
               [target("sum(increase(ragops_ingestion_pages_ocr_total[1h]))", "pages OCR'd")],
               "short", {"x": 16, "y": 35, "w": 8, "h": 7}, "Scanned pages processed (OCR)."),
]

# --- resources --------------------------------------------------------------
panels += [
    timeseries("Container CPU",
               [target('sum by (name) (rate(container_cpu_usage_seconds_total{name=~".*ragops.*"}[2m]))', "{{name}}")],
               "percentunit", {"x": 0, "y": 42, "w": 12, "h": 8}, "cAdvisor CPU per container (cores)."),
    timeseries("Container memory",
               [target('sum by (name) (container_memory_working_set_bytes{name=~".*ragops.*"})', "{{name}}")],
               "bytes", {"x": 12, "y": 42, "w": 12, "h": 8}, "cAdvisor working set per container."),
]

# --- logs -------------------------------------------------------------------
panels += [
    log_panel("Recent service errors",
              '{job="ragops"} | json | level=~"ERROR|CRITICAL" | line_format "{{.service}} {{.message}}"',
              {"x": 0, "y": 50, "w": 24, "h": 9}),
]

dashboard = {
    "uid": "ragops-overview",
    "title": "RAGOps — System Overview",
    "tags": ["ragops", "rag", "mlops"],
    "timezone": "browser",
    "schemaVersion": 39,
    "version": 1,
    "refresh": "10s",
    "editable": True,
    "time": {"from": "now-30m", "to": "now"},
    "templating": {"list": []},
    "annotations": {"list": []},
    "panels": panels,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
print(f"wrote {OUT} with {len(panels)} panels")
