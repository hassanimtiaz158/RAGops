"""End-to-end smoke test: health, index, answer, abstention and metrics.

Run after `docker compose up -d` and ingestion has finished:
    python scripts/smoke_test.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import httpx


QUESTIONS = {
    "answerable": "What is the maximum duration of a covered trip under the domestic air travel policy?",
    "exclusion": "Does the home policy cover loss caused by terrorism?",
    "unanswerable": "What is the baggage delay compensation amount under the UBL International Air Travel policy wording?",
    "irrelevant": "Who won the 2022 FIFA World Cup?",
}


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return ok


def get(client: httpx.Client, url: str, **kwargs):
    response = client.get(url, **kwargs)
    return response


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", default="http://localhost:8000")
    parser.add_argument("--ingestion", default="http://localhost:8005")
    parser.add_argument("--qdrant", default="http://localhost:6333")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--ready-timeout", type=float, default=120.0, help="Seconds to wait for /ready")
    parser.add_argument("--wait-index", type=float, default=0.0, help="Seconds to wait for a non-empty index")
    args = parser.parse_args()

    passed = 0
    failed = 0

    def record(name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if check(name, ok, detail):
            passed += 1
        else:
            failed += 1

    with httpx.Client(timeout=120.0) as client:
        gateway_health = get(client, f"{args.gateway}/health")
        record("gateway /health", gateway_health.status_code == 200, gateway_health.text[:120])

        gateway_ready_deadline = time.time() + args.ready_timeout
        gateway_ready = get(client, f"{args.gateway}/ready")
        while gateway_ready.status_code != 200 and time.time() < gateway_ready_deadline:
            time.sleep(3)
            gateway_ready = get(client, f"{args.gateway}/ready")
        record("gateway /ready (retrieval + generation)", gateway_ready.status_code == 200, gateway_ready.text[:200])

        ingestion_health = get(client, f"{args.ingestion}/health")
        record("ingestion /health", ingestion_health.status_code == 200, ingestion_health.text[:120])

        # Wait for the startup index if requested.
        deadline = time.time() + args.wait_index
        documents = {}
        while True:
            documents_response = get(client, f"{args.ingestion}/ingest/documents", timeout=30.0)
            if documents_response.status_code == 200:
                documents = documents_response.json()
                points = (documents.get("collection") or {}).get("points_count") or 0
                if points > 0 or time.time() > deadline:
                    break
            time.sleep(3)
        points = (documents.get("collection") or {}).get("points_count") or 0
        record("collection indexed", points > 0, f"{points} points, {len(documents.get('documents', []))} docs")

        stats = get(client, f"{args.gateway}/v1/stats")
        record("gateway /v1/stats", stats.status_code == 200 and bool(stats.json().get("vector_store")), stats.text[:160])

        metrics = get(client, f"{args.gateway}/metrics")
        record("gateway /metrics", metrics.status_code == 200 and "ragops_http_requests_total" in metrics.text)

        for label, question in QUESTIONS.items():
            response = client.post(
                f"{args.gateway}/v1/query",
                json={"question": question, "top_k": args.top_k, "include_context": True},
            )
            try:
                body = response.json()
            except ValueError:
                body = {}
            if label in ("answerable", "exclusion"):
                ok = response.status_code == 200 and not body.get("abstained") and bool(body.get("answer"))
                detail = f"status={response.status_code} abstained={body.get('abstained')} citations={len(body.get('citations') or [])}"
            else:
                ok = response.status_code == 200 and bool(body.get("abstained"))
                detail = f"status={response.status_code} abstained={body.get('abstained')} reason={body.get('abstain_reason')}"
            record(f"query/{label}", ok, detail)

        invalid = client.post(f"{args.gateway}/v1/query", json={"question": "x"})
        record("validation rejects short question", invalid.status_code == 422, f"status={invalid.status_code}")

        not_found = client.get(f"{args.gateway}/does-not-exist")
        record("unknown route is 404", not_found.status_code == 404, f"status={not_found.status_code}")

    print(f"\n{passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
