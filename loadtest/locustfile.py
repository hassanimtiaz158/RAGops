"""Locust load profile for the RAG gateway.

Run through ``scripts/run_load_tests.py`` so replica counts are changed and
recorded automatically, or directly:

    locust -f loadtest/locustfile.py --headless -u 20 -r 5 -t 2m \
        --host http://localhost:8000
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

from locust import HttpUser, between, task

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = Path(os.getenv("RAG_QUESTIONS", ROOT / "data" / "eval" / "questions.jsonl"))
TOP_K = int(os.getenv("RAG_TOP_K", "5"))
INCLUDE_UNANSWERABLE = os.getenv("RAG_INCLUDE_UNANSWERABLE", "true").lower() == "true"


def load_questions() -> list[str]:
    rows = [
        json.loads(line)
        for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not INCLUDE_UNANSWERABLE:
        rows = [r for r in rows if r.get("answerable")]
    return [r["question"] for r in rows]


QUESTIONS = load_questions()


class RAGUser(HttpUser):
    wait_time = between(0.5, 2.0)

    @task(8)
    def query(self) -> None:
        question = random.choice(QUESTIONS)
        payload = {"question": question, "top_k": TOP_K, "include_context": False}
        with self.client.post("/v1/query", json=payload, name="/v1/query", catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
                return
            try:
                body = response.json()
            except ValueError:
                response.failure("non-JSON response")
                return
            if not body.get("answer"):
                response.failure("empty answer")
            elif not body.get("abstained") and not body.get("citations"):
                response.failure("answered without citations")

    @task(1)
    def health(self) -> None:
        self.client.get("/health", name="/health")

    @task(1)
    def stats(self) -> None:
        self.client.get("/v1/stats", name="/v1/stats")
