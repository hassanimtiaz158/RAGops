"""Fast, Docker-free regression checks for pure logic.

Run with: .venv\\Scripts\\python.exe -m pytest tests -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "common"))
sys.path.insert(0, str(ROOT / "eval"))

from ragops_common.chunking import PageText, chunk_document  # noqa: E402
from ragops_common.ids import chunk_point_id  # noqa: E402
import run_eval  # noqa: E402


def test_chunk_ids_are_deterministic_and_versioned() -> None:
    first = chunk_point_id("abc", 3, 7, "c512-o10")
    assert first == chunk_point_id("abc", 3, 7, "c512-o10")
    assert first != chunk_point_id("abc", 3, 7, "c256-o10")
    assert first != chunk_point_id("abc", 4, 7, "c512-o10")


def test_chunking_keeps_page_provenance_and_overlaps() -> None:
    pages = [
        PageText(page=1, text=" ".join([f"This is sentence number {i} about annual premium." for i in range(40)])),
        PageText(page=2, text=" ".join([f"This is sentence number {i} about claim settlement." for i in range(40)])),
    ]
    chunks = chunk_document(pages, "Test Policy", size=128, overlap_pct=10, min_tokens=20)
    assert len(chunks) > 2
    assert all(1 <= c.page <= 2 for c in chunks)
    assert any(c.page != c.page_end for c in chunks)
    assert all(c.tokens <= 150 for c in chunks)


def test_zero_overlap_produces_fewer_chunks() -> None:
    pages = [PageText(page=1, text=" ".join([f"Clause {i} states the insurer shall pay a benefit." for i in range(80)]))]
    with_overlap = chunk_document(pages, "Test", size=128, overlap_pct=20, min_tokens=20)
    without = chunk_document(pages, "Test", size=128, overlap_pct=0, min_tokens=20)
    assert len(with_overlap) > len(without)


def test_gold_pages_are_per_document() -> None:
    row = {
        "gold_sources": [
            {"doc_id": "a", "pages": [2]},
            {"doc_id": "b", "pages": [3]},
        ]
    }
    gold = run_eval.gold_map(row)
    assert gold == {"a": {2}, "b": {3}}
    assert run_eval.is_relevant({"doc_id": "a", "page": 2}, gold)
    assert not run_eval.is_relevant({"doc_id": "a", "page": 3}, gold)
    assert not run_eval.is_relevant({"doc_id": "b", "page": 2}, gold)
    assert run_eval.is_relevant({"doc_id": "b", "page": 2, "page_end": 3}, gold)


def test_question_set_is_balanced_and_gold_pages_exist() -> None:
    path = ROOT / "data" / "eval" / "questions.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 50
    assert len({row["id"] for row in rows}) == 50
    counts = {category: 0 for category in run_eval.CATEGORIES}
    for row in rows:
        counts[row["category"]] += 1
    assert counts == {"simple": 15, "complex": 10, "cross_doc": 10,
                      "exclusion": 5, "unanswerable": 5, "irrelevant": 5}

    page_counts = {}
    for doc in (ROOT / "data" / "processed" / "documents").glob("*.json"):
        payload = json.loads(doc.read_text(encoding="utf-8"))
        page_counts[payload["doc_id"]] = len(payload.get("pages") or [])
    for row in rows:
        assert bool(row["gold_sources"]) == bool(row["answerable"])
        for source in row["gold_sources"]:
            assert source["doc_id"] in page_counts
            assert all(1 <= page <= page_counts[source["doc_id"]] for page in source["pages"])


def test_percentiles() -> None:
    values = [10, 20, 30, 40, 100]
    assert run_eval.percentile(values, 0.5) == 30
    assert run_eval.percentile(values, 1.0) == 100
    assert run_eval.percentile([], 0.95) != run_eval.percentile([], 0.95)  # NaN
