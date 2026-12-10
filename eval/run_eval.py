"""Offline/online evaluation for the policy RAG service (no Ragas).

Measures retrieval quality against the hand-verified question set, abstention
behaviour on unanswerable/irrelevant questions, and end-to-end latency.

Usage (stack running on http://localhost:8000):
    python eval/run_eval.py --run-name baseline

Outputs:
    eval/results/<run>/per_question.csv
    eval/results/<run>/summary.json
    eval/results/<run>/summary.md
    reports/figures/eval-<run>-categories.png
    reports/figures/eval-<run>-latency.png
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS = ROOT / "data" / "eval" / "questions.jsonl"
DEFAULT_OUT = ROOT / "eval" / "results"
FIGURES = ROOT / "reports" / "figures"
CATEGORIES = ["simple", "complex", "cross_doc", "exclusion", "unanswerable", "irrelevant"]


def load_questions(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def chunk_pages(chunk: dict) -> set[int]:
    start = int(chunk.get("page") or 0)
    end = int(chunk.get("page_end") or start)
    return set(range(start, end + 1))


def gold_map(row: dict) -> dict[str, set[int]]:
    """doc_id -> set of gold pages, from the per-document ``gold_sources``."""
    mapping: dict[str, set[int]] = {}
    for source in row.get("gold_sources") or []:
        doc_id = source.get("doc_id")
        if doc_id:
            mapping.setdefault(doc_id, set()).update(int(p) for p in source.get("pages") or [])
    return mapping


def is_relevant(chunk: dict, gold: dict[str, set[int]]) -> bool:
    pages = gold.get(chunk.get("doc_id") or "")
    if not pages:
        return False
    return bool(chunk_pages(chunk) & pages)


def score_question(row: dict, response: dict, payload: dict, wall_ms: float) -> dict:
    chunks = response.get("context") or []
    gold = gold_map(row)
    answerable = bool(row.get("answerable"))
    abstained = bool(response.get("abstained"))
    answered = not abstained

    result: dict[str, Any] = {
        "id": row["id"],
        "category": row["category"],
        "answerable": answerable,
        "question": row["question"],
        "abstained": abstained,
        "abstain_reason": response.get("abstain_reason") or "",
        "answer": (response.get("answer") or "").replace("\n", " ")[:400],
        "retrieved": len(chunks),
        "top_score": max((c.get("score", 0.0) for c in chunks), default=0.0),
        "wall_ms": wall_ms,
        "server_total_ms": (response.get("timings") or {}).get("total_ms", wall_ms),
        "citations": len(response.get("citations") or []),
        "model": response.get("model", ""),
    }
    usage = response.get("usage") or {}
    result.update(
        {
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "cost_usd": usage.get("cost_usd", 0.0),
        }
    )

    if answerable:
        doc_hit = any(c.get("doc_id") in gold for c in chunks)
        page_hit = any(is_relevant(c, gold) for c in chunks)
        relevant_flags = [is_relevant(c, gold) for c in chunks]
        first_rank = next((i + 1 for i, flag in enumerate(relevant_flags) if flag), None)
        retrieved_docs = {c.get("doc_id") for c in chunks}
        retrieved_pages = {(c.get("doc_id"), p) for c in chunks for p in chunk_pages(c)}
        expected_pages = {(doc, page) for doc, pages in gold.items() for page in pages}
        result.update(
            {
                "doc_recall": int(doc_hit),
                "page_recall": int(page_hit),
                "doc_coverage": len(retrieved_docs & gold.keys()) / max(1, len(gold)),
                "page_coverage": len(retrieved_pages & expected_pages) / max(1, len(expected_pages)),
                "precision": (sum(relevant_flags) / len(chunks)) if chunks else 0.0,
                "mrr": (1.0 / first_rank) if first_rank else 0.0,
                "correct_behaviour": int(answered),
                "behaviour": "answer" if answered else "false_abstain",
            }
        )
    else:
        result.update(
            {
                "doc_recall": None,
                "page_recall": None,
                "doc_coverage": None,
                "page_coverage": None,
                "precision": None,
                "mrr": None,
                "correct_behaviour": int(abstained),
                "behaviour": "abstain" if abstained else "false_answer",
            }
        )

    result["model_match"] = int(bool(payload.get("model")) and result["model"] == payload.get("model"))
    return result


def aggregate(rows: list[dict], category: str | None = None) -> dict:
    subset = [r for r in rows if category is None or r["category"] == category]
    answerable = [r for r in subset if r["answerable"]]
    unanswerable = [r for r in subset if not r["answerable"]]
    latencies = [r["wall_ms"] for r in subset]
    metrics: dict[str, Any] = {
        "n": len(subset),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "doc_recall_at_k": mean([r["doc_recall"] for r in answerable]),
        "page_recall_at_k": mean([r["page_recall"] for r in answerable]),
        "doc_coverage_at_k": mean([r["doc_coverage"] for r in answerable]),
        "page_coverage_at_k": mean([r["page_coverage"] for r in answerable]),
        "precision_at_k": mean([r["precision"] for r in answerable]),
        "mrr": mean([r["mrr"] for r in answerable]),
        "answered_accuracy": mean([r["correct_behaviour"] for r in answerable]),
        "abstention_accuracy": mean([r["correct_behaviour"] for r in unanswerable]),
        "false_answer_rate": mean([1 - r["correct_behaviour"] for r in unanswerable]),
        "false_abstain_rate": mean([1 - r["correct_behaviour"] for r in answerable]),
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
        "latency_p99_ms": percentile(latencies, 0.99),
        "latency_mean_ms": statistics.fmean(latencies) if latencies else float("nan"),
        "server_total_p95_ms": percentile([r["server_total_ms"] for r in subset], 0.95),
        "avg_input_tokens": mean([r["input_tokens"] for r in subset]),
        "avg_output_tokens": mean([r["output_tokens"] for r in subset]),
        "avg_cost_usd": mean([r["cost_usd"] for r in subset]),
    }
    return metrics


def mean(values: list[Any]) -> float:
    clean = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return statistics.fmean(clean) if clean else float("nan")


def write_plots(summary: dict, rows: list[dict], run_name: str) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] plots skipped: {exc}")
        return []

    FIGURES.mkdir(parents=True, exist_ok=True)
    written = []

    cats = [c for c in CATEGORIES if c in summary["categories"]]
    x = range(len(cats))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar([i - width / 2 for i in x], [summary["categories"][c]["doc_recall_at_k"] for c in cats], width, label="doc recall@k")
    ax.bar([i + width / 2 for i in x], [summary["categories"][c]["page_recall_at_k"] for c in cats], width, label="page recall@k")
    ax.set_xticks(list(x))
    ax.set_xticklabels([c.replace("_", " ") for c in cats])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title(f"Retrieval quality by question category — {run_name}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = FIGURES / f"eval-{run_name}-categories.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(str(path))

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    latencies = [r["wall_ms"] for r in rows]
    ax.hist(latencies, bins=20, color="#4ea1ff", edgecolor="white")
    ax.axvline(summary["overall"]["latency_p95_ms"], color="#ef4444", linestyle="--", label="p95")
    ax.set_xlabel("end-to-end latency (ms)")
    ax.set_ylabel("questions")
    ax.set_title(f"Query latency distribution — {run_name}")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = FIGURES / f"eval-{run_name}-latency.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(str(path))
    return written


def to_markdown(summary: dict) -> str:
    lines = [
        f"# Evaluation — {summary['run_name']}",
        "",
        f"- Base URL: `{summary['base_url']}`",
        f"- Top-k: **{summary['top_k']}** · rerank: **{summary['rerank']}**",
        f"- Questions: **{summary['overall']['n']}** "
        f"({summary['overall']['answerable']} answerable, {summary['overall']['unanswerable']} abstention-expected)",
        "",
        "| Category | n | Doc recall@k | Page recall@k | Doc coverage@k | Page coverage@k | Precision@k | MRR | Answered acc. | Abstention acc. | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ["overall"] + CATEGORIES:
        if name == "overall":
            m = summary["overall"]
        elif name in summary["categories"]:
            m = summary["categories"][name]
        else:
            continue
        lines.append(
            f"| {name} | {m['n']} | {fmt(m['doc_recall_at_k'])} | {fmt(m['page_recall_at_k'])} | "
            f"{fmt(m['doc_coverage_at_k'])} | {fmt(m['page_coverage_at_k'])} | {fmt(m['precision_at_k'])} | "
            f"{fmt(m['mrr'])} | {fmt(m['answered_accuracy'])} | "
            f"{fmt(m['abstention_accuracy'])} | {m['latency_p95_ms']:.0f} |"
        )
    lines += [
        "",
        "Abstention accuracy on answerable questions is *answered accuracy*; on unanswerable/irrelevant "
        "questions it is *abstention accuracy*. Retrieval metrics are computed only over answerable questions.",
        "",
    ]
    return "\n".join(lines)


def fmt(value: float) -> str:
    return "–" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rerank", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N questions")
    parser.add_argument("--categories", default="", help="Comma-separated category filter")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    questions = load_questions(args.questions)
    if args.categories:
        wanted = {c.strip() for c in args.categories.split(",") if c.strip()}
        questions = [q for q in questions if q["category"] in wanted]
    if args.limit:
        questions = questions[: args.limit]

    rerank_payload = None if args.rerank == "auto" else (args.rerank == "on")
    results: list[dict] = []
    failures = 0
    started = time.perf_counter()

    with httpx.Client(base_url=args.base_url, timeout=args.timeout) as client:
        health = client.get("/health")
        health.raise_for_status()
        print(f"gateway healthy: {health.json()}")

        for index, row in enumerate(questions, 1):
            payload = {"question": row["question"], "top_k": args.top_k, "include_context": True}
            if rerank_payload is not None:
                payload["rerank"] = rerank_payload
            t0 = time.perf_counter()
            try:
                response = client.post("/v1/query", json=payload)
                wall_ms = (time.perf_counter() - t0) * 1000
                response.raise_for_status()
                body = response.json()
            except Exception as exc:  # noqa: BLE001
                failures += 1
                wall_ms = (time.perf_counter() - t0) * 1000
                print(f"[{index:02d}/{len(questions)}] {row['id']} FAILED: {exc}")
                results.append(
                    {
                        "id": row["id"],
                        "category": row["category"],
                        "answerable": bool(row["answerable"]),
                        "question": row["question"],
                        "abstained": True,
                        "abstain_reason": "request_failed",
                        "answer": f"request failed: {exc}",
                        "retrieved": 0,
                        "top_score": 0.0,
                        "wall_ms": wall_ms,
                        "server_total_ms": wall_ms,
                        "citations": 0,
                        "model": "",
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cost_usd": 0.0,
                        "doc_recall": 0 if row["answerable"] else None,
                        "page_recall": 0 if row["answerable"] else None,
                        "doc_coverage": 0.0 if row["answerable"] else None,
                        "page_coverage": 0.0 if row["answerable"] else None,
                        "precision": 0.0 if row["answerable"] else None,
                        "mrr": 0.0 if row["answerable"] else None,
                        "correct_behaviour": 0,
                        "behaviour": "request_failed",
                        "model_match": 0,
                    }
                )
                continue

            scored = score_question(row, body, payload, wall_ms)
            results.append(scored)
            print(
                f"[{index:02d}/{len(questions)}] {row['id']:<4} {row['category']:<12} "
                f"abstain={str(scored['abstained']):<5} doc={fmt(scored['doc_recall'])} "
                f"page={fmt(scored['page_recall'])} {wall_ms:6.0f}ms"
            )

    categories = {c: aggregate(results, c) for c in CATEGORIES if any(r["category"] == c for r in results)}
    summary = {
        "run_name": args.run_name,
        "base_url": args.base_url,
        "top_k": args.top_k,
        "rerank": args.rerank,
        "questions_file": str(args.questions),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "duration_s": round(time.perf_counter() - started, 2),
        "failures": failures,
        "overall": aggregate(results),
        "categories": categories,
        "behaviour_counts": dict(Counter(r["behaviour"] for r in results)),
    }

    out_dir = args.out_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(to_markdown(summary), encoding="utf-8")

    with (out_dir / "per_question.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    plots = write_plots(summary, results, args.run_name)
    summary["plots"] = plots
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print()
    print(json.dumps(summary["overall"], indent=2))
    print(f"\nwrote {out_dir}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
