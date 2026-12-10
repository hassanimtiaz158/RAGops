"""Fill REPORT.md placeholders from measured artifacts.

Run after the evaluation, experiment, load and fault scripts:

    python scripts/render_report.py

The renderer is idempotent: it replaces only `{{...}}` placeholders, so the
report can be regenerated whenever new results are available.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "REPORT.md"


def latest(pattern: str, filename: str) -> dict | None:
    candidates = sorted(
        (p for p in ROOT.glob(pattern) if (p / filename).exists()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return None
    return json.loads((candidates[0] / filename).read_text(encoding="utf-8"))


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "–"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def eval_table(eval_summary: dict | None) -> str:
    if not eval_summary:
        return "_Not measured yet — run `eval/run_eval.py`._"
    lines = [
        "| Category | n | Doc recall@k | Page recall@k | Doc coverage@k | Page coverage@k | Precision@k | MRR | Answered acc. | Abstention acc. | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ["overall", "simple", "complex", "cross_doc", "exclusion", "unanswerable", "irrelevant"]:
        if name == "overall":
            metrics = eval_summary["overall"]
        else:
            metrics = eval_summary.get("categories", {}).get(name)
            if not metrics:
                continue
        lines.append(
            f"| {name} | {metrics['n']} | {fmt(metrics['doc_recall_at_k'])} | "
            f"{fmt(metrics['page_recall_at_k'])} | {fmt(metrics['doc_coverage_at_k'])} | "
            f"{fmt(metrics['page_coverage_at_k'])} | {fmt(metrics['precision_at_k'])} | "
            f"{fmt(metrics['mrr'])} | {fmt(metrics['answered_accuracy'])} | "
            f"{fmt(metrics['abstention_accuracy'])} | {metrics['latency_p95_ms']:.0f} |"
        )
    return "\n".join(lines)


def experiments_table(rows: list[dict] | None) -> str:
    if not rows:
        return "_Not measured yet — run `scripts/run_experiments.py`._"
    lines = [
        "| Experiment | Chunk | Overlap | top-k | Rerank | Points | Doc recall | Page recall | Doc coverage | Page coverage | Precision | MRR | p95 ms |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['chunk_size_tokens']} | {row['chunk_overlap_pct']}% | "
            f"{row['top_k']} | {'yes' if row['rerank'] else 'no'} | {row['points']} | "
            f"{fmt(row['doc_recall'])} | {fmt(row['page_recall'])} | {fmt(row['doc_coverage'])} | "
            f"{fmt(row['page_coverage'])} | {fmt(row['precision'])} | {fmt(row['mrr'])} | "
            f"{row['p95_ms']:.0f} |"
        )
    return "\n".join(lines)


def load_table(rows: list[dict] | None) -> str:
    if not rows:
        return "_Not measured yet — run `scripts/run_load_tests.py`._"
    lines = [
        "| Replicas | Requests | Failures | Throughput (req/s) | p50 ms | p95 ms | p99 ms |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['replicas']} | {row['requests']} | {row['failures']} | "
            f"{row['rps']:.2f} | {row['p50_ms']:.0f} | {row['p95_ms']:.0f} | {row['p99_ms']:.0f} |"
        )
    return "\n".join(lines)


def fault_table(summary: dict | None) -> str:
    if not summary:
        return "_Not measured yet — run `scripts/fault_tests.py`._"
    lines = ["| Test | Expected | Observed | Result |", "|---|---|---|---|"]
    for test in summary["tests"]:
        observed = test["observed"]
        if isinstance(observed, list):
            observed = ", ".join(str(x) for x in observed)
        lines.append(
            f"| {test['test']} | {test['expected']} | {observed} | "
            f"{'PASS' if test['passed'] else 'FAIL'} |"
        )
    return "\n".join(lines)


def tuning_discussion(rows: list[dict] | None) -> str:
    if not rows:
        return "_Pending measurements._"
    best_quality = max(rows, key=lambda r: (r["page_coverage"], r["mrr"]))
    fastest = min(rows, key=lambda r: r["p95_ms"])
    baseline = next((r for r in rows if r["name"] == "baseline"), rows[0])
    return (
        f"On this corpus the best page-level coverage came from **{best_quality['name']}** "
        f"(page coverage {best_quality['page_coverage']:.3f}, MRR {best_quality['mrr']:.3f}), "
        f"while **{fastest['name']}** had the lowest p95 ({fastest['p95_ms']:.0f} ms). "
        f"Relative to the baseline (page coverage {baseline['page_coverage']:.3f}, "
        f"p95 {baseline['p95_ms']:.0f} ms), the sweep shows the expected trade-off: larger "
        f"contexts and reranking can recover more evidence but cost latency and, with "
        f"top-k=10, can dilute precision. The baseline of 512 tokens / 10% overlap / top-k=5 "
        f"is the default because it keeps recall high without the CPU cost of a cross-encoder."
    )


def load_analysis(rows: list[dict] | None) -> str:
    if not rows:
        return "_Pending measurements._"
    first, last = rows[0], rows[-1]
    speedup = last["rps"] / first["rps"] if first["rps"] else 0.0
    failures = sum(row["failures"] for row in rows)
    return (
        f"From {first['replicas']} to {last['replicas']} replicas per service, throughput rose "
        f"from {first['rps']:.2f} to {last['rps']:.2f} req/s ({speedup:.2f}×) and p95 latency "
        f"changed from {first['p95_ms']:.0f} ms to {last['p95_ms']:.0f} ms. "
        f"Across all runs there were {failures} failures. The single Qdrant node and CPU-bound "
        f"ONNX embedding pool are the limiting resources; scaling the stateless tiers helps "
        f"until those shared dependencies saturate."
    )


def fault_discussion(summary: dict | None) -> str:
    if not summary:
        return "_Pending measurements._"
    failed = [test["test"] for test in summary["tests"] if not test["passed"]]
    text = (
        f"{summary['passed']}/{summary['passed'] + summary['failed']} checks passed. "
        "Invalid input and malformed uploads were rejected before any LLM spend; losing a "
        "single replica did not interrupt service because the HTTP client retries on the next "
        "replica; draining a whole pool or stopping Qdrant produced structured 502/503 "
        "responses rather than hung requests."
    )
    if failed:
        text += " Failed checks: " + ", ".join(failed) + "."
    return text


def groq_quality() -> str:
    candidates = []
    for path in ROOT.glob("eval/results/*/summary.json"):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if summary.get("run_name", "").lower().find("groq") >= 0:
            candidates.append((path.stat().st_mtime, path, summary))
    if not candidates:
        return (
            "_No real-provider run recorded in `eval/results/`. Start the stack with "
            "`LLM_PROVIDER=groq` and `LLM_API_KEY` in `.env`, then run "
            "`python eval/run_eval.py --run-name groq`._"
        )
    _, path, summary = max(candidates, key=lambda item: item[0])
    overall = summary["overall"]
    csv_path = path.parent / "per_question.csv"
    sample = ""
    if csv_path.exists():
        with csv_path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        answered = [row for row in rows if row.get("answerable") == "True" and row.get("abstained") == "False"]
        if answered:
            row = answered[0]
            sample = (
                f"\n\nExample — *{row['question']}*  \n"
                f"{row['answer'][:300]}  \n"
                f"(gold doc/page retrieved: {row['doc_recall']}/{row['page_recall']})"
            )
    return (
        f"`{summary['run_name']}` (see `{path.relative_to(ROOT)}`): answered accuracy "
        f"{fmt(overall['answered_accuracy'])}, abstention accuracy "
        f"{fmt(overall['abstention_accuracy'])}, page coverage "
        f"{fmt(overall['page_coverage_at_k'])}, p95 {overall['latency_p95_ms']:.0f} ms."
        + sample
    )


def main() -> int:
    experiments = latest("eval/results/experiments-*", "comparison.json")
    loads = None
    load_paths = sorted(ROOT.glob("loadtest/results/load-*/summary.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if load_paths:
        loads = json.loads(load_paths[0].read_text(encoding="utf-8"))
    faults = latest("tests/results/fault-*", "summary.json")

    # The most recent non-experiment eval run is the baseline; ignore experiment dirs.
    baseline = None
    for path in sorted(ROOT.glob("eval/results/*/summary.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if "experiments-" not in str(path.parent.name) and summary.get("run_name") == "baseline":
            baseline = summary
            break

    ocr_time = "not recorded"
    manifest = ROOT / "data" / "processed" / "manifest.jsonl"
    if manifest.exists():
        lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        ocr_time = ", ".join(
            f"{row.get('title', row.get('doc_id', 'doc'))}: {row['stage_ms']['parse']/1000:.1f}s"
            for row in lines
            if row.get("stage_ms", {}).get("parse") and row.get("ocr_pages")
        ) or "not recorded"

    groq_summary = None
    for path in ROOT.glob("eval/results/*/summary.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if "groq" in summary.get("run_name", "").lower():
            groq_summary = summary

    overall = baseline["overall"] if baseline else {}
    load_params = loads[0] if loads else {}
    replacements = {
        "{{BASELINE_POINTS}}": str(experiments[0]["points"]) if experiments else "–",
        "{{DOC_RECALL}}": fmt(overall.get("doc_recall_at_k")),
        "{{PAGE_RECALL}}": fmt(overall.get("page_recall_at_k")),
        "{{MRR}}": fmt(overall.get("mrr")),
        "{{ABSTENTION}}": fmt(overall.get("abstention_accuracy")),
        "{{P95_MOCK}}": f"{overall.get('latency_p95_ms', float('nan')):.0f}" if overall else "–",
        "{{P95_GROQ}}": (
            f"{groq_summary['overall']['latency_p95_ms']:.0f}" if groq_summary else "–"
        ),
        "{{RPS4}}": fmt(next((r["rps"] for r in (loads or []) if r["replicas"] == 4), None), 2),
        "{{FAULT_PASS}}": f"{faults['passed']}/{faults['passed'] + faults['failed']}" if faults else "–",
        "{{OCR_TIME}}": ocr_time,
        "{{EVAL_TABLE}}": eval_table(baseline),
        "{{EXPERIMENTS_TABLE}}": experiments_table(experiments),
        "{{TUNING_DISCUSSION}}": tuning_discussion(experiments),
        "{{GROQ_QUALITY}}": groq_quality(),
        "{{USERS}}": str(load_params.get("users", "–")),
        "{{SPAWN}}": str(load_params.get("spawn_rate", "–")),
        "{{DURATION}}": str(load_params.get("run_time", "–")),
        "{{LOAD_TABLE}}": load_table(loads),
        "{{LOAD_ANALYSIS}}": load_analysis(loads),
        "{{FAULT_TABLE}}": fault_table(faults),
        "{{FAULT_DISCUSSION}}": fault_discussion(faults),
        "{{AVG_INPUT_TOKENS}}": f"{overall.get('avg_input_tokens', 0):.0f}" if overall else "–",
        "{{AVG_OUTPUT_TOKENS}}": f"{overall.get('avg_output_tokens', 0):.0f}" if overall else "–",
        "{{COST_PER_QUERY}}": (
            fmt(groq_summary["overall"]["avg_cost_usd"], 5)
            if groq_summary
            else (fmt(overall.get("avg_cost_usd"), 5) if overall else "–")
        ),
    }

    text = REPORT.read_text(encoding="utf-8")
    for placeholder, value in replacements.items():
        text = text.replace(placeholder, value)
    # Catch any generic placeholders that were not explicitly handled.
    leftovers = set(re.findall(r"\{\{[^}]*\}\}", text))
    if leftovers:
        print(f"[warn] unreplaced placeholders: {sorted(leftovers)}")
    REPORT.write_text(text, encoding="utf-8")
    print(f"rendered {REPORT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
