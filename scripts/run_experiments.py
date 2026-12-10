"""Run chunking / retrieval experiments end-to-end and compare them.

For each configuration the collection is reset, the corpus is re-ingested with
explicit chunk parameters, and the 50-question evaluation is executed.  Results
land in eval/results/experiments-<timestamp>/.

Example:
    python scripts/run_experiments.py
    python scripts/run_experiments.py --only baseline topk10
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
FIGURES = ROOT / "reports" / "figures"
GATEWAY = "http://localhost:8000"
INGESTION = "http://localhost:8005"

CONFIGS = [
    {"name": "baseline", "chunk": 512, "overlap": 10, "top_k": 5, "rerank": False},
    {"name": "chunk256", "chunk": 256, "overlap": 10, "top_k": 5, "rerank": False},
    {"name": "chunk1024", "chunk": 1024, "overlap": 10, "top_k": 5, "rerank": False},
    {"name": "overlap0", "chunk": 512, "overlap": 0, "top_k": 5, "rerank": False},
    {"name": "overlap20", "chunk": 512, "overlap": 20, "top_k": 5, "rerank": False},
    {"name": "topk3", "chunk": 512, "overlap": 10, "top_k": 3, "rerank": False},
    {"name": "topk10", "chunk": 512, "overlap": 10, "top_k": 10, "rerank": False},
    {"name": "rerank", "chunk": 512, "overlap": 10, "top_k": 5, "rerank": True},
]


def sh(cmd: list[str], env: dict | None = None, timeout: int = 1200) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True, timeout=timeout)


def wait_ready(timeout: float = 180.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"{GATEWAY}/ready", timeout=5.0).status_code == 200:
                return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    raise TimeoutError("gateway did not become ready")


def set_rerank(enabled: bool) -> None:
    env = os.environ.copy()
    env["RERANK_ENABLED"] = "true" if enabled else "false"
    result = sh(["docker", "compose", "up", "-d", "--no-build", "retrieval"], env=env)
    if result.returncode != 0:
        print(result.stderr[-1500:])
        raise RuntimeError("could not recreate retrieval")
    wait_ready()


def reset_and_ingest(config: dict, client: httpx.Client) -> dict:
    response = client.post(f"{INGESTION}/admin/reset", params={"confirm": "true"}, timeout=120.0)
    response.raise_for_status()

    params = {
        "scan": "true",
        "wait": "true",
        "chunk_size_tokens": config["chunk"],
        "chunk_overlap_pct": config["overlap"],
        "pipeline_version": f"exp-{config['name']}",
    }
    started = time.perf_counter()
    response = client.post(f"{INGESTION}/ingest", params=params, timeout=1800.0)
    response.raise_for_status()
    elapsed = time.perf_counter() - started
    job = response.json()["job"]

    documents = client.get(f"{INGESTION}/ingest/documents", timeout=60.0).json()
    points = (documents.get("collection") or {}).get("points_count") or 0
    statuses = {doc.get("status") for doc in job.get("documents", [])}
    if statuses - {"indexed", "duplicate"}:
        raise RuntimeError(f"ingestion did not fully succeed: {job}")
    return {
        "ingest_s": round(elapsed, 1),
        "points": points,
        "chunks_per_doc": {d["doc_id"]: d["chunks"] for d in job.get("documents", [])},
    }


def run_eval(config: dict, out_dir: Path) -> dict:
    cmd = [
        sys.executable,
        str(ROOT / "eval" / "run_eval.py"),
        "--run-name",
        config["name"],
        "--top-k",
        str(config["top_k"]),
        "--rerank",
        "on" if config["rerank"] else "off",
        "--out-dir",
        str(out_dir),
    ]
    result = sh(cmd, timeout=1800)
    if result.returncode != 0:
        print(result.stdout[-3000:])
        print(result.stderr[-3000:])
        raise RuntimeError(f"evaluation failed for {config['name']}")
    return json.loads((out_dir / config["name"] / "summary.json").read_text(encoding="utf-8"))


def plot(rows: list[dict], stamp: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] plot skipped: {exc}")
        return
    FIGURES.mkdir(parents=True, exist_ok=True)
    names = [r["name"] for r in rows]
    x = range(len(names))
    width = 0.27
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    axes[0].bar([i - width for i in x], [r["doc_recall"] for r in rows], width, label="doc recall@k")
    axes[0].bar(list(x), [r["page_recall"] for r in rows], width, label="page recall@k")
    axes[0].bar([i + width for i in x], [r["mrr"] for r in rows], width, label="MRR")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(names, rotation=25, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Retrieval quality by configuration")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(names, [r["p95_ms"] for r in rows], color="#ef4444")
    axes[1].set_title("p95 end-to-end latency (ms)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    path = FIGURES / f"experiments-{stamp}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=[], help="Run only these configuration names")
    parser.add_argument("--top-k", type=int, default=None, help="Override top-k for every configuration")
    args = parser.parse_args()

    configs = [c for c in CONFIGS if not args.only or c["name"] in args.only]
    if args.top_k is not None:
        for config in configs:
            config["top_k"] = args.top_k

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = RESULTS / f"experiments-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    wait_ready()

    with httpx.Client(timeout=1800.0) as client:
        for index, config in enumerate(configs, 1):
            print(f"\n=== [{index}/{len(configs)}] {config['name']} ===")
            set_rerank(config["rerank"])
            index_stats = reset_and_ingest(config, client)
            print(f"  indexed {index_stats['points']} points in {index_stats['ingest_s']}s")

            summary = run_eval(config, out_dir)
            overall = summary["overall"]
            row = {
                "name": config["name"],
                "chunk_size_tokens": config["chunk"],
                "chunk_overlap_pct": config["overlap"],
                "top_k": config["top_k"],
                "rerank": config["rerank"],
                "points": index_stats["points"],
                "ingest_s": index_stats["ingest_s"],
                "doc_recall": overall["doc_recall_at_k"],
                "page_recall": overall["page_recall_at_k"],
                "doc_coverage": overall["doc_coverage_at_k"],
                "page_coverage": overall["page_coverage_at_k"],
                "precision": overall["precision_at_k"],
                "mrr": overall["mrr"],
                "answered_accuracy": overall["answered_accuracy"],
                "abstention_accuracy": overall["abstention_accuracy"],
                "p50_ms": overall["latency_p50_ms"],
                "p95_ms": overall["latency_p95_ms"],
                "false_answer_rate": overall["false_answer_rate"],
                "false_abstain_rate": overall["false_abstain_rate"],
            }
            rows.append(row)
            print(
                f"  doc_recall={row['doc_recall']:.3f} page_recall={row['page_recall']:.3f} "
                f"mrr={row['mrr']:.3f} p95={row['p95_ms']:.0f}ms"
            )

    set_rerank(False)
    (out_dir / "comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (out_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        f"# Parameter experiments — {stamp}",
        "",
        "| Config | Chunk | Overlap | top-k | Rerank | Points | Doc recall | Page recall | Doc coverage | Page coverage | Precision | MRR | p95 ms |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['chunk_size_tokens']} | {row['chunk_overlap_pct']}% | {row['top_k']} | "
            f"{'yes' if row['rerank'] else 'no'} | {row['points']} | {row['doc_recall']:.3f} | "
            f"{row['page_recall']:.3f} | {row['doc_coverage']:.3f} | {row['page_coverage']:.3f} | "
            f"{row['precision']:.3f} | {row['mrr']:.3f} | {row['p95_ms']:.0f} |"
        )
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(rows, stamp)
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
