"""Run Locust against the gateway at 1, 2 and 4 replicas and record results.

The gateway sits behind HAProxy; retrieval and generation are reached through
Docker DNS round-robin.  Scaling those services with `docker compose --scale`
is therefore enough for the extra capacity to be used, with no config changes.

Examples
--------
python scripts/run_load_tests.py
python scripts/run_load_tests.py --replicas 1,2,4 --users 24 --run-time 2m
python scripts/run_load_tests.py --real-llm --users 8 --run-time 90s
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
RESULTS = ROOT / "loadtest" / "results"
FIGURES = ROOT / "reports" / "figures"
GATEWAY = "http://localhost:8000"
STATS = "http://localhost:8404/stats;csv"
SERVICES = ("gateway", "retrieval", "generation", "embedding")


def run(cmd: list[str], *, env: dict | None = None, timeout: int = 900, quiet: bool = False) -> subprocess.CompletedProcess:
    printable = " ".join(cmd)
    if not quiet:
        print(f"$ {printable}")
    return subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        timeout=timeout,
        text=True,
        capture_output=quiet,
    )


def compose_env(args: argparse.Namespace) -> dict:
    env = os.environ.copy()
    env.setdefault("LLM_PROVIDER", "mock" if not args.real_llm else "groq")
    if not args.real_llm:
        env["MOCK_LLM_LATENCY_MS"] = str(args.mock_latency_ms)
    if args.overlap_pct is not None:
        env["CHUNK_OVERLAP_PCT"] = str(args.overlap_pct)
    if args.rerank_enabled:
        env["RERANK_ENABLED"] = "true"
    return env


def haproxy_gateways_up() -> int:
    try:
        response = httpx.get(STATS, timeout=3.0)
        response.raise_for_status()
    except Exception:
        return 0
    lines = [line for line in response.text.splitlines() if line and not line.startswith("#")]
    if not lines:
        return 0
    header_line = next(line for line in response.text.splitlines() if line.startswith("#"))
    header = [h.strip().lstrip("#").strip() for h in next(csv.reader([header_line]))]
    index = {name: i for i, name in enumerate(header)}
    try:
        px, sv, status = index["pxname"], index["svname"], index["status"]
    except KeyError:
        return 0
    count = 0
    for row in csv.reader(lines):
        if len(row) <= max(px, sv, status):
            continue
        if row[px] == "gateway_pool" and row[sv].startswith("gw") and row[status] == "UP":
            count += 1
    return count


def wait_for(gateways: int, timeout: float = 90.0) -> None:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        try:
            ready = httpx.get(f"{GATEWAY}/ready", timeout=5.0)
            up = haproxy_gateways_up()
            last = f"haproxy gateways UP={up}, /ready={ready.status_code}"
            if ready.status_code == 200 and up >= gateways:
                print(f"  ready: {last}")
                return
        except Exception as exc:  # noqa: BLE001
            last = str(exc)
        time.sleep(3)
    raise TimeoutError(f"stack did not reach {gateways} gateway replicas: {last}")


def scale(replicas: int, env: dict) -> None:
    cmd = ["docker", "compose", "up", "-d", "--no-build"]
    for service in SERVICES:
        cmd += ["--scale", f"{service}={replicas}"]
    result = run(cmd, env=env, timeout=1200)
    if result.returncode != 0:
        raise RuntimeError(f"compose scale failed ({result.returncode})")
    wait_for(replicas)


def locust_run(args: argparse.Namespace, replicas: int, prefix: Path, env: dict) -> dict:
    target = f"http://localhost:8000"
    cmd = [
        sys.executable,
        "-m",
        "locust",
        "-f",
        str(ROOT / "loadtest" / "locustfile.py"),
        "--headless",
        "--only-summary",
        "--host",
        target,
        "-u",
        str(args.users),
        "-r",
        str(args.spawn_rate),
        "-t",
        args.run_time,
        "--csv",
        str(prefix),
        "--html",
        str(prefix.with_suffix(".html")),
        "--loglevel",
        "WARNING",
    ]
    started = time.time()
    result = run(cmd, env=env, timeout=args.timeout)
    elapsed = time.time() - started
    if result.returncode != 0:
        print(f"  locust exited with {result.returncode} (results may be partial)")

    stats_path = prefix.parent / f"{prefix.name}_stats.csv"
    stats = parse_stats(stats_path)
    stats.update(
        {
            "replicas": replicas,
            "users": args.users,
            "spawn_rate": args.spawn_rate,
            "run_time": args.run_time,
            "elapsed_s": round(elapsed, 1),
            "mock_llm": not args.real_llm,
            "mock_latency_ms": 0 if args.real_llm else args.mock_latency_ms,
        }
    )
    return stats


def parse_stats(path: Path) -> dict:
    if not path.exists():
        return {"requests": 0, "failures": 0, "rps": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    row = next((r for r in rows if (r.get("Name") or "").strip().lower() == "aggregated"), None)
    if row is None:
        row = next((r for r in rows if (r.get("Type") or "").strip().lower() == "aggregated"), rows[-1] if rows else {})
    return {
        "requests": int(float(row.get("Request Count") or 0)),
        "failures": int(float(row.get("Failure Count") or 0)),
        "rps": float(row.get("Requests/s") or 0.0),
        "p50_ms": float(row.get("50%") or 0.0),
        "p95_ms": float(row.get("95%") or 0.0),
        "p99_ms": float(row.get("99%") or 0.0),
        "avg_ms": float(row.get("Average Response Time") or 0.0),
        "max_ms": float(row.get("Max Response Time") or 0.0),
    }


def container_stats() -> list[dict]:
    try:
        result = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}"],
            text=True,
            capture_output=True,
            timeout=60,
        )
    except Exception:  # noqa: BLE001
        return []
    rows = []
    for line in result.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and "ragops" in parts[0]:
            rows.append({"name": parts[0], "cpu": parts[1], "memory": parts[2]})
    return rows


def plot(summary: list[dict], run_name: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] plot skipped: {exc}")
        return
    FIGURES.mkdir(parents=True, exist_ok=True)
    points = [row for row in summary if row.get("requests", 0) > 0]
    if not points:
        return
    replicas = [p["replicas"] for p in points]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(replicas, [p["rps"] for p in points], marker="o", color="#4ea1ff")
    axes[0].set_xlabel("replicas per service")
    axes[0].set_ylabel("requests/s")
    axes[0].set_title("Throughput")
    axes[0].set_xticks(replicas)
    axes[0].grid(alpha=0.25)
    axes[1].plot(replicas, [p["p95_ms"] for p in points], marker="o", color="#ef4444", label="p95")
    axes[1].plot(replicas, [p["p50_ms"] for p in points], marker="o", color="#22c55e", label="p50")
    axes[1].set_xlabel("replicas per service")
    axes[1].set_ylabel("latency (ms)")
    axes[1].set_title("Query latency")
    axes[1].set_xticks(replicas)
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)
    fig.suptitle(f"Load test — {run_name}")
    fig.tight_layout()
    path = FIGURES / f"loadtest-{run_name}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicas", default="1,2,4", help="Comma-separated replica counts")
    parser.add_argument("--users", type=int, default=20)
    parser.add_argument("--spawn-rate", type=int, default=5)
    parser.add_argument("--run-time", default="90s")
    parser.add_argument("--timeout", type=int, default=1800, help="Locust subprocess timeout (s)")
    parser.add_argument("--mock-latency-ms", type=int, default=0)
    parser.add_argument("--real-llm", action="store_true", help="Use the configured real provider instead of mock")
    parser.add_argument("--rerank-enabled", action="store_true")
    parser.add_argument("--overlap-pct", type=int, default=None)
    parser.add_argument("--keep", action="store_true", help="Do not scale back to 1 replica at the end")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"load-{stamp}"
    out_dir = RESULTS / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    env = compose_env(args)
    replica_counts = [int(x) for x in args.replicas.split(",") if x.strip()]
    summary: list[dict] = []

    for replicas in replica_counts:
        print(f"\n=== scaling {SERVICES} to {replicas} replica(s) ===")
        scale(replicas, env)
        time.sleep(5)  # let HAProxy/DNS settle before the ramp
        stats = locust_run(args, replicas, out_dir / f"r{replicas}", env)
        stats["container_stats"] = container_stats()
        summary.append(stats)
        print(
            f"  rps={stats['rps']:.2f} p50={stats['p50_ms']:.0f}ms "
            f"p95={stats['p95_ms']:.0f}ms failures={stats['failures']}"
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[k for k in summary[0].keys() if k != "container_stats"])
        writer.writeheader()
        for row in summary:
            writer.writerow({k: v for k, v in row.items() if k != "container_stats"})

    plot(summary, run_name)
    print(f"\nwrote {out_dir}")

    if not args.keep:
        print("\n=== scaling back to 1 replica ===")
        scale(1, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
