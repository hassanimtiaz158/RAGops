"""Fault-tolerance checks against the running Compose stack.

Covers: invalid input, unknown routes, losing one retrieval/generation replica,
losing the whole generation pool, stopping Qdrant, and malformed ingestion
uploads.  Results are written to tests/results/fault-<timestamp>.{json,md}.

Run:
    python scripts/fault_tests.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "tests" / "results"
QUESTION = "What perils are covered under Section I of the private car policy?"
COMPOSE = ["docker", "compose"]


def sh(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=timeout)


def container_ids(service: str) -> list[str]:
    result = sh([*COMPOSE, "ps", "-q", service], timeout=60)
    return [x.strip() for x in result.stdout.splitlines() if x.strip()]


def wait_http(url: str, timeout: float = 120.0, expect: int = 200) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(url, timeout=5.0).status_code == expect:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    return False


def query(client: httpx.Client, gateway: str, attempts: int = 5) -> list[int]:
    codes = []
    for _ in range(attempts):
        try:
            response = client.post(
                f"{gateway}/v1/query",
                json={"question": QUESTION, "top_k": 5},
                timeout=90.0,
            )
            codes.append(response.status_code)
        except Exception as exc:  # noqa: BLE001
            print(f"  query exception: {type(exc).__name__}")
            codes.append(0)
        time.sleep(0.5)
    return codes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", default="http://localhost:8000")
    parser.add_argument("--ingestion", default="http://localhost:8005")
    parser.add_argument("--skip-destructive", action="store_true", help="Do not stop Qdrant or drain a pool")
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = RESULTS / f"fault-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    def record(name: str, expected: str, observed, passed: bool, notes: str = "") -> None:
        entry = {
            "test": name,
            "expected": expected,
            "observed": observed,
            "passed": bool(passed),
            "notes": notes,
        }
        records.append(entry)
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: expected {expected}, observed {observed}")

    with httpx.Client(timeout=120.0) as client:
        baseline_codes = query(client, args.gateway, 2)
        record("baseline_query", "200", baseline_codes, all(c == 200 for c in baseline_codes))

        response = client.post(f"{args.gateway}/v1/query", json={"question": "x"})
        record("invalid_payload", "422", response.status_code, response.status_code == 422)

        response = client.post(f"{args.gateway}/v1/query", json={"question": "a" * 3000})
        record("oversize_question", "422", response.status_code, response.status_code == 422)

        response = client.get(f"{args.gateway}/missing-route")
        record("unknown_route", "404", response.status_code, response.status_code == 404)

        bad_file = out_dir / "not-a-pdf.pdf"
        bad_file.write_bytes(b"this is definitely not a pdf")
        with bad_file.open("rb") as handle:
            response = client.post(
                f"{args.ingestion}/ingest/upload",
                files={"file": ("not-a-pdf.pdf", handle, "application/pdf")},
                params={"wait": "true"},
            )
        record("invalid_pdf_upload", "422", response.status_code, response.status_code == 422)

        # --- one retrieval replica dies ----------------------------------
        sh([*COMPOSE, "up", "-d", "--no-build", "--scale", "retrieval=2"], timeout=900)
        time.sleep(12)
        ids = container_ids("retrieval")
        record("retrieval_scaled", ">=2 containers", len(ids), len(ids) >= 2)
        if len(ids) >= 2:
            sh(["docker", "kill", ids[0]], timeout=60)
            codes = query(client, args.gateway, 8)
            record("query_during_retrieval_replica_loss", "all 200", codes, all(c == 200 for c in codes))
            wait_http(f"{args.gateway}/ready", timeout=args.timeout)
            codes = query(client, args.gateway, 3)
            record("query_after_retrieval_recovery", "all 200", codes, all(c == 200 for c in codes))

        # --- one generation replica dies ---------------------------------
        sh([*COMPOSE, "up", "-d", "--no-build", "--scale", "generation=2"], timeout=900)
        time.sleep(12)
        ids = container_ids("generation")
        record("generation_scaled", ">=2 containers", len(ids), len(ids) >= 2)
        if len(ids) >= 2:
            sh(["docker", "kill", ids[0]], timeout=60)
            codes = query(client, args.gateway, 8)
            record("query_during_generation_replica_loss", "all 200", codes, all(c == 200 for c in codes))
            wait_http(f"{args.gateway}/ready", timeout=args.timeout)
            codes = query(client, args.gateway, 3)
            record("query_after_generation_recovery", "all 200", codes, all(c == 200 for c in codes))

        if not args.skip_destructive:
            # --- generation pool drained ---------------------------------
            sh([*COMPOSE, "stop", "generation"], timeout=300)
            time.sleep(3)
            codes = query(client, args.gateway, 2)
            record("query_without_generation", "502/503, no hang", codes, all(c in (502, 503) for c in codes))

            sh([*COMPOSE, "up", "-d", "--no-build", "--scale", "generation=1"], timeout=900)
            wait_http(f"{args.gateway}/ready", timeout=args.timeout)
            codes = query(client, args.gateway, 3)
            record("query_after_generation_restored", "all 200", codes, all(c == 200 for c in codes))

            # --- vector store down ---------------------------------------
            sh([*COMPOSE, "stop", "qdrant"], timeout=300)
            time.sleep(3)
            codes = query(client, args.gateway, 2)
            record("query_without_qdrant", "503, no hang", codes, all(c in (502, 503) for c in codes))

            sh([*COMPOSE, "up", "-d", "--no-build", "qdrant"], timeout=600)
            wait_http(f"http://localhost:6333/collections", timeout=args.timeout)
            wait_http(f"{args.gateway}/ready", timeout=args.timeout)
            codes = query(client, args.gateway, 3)
            record("query_after_qdrant_restored", "all 200", codes, all(c == 200 for c in codes))

    # Restore the default replica count.
    sh([*COMPOSE, "up", "-d", "--no-build", "--scale", "retrieval=1", "--scale", "generation=1"], timeout=900)

    passed = sum(1 for r in records if r["passed"])
    summary = {"started_at": stamp, "passed": passed, "failed": len(records) - passed, "tests": records}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [f"# Fault-tolerance results — {stamp}", "", "| Test | Expected | Observed | Result |", "|---|---|---|---|"]
    for entry in records:
        observed = entry["observed"]
        if isinstance(observed, list):
            observed = ", ".join(str(x) for x in observed)
        lines.append(f"| {entry['test']} | {entry['expected']} | {observed} | {'PASS' if entry['passed'] else 'FAIL'} |")
    lines += ["", f"**{passed} passed, {len(records) - passed} failed**", ""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{passed}/{len(records)} passed; wrote {out_dir}")
    return 0 if passed == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
