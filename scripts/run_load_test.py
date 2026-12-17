"""Run cold and warm Locust load tests (10, 25, 50 users x 60s) against /v1/rag/retrieve.

Prerequisites:
    RATE_LIMIT_PER_MINUTE=100000 docker compose up -d --build

Usage:
    python scripts/run_load_test.py --host http://127.0.0.1:8000 --repo-id fixed-income-platform
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request


def _ingest_sample_repo(host: str, repo_id: str, github_url: str, ref: str) -> None:
    payload = json.dumps(
        {
            "github_url": github_url,
            "ref": ref,
            "repo_id": repo_id,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{host}/v1/repositories/ingest",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            print(f"Ingested {repo_id}: {body}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ingest failed ({exc.code}): {detail}") from exc


def _run_locust(
    host: str,
    repo_id: str,
    cache_mode: str,
    users: int,
    duration_seconds: int,
    csv_prefix: Path,
) -> dict[str, str]:
    env = os.environ.copy()
    env["LOCUST_REPO_ID"] = repo_id
    env["LOCUST_CACHE_MODE"] = cache_mode
    spawn_rate = min(users, 10)
    cmd = [
        sys.executable,
        "-m",
        "locust",
        "-f",
        "scripts/locustfile.py",
        "--headless",
        "-u",
        str(users),
        "-r",
        str(spawn_rate),
        "-t",
        f"{duration_seconds}s",
        "--host",
        host,
        "--csv",
        str(csv_prefix),
        "--only-summary",
    ]
    subprocess.run(cmd, env=env, check=True)

    stats_file = Path(f"{csv_prefix}_stats.csv")
    with stats_file.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Name") == "Aggregated":
                total_reqs = int(row.get("Request Count", "0") or 0)
                failures = int(row.get("Failure Count", "0") or 0)
                err_rate = (failures / total_reqs * 100.0) if total_reqs else 0.0
                return {
                    "cache": cache_mode,
                    "users": str(users),
                    "rps": f"{float(row.get('Requests/s', 0.0)):.1f}",
                    "p50": f"{float(row.get('50%', 0.0)):.1f} ms",
                    "p95": f"{float(row.get('95%', 0.0)):.1f} ms",
                    "p99": f"{float(row.get('99%', 0.0)):.1f} ms",
                    "error_rate": f"{err_rate:.2f}%",
                }
    raise RuntimeError(f"Aggregated row not found in {stats_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cold and warm Locust load tests.")
    parser.add_argument("--host", default="http://127.0.0.1:8000")
    parser.add_argument("--repo-id", default="fixed-income-platform")
    parser.add_argument(
        "--github-url",
        default="https://github.com/labi22/Fixed-Income-Analytics-Bond-Valuation-Platform",
    )
    parser.add_argument("--ref", default="main")
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--skip-ingest", action="store_true")
    args = parser.parse_args()

    if not args.skip_ingest:
        _ingest_sample_repo(args.host, args.repo_id, args.github_url, args.ref)

    out_dir = Path("evals")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    for cache_mode in ("cold", "warm"):
        for users in (10, 25, 50):
            prefix = out_dir / f"load_test_{cache_mode}_{users}u"
            print(f"\n=== Running {cache_mode} cache load test: {users} users for {args.duration}s ===")
            rows.append(
                _run_locust(
                    host=args.host,
                    repo_id=args.repo_id,
                    cache_mode=cache_mode,
                    users=users,
                    duration_seconds=args.duration,
                    csv_prefix=prefix,
                )
            )

    print("\n| Cache | Users | RPS | p50 | p95 | p99 | Error Rate |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(
            f"| {r['cache']} | {r['users']} | {r['rps']} | {r['p50']} | {r['p95']} | {r['p99']} | {r['error_rate']} |"
        )


if __name__ == "__main__":
    main()
