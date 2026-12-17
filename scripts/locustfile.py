"""Locust load test targeting the retrieval-only endpoint (/v1/rag/retrieve).

Usage:
    LOCUST_REPO_ID=fixed-income-platform LOCUST_CACHE_MODE=warm \
      locust -f scripts/locustfile.py --headless -u 25 -r 5 -t 60s \
      --host http://127.0.0.1:8000 --csv evals/load_test_warm_25u
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import uuid

from locust import HttpUser, task


_BENCHMARK_PATH = Path(__file__).resolve().parents[1] / "evals" / "benchmark.json"
if _BENCHMARK_PATH.exists():
    _QUERIES = [item["question"] for item in json.loads(_BENCHMARK_PATH.read_text(encoding="utf-8"))]
else:
    _QUERIES = [
        "How is a bond priced using discount factors from the yield curve?",
        "Where is yield to maturity calculated using root finding?",
        "How is Macaulay duration computed for coupon-bearing bonds?",
    ]

_REPO_ID = os.getenv("LOCUST_REPO_ID", "fixed-income-platform")
_STRATEGY = os.getenv("LOCUST_STRATEGY", "hybrid")
_TOP_K = int(os.getenv("LOCUST_TOP_K", "5"))
_CACHE_MODE = os.getenv("LOCUST_CACHE_MODE", "warm").strip().lower()


class RetrievalUser(HttpUser):
    """Simulated user sending retrieval-only requests without LLM generation."""

    @task
    def retrieve_code(self) -> None:
        base_query = random.choice(_QUERIES)
        query = (
            f"{base_query} [{uuid.uuid4().hex[:8]}]"
            if _CACHE_MODE == "cold"
            else base_query
        )
        payload = {
            "query": query,
            "repo_id": _REPO_ID,
            "top_k": _TOP_K,
            "retrieval_strategy": _STRATEGY,
        }
        with self.client.post(
            "/v1/rag/retrieve",
            json=payload,
            name="/v1/rag/retrieve",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:200]}")
            else:
                data = resp.json()
                if not isinstance(data.get("retrieved_chunks"), list):
                    resp.failure("Missing retrieved_chunks list")
