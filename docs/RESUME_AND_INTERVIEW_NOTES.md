# Resume Update & Interview Preparation Notes (Items 10, 11, 13)

This document summarizes the key engineering findings, real benchmark numbers, trade-offs, and interview talking points from implementing **Item 10 (CI Retrieval Regression Gate)**, **Item 11 (Locust Load Testing)**, and **Item 13 (Hardened Docker `run_python` Sandbox)**.

---

## 1. Item 10 — CI Retrieval Regression Gate

### What Was Built
- **Pinned Evaluation Dataset (`evals/benchmark.json`)**: 25 labeled technical queries targeting `labi22/Fixed-Income-Analytics-Bond-Valuation-Platform` pinned to commit `d60ed53c58c4ecd1a3bb052d685a0e76cc6b5417` so upstream repo edits never cause metric drift.
- **Retrieval-Only Gate (`scripts/run_eval.py`, `evaluation.py`)**: Added `--retrieval-only`, `--strategy hybrid_rrf_boost`, `--min-recall-at-5 0.95`, and `--min-mrr 0.75` (`check_regression_thresholds(...)`), failing the build with exit code `1` if retrieval quality regresses.
- **GitHub Actions Job (`.github/workflows/ci.yml`)**: `retrieval-regression-gate` runs on every push/PR to `main` and caches `~/.cache/huggingface` (`sentence-transformers/all-MiniLM-L6-v2`) to avoid re-downloading the model on every CI run.

### Key Findings & Interview Points
- **Why thresholds are slightly below baseline (`0.95` vs `1.000` Recall@5, `0.75` vs `0.800` MRR)**: Leaves a small margin for minor floating-point or model-version variance while still catching any real degradation in chunking, BM25 tokenization, RRF fusion, or symbol-boost reranking.
- **Interview soundbite**: *"Every push runs a 25-query retrieval regression gate against a pinned codebase commit using cached HuggingFace embeddings; any PR that drops `hybrid_rrf_boost` below 95% Recall@5 or 0.75 MRR fails CI automatically."*

---

## 2. Item 11 — Load Testing & Retrieval Isolation

### What Was Built
- **Isolated Retrieval Endpoint (`POST /v1/rag/retrieve`)**: Added a dedicated retrieval-only HTTP endpoint in `app.py` that executes hybrid search (dense `pgvector` + BM25 + RRF + symbol boost) with **zero LLM calls**, proving retrieval latency is decoupled from LLM generation.
- **Locust Suite (`scripts/locustfile.py`, `scripts/run_load_test.py`)**: Automated 60-second headless runs at **10, 25, and 50 concurrent users** for both **cold** (unique nonce per query -> 100% Redis cache miss) and **warm** (repeated 25 benchmark queries -> Redis embedding cache hits) modes against the 4-service Docker Compose stack (`postgres` with `pgvector`, `redis`, `api`, `worker`).

### Measured Results (12 vCPUs, 7.3 GB RAM, Windows Docker Desktop)
Across **6,575 total requests**, error rate was **0.00%**:

| Cache | Users | RPS | p50 | p95 | p99 | Error Rate |
| --- | --- | --- | --- | --- | --- | --- |
| cold | 10 | 9.6 | 990.0 ms | 1700.0 ms | 1900.0 ms | 0.00% |
| cold | 25 | 10.8 | 2200.0 ms | 2900.0 ms | 3900.0 ms | 0.00% |
| cold | 50 | 6.2 | 4200.0 ms | 28000.0 ms | 29000.0 ms | 0.00% |
| warm | 10 | 28.9 | 310.0 ms | 570.0 ms | 920.0 ms | 0.00% |
| warm | 25 | 31.2 | 770.0 ms | 1000.0 ms | 1200.0 ms | 0.00% |
| warm | 50 | 26.2 | 1500.0 ms | 2500.0 ms | 10000.0 ms | 0.00% |

### Key Findings & Resume Corrections
- **Single-client vs. Concurrent Latency**:
  - `51.5 ms` p50 (from `evals/benchmark_results.md`) is **single-client sequential** retrieval latency.
  - Under **10–50 concurrent users** on a single FastAPI/uvicorn worker with CPU-bound HuggingFace inference, warm p50 is **310–1500 ms** (`570–2500 ms` p95) and cold p50 is **990–4200 ms**.
  - **Resume recommendation**: Specify clearly whether you cite *"51.5 ms single-client p50 retrieval"* or *"31.2 RPS / 310 ms p50 at 10 concurrent users with Redis cache (2.9×–4.2× faster than cold CPU embeddings)"*. Never mix single-client and concurrent numbers without labeling them.
- **Why warm cache peaks at 25 users (`31.2 RPS`) and degrades at 50 users (`26.2 RPS`)**: A single uvicorn process + `pgvector` connection pool saturates CPU/event-loop scheduling beyond ~25 concurrent clients, and cold mode saturates much earlier (`6.2 RPS` at 50 users) because CPU-bound `sentence-transformers` inference blocks/competes for cores.
- **Gotcha fixed during testing**:
  1. `RATE_LIMIT_PER_MINUTE` defaulted to `60/min`, which would trigger HTTP 429s under load testing — made it configurable via env var in `docker-compose.yml`.
  2. `git clone --branch <ref>` in `ingestion.py` accepts branch/tag names (`main`), not raw 40-char commit SHAs.

---

## 3. Item 13 — Hardened `run_python` Sandbox & Threat Model

### What Was Built
- **`docker` Sandbox Mode (`SANDBOX_MODE=docker`)**: Executes `run_python` inside an ephemeral, named Docker container (`docker run --rm --name <id>`) with:
  - `--network none` (blocks all outbound/inbound network access & SSRF)
  - `--read-only` root filesystem + `--tmpfs /tmp:rw,noexec,nosuid,size=64m`
  - `--memory 256m` (kills memory bombs via OOM killer)
  - `--cpus 0.5` (limits CPU starvation)
  - `--pids-limit 64` (contains fork bombs)
  - `--cap-drop ALL` and `--security-opt no-new-privileges`
  - `-v <repo_root>:/workspace:ro` (repository mounted read-only)
  - Hard timeout that runs `docker kill <id>` / `docker rm -f <id>` so timed-out loops cannot linger as orphaned containers.
- **Fail-Closed Design**: If `SANDBOX_MODE=docker` and the Docker CLI/daemon is unavailable, `run_python` returns an error rather than silently downgrading to unsandboxed `subprocess`.

### Threat Model & Sibling-Container Trade-off (Interview Question!)
- **The Docker Socket Dilemma**: If the `api` service itself runs inside a Docker container and launches sibling containers via `/var/run/docker.sock`, any compromise of the `api` container grants root-equivalent control over the host Docker daemon.
- **Honest Architectural Mitigation**:
  - In local/host-run mode, the API launches ephemeral `--network=none` containers directly.
  - In containerized production deployments, the recommended pattern is either a **dedicated sandbox runner service** (isolated VM/node with no access to DB/Redis/secrets) or **gVisor / Firecracker microVMs** rather than mounting `/var/run/docker.sock` into the public API container.
