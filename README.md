# AI Software Engineering Agent

[![CI](https://github.com/labi22/AI-Software-Engineering-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/labi22/AI-Software-Engineering-Agent/actions/workflows/ci.yml)

A multi-service AI software engineering assistant that ingests repositories, builds hybrid dense + lexical code indexes, and runs a **LangGraph ReAct agent** with **Groq function-calling** (plus OpenAI, Ollama, and offline mock support) to answer engineering questions and verify changes with exact file and line-number citations.

## Key Highlights

- **LangGraph ReAct Agent (`langgraph_agent.py`)**: Compiled `StateGraph` orchestration using `CustomChatModel` (`langchain_adapters.py`), bound tool schemas, and checkpointing (`MemorySaver` / PostgreSQL) with full step-by-step execution traces.
- **Groq Function-Calling & Provider-Neutral LLM Layer**: Native tool-calling with Groq (`openai/gpt-oss-20b` default in Docker Compose, `llama-3.3-70b-versatile` in CLI/config), OpenAI, Ollama, or offline `fake` clients, protected by RPM admission control and exponential-backoff retries.
- **4-Service Production Stack (`docker-compose.yml`)**:
  - `api` — FastAPI REST & JSON-RPC 2.0 MCP server
  - `worker` — Background worker for asynchronous repository ingestion jobs
  - `postgres` — PostgreSQL 16 + `pgvector` for embeddings, durable jobs, tenant auth, and agent run persistence
  - `redis` — Redis 7 for embedding caching, per-tenant sliding-window rate limiting, idempotency keys, and concurrency control
- **Hybrid Code Retrieval (RRF + Symbol Reranking)**: Combines dense semantic embeddings (`pgvector` / HuggingFace / OpenAI) with Okapi BM25 (`snake_case` / `camelCase` code tokenizer) using Reciprocal Rank Fusion ($k=60$) and exact symbol-definition boosting.
- **Syntax & Line-Aware Chunking**: Python AST extraction plus optional Tree-sitter symbol extraction (JS/TS/TSX, Java, Go, C#), falling back cleanly to sliding line-window chunks.
- **Safe Engineering Tools & MCP**: 6 sandboxed tools (`list_files`, `read_file`, `search_code`, `run_python`, `run_tests`, `git_diff`) with canonical path confinement, timeouts, and output caps — exposed via both the agent and `POST /v1/mcp` (plus stdio transport).

## Architecture

```mermaid
flowchart TB
    Client["Client / IDE (REST or MCP)"] --> API["api (FastAPI + LangGraphAgent)"]

    subgraph Services["Docker Compose Stack (4 Services)"]
        API
        Worker["worker (Async Ingestion)"]
        Postgres[("postgres (pgvector, jobs, auth, runs)")]
        Redis[("redis (embedding cache, rate limits, idempotency)")]
    end

    API <-->|"Embeddings, RAG, Jobs, Auth"| Postgres
    API <-->|"Cache, Rate Limit, Concurrency"| Redis
    Worker <-->|"Claim & Update Ingestion Jobs"| Postgres
    Worker -->|"Index Code Chunks"| Postgres
    API <-->|"Tool / Function Calling"| LLM["LLM Provider (Groq / OpenAI / Ollama)"]
```

### LangGraph Agent Execution Flow

```
POST /v1/agent/run
       │
       ▼
  LangGraphAgent (compiled StateGraph)
       │
  ┌────┴─────────────────────────────────────┐
  │  agent node (CustomChatModel + tools)    │
  │     │                                    │
  │     ├─ tool_calls ──► tools node         │
  │     │                    │               │
  │     │                 ToolRegistry       │
  │     │                 (sandboxed tools)  │
  │     │                    │               │
  │     └─────── loop ◄──────┘               │
  │                                          │
  │  or: final answer ──► END                │
  │  or: step budget exhausted ──► ERROR     │
  └──────────────────────────────────────────┘
       │
       ▼
  AgentResult { answer, status, steps[], citations[], duration_ms }
```

## Quick Start (One-Command Docker Compose)

### Prerequisites

- Docker & Docker Compose
- A Groq API key (`GROQ_API_KEY`) or OpenAI API key (`OPENAI_API_KEY`)

### 1. Configure Environment & Start All 4 Services

```bash
cp .env.example .env
# Add your GROQ_API_KEY (or OPENAI_API_KEY) to .env
docker compose up -d --build
```

This starts `postgres`, `redis`, `api` (port `8000`), and `worker`.
Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`, and health status is at `http://127.0.0.1:8000/health`.

### 2. Local Development Setup (Without Docker)

```bash
python -m pip install -e ".[dev,parsers]"
cp .env.example .env
uvicorn ai_software_engineering_agent.app:app --reload
```

## API Usage Examples (`curl`)

### 1. Ingest a Public GitHub Repository

```bash
curl -X POST http://127.0.0.1:8000/v1/repositories/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "github_url": "https://github.com/labi22/Fixed-Income-Analytics-Bond-Valuation-Platform",
    "ref": "main",
    "repo_id": "fixed-income-platform"
  }'
```

For asynchronous background ingestion handled by the `worker` service, use `POST /v1/repositories/ingest/async` and poll `GET /v1/repositories/ingest/jobs/{job_id}`.

### 2. Run the LangGraph Agent on a Task

```bash
curl -X POST http://127.0.0.1:8000/v1/agent/run \
  -H "Content-Type: application/json" \
  -d '{
    "task": "How is zero_rate calculated in the yield curve module? Show the relevant code and run tests to verify.",
    "repo_id": "fixed-income-platform",
    "max_steps": 10
  }'
```

### 3. Query Codebase with Hybrid Retrieval & Verified Citations

```bash
curl -X POST http://127.0.0.1:8000/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How is zero-coupon yield curve bootstrapped?",
    "repo_id": "fixed-income-platform",
    "top_k": 5,
    "retrieval_strategy": "hybrid",
    "path_patterns": ["*.py"],
    "include_debug_info": true
  }'
```

### 4. Call Tools via MCP (`POST /v1/mcp`)

```bash
curl -X POST http://127.0.0.1:8000/v1/mcp \
  -H "Content-Type: application/json" \
  -H "X-Repo-ID: fixed-income-platform" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
```

## Benchmarks & Evaluation

### Retrieval & Generation Benchmark (25 Queries)

Measured on the Fixed-Income / Bond Valuation codebase (14 files, 83 chunks) with Groq generation (`evals/eval_results_groq.md`):

| Retrieval Strategy | Hit@1 | Hit@3 | Hit@5 | Recall@5 | Precision@5 | MRR | Latency / Query |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 92.0% | 100.0% | 100.0% | 100.0% | 52.0% | 0.960 | 59.3 ms |
| BM25 | 60.0% | 72.0% | 88.0% | 88.0% | 36.8% | 0.687 | 1.2 ms |
| Hybrid (RRF k=60) | 84.0% | 100.0% | 100.0% | 100.0% | 44.8% | 0.913 | 71.9 ms |
| Hybrid (RRF k=60) + Symbol Boost | 60.0% | 100.0% | 100.0% | 100.0% | 44.8% | 0.800 | 85.5 ms |

- **Groq Generation (25 queries)**: `92.0%` Mean Faithfulness, `90.0%` Mean Symbol Recall, `67/71` Verified Citations.

### Production API Latency & Agent Benchmark

Measured against the live 4-service Docker stack (`evals/benchmark_results.md`):

| Metric | Measured Result |
| --- | --- |
| RAG Recall@5 (27 hybrid queries) | 100.0% |
| Retrieval (embed + hybrid search) p50 / mean | 51.5 ms / 68.6 ms |
| Redis Embedding Cache Hit Rate (runs 2–10) | 100.0% |
| Agent Runs (n=20) median / mean duration | 24.0 s / 26.1 s (0 errors) |
| Agent Average Citations / Reasoning Steps | 9.5 citations / 2.5 steps |

### Reproduce Benchmarks

1. **Retrieval & Groq Generation Evaluation**:
   ```bash
   git clone https://github.com/labi22/Fixed-Income-Analytics-Bond-Valuation-Platform.git /tmp/sample-repo
   git -C /tmp/sample-repo checkout d60ed53c58c4ecd1a3bb052d685a0e76cc6b5417
   export GROQ_API_KEY="your_groq_api_key"
   python scripts/run_eval.py \
     --repo /tmp/sample-repo \
     --dataset evals/benchmark.json \
     --embedding-provider huggingface \
     --eval-generation \
     --llm-provider groq \
     --max-gen-queries 25 \
     --output evals/eval_results_groq.md
   ```
2. **Live 4-Service Production Benchmark**:
   ```bash
   docker compose up -d --build
   python scripts/benchmark_production.py --url http://127.0.0.1:8000 --output evals/benchmark_results.md
   ```

### Retrieval Load Test (Locust)

Load-tests `POST /v1/rag/retrieve` (retrieval only, zero LLM calls) across 10, 25, and 50 simultaneous users for 60s each against the full 4-service Docker Compose stack (`pgvector` + Redis), comparing cold vs. warm Redis embedding cache:

- **Hardware**: 12 vCPUs, 7.3 GB RAM (Windows host running Docker Desktop)
- **Exact command**:
  ```bash
  pip install -e ".[load]"
  RATE_LIMIT_PER_MINUTE=100000 docker compose up -d --build
  python scripts/run_load_test.py --host http://127.0.0.1:8000 --repo-id fixed-income-platform
  ```

| Cache | Users | RPS | p50 | p95 | p99 | Error Rate |
| --- | --- | --- | --- | --- | --- | --- |
| cold | 10 | 9.6 | 990.0 ms | 1700.0 ms | 1900.0 ms | 0.00% |
| cold | 25 | 10.8 | 2200.0 ms | 2900.0 ms | 3900.0 ms | 0.00% |
| cold | 50 | 6.2 | 4200.0 ms | 28000.0 ms | 29000.0 ms | 0.00% |
| warm | 10 | 28.9 | 310.0 ms | 570.0 ms | 920.0 ms | 0.00% |
| warm | 25 | 31.2 | 770.0 ms | 1000.0 ms | 1200.0 ms | 0.00% |
| warm | 50 | 26.2 | 1500.0 ms | 2500.0 ms | 10000.0 ms | 0.00% |

- **Takeaway**: Across 6,575 requests (`0.00%` error rate), the warm Redis embedding cache delivers **2.9×–4.2× higher throughput** (peaking at `31.2 RPS` at 25 users) and **2.8×–3.2× lower p50 latency** compared to cold CPU embedding inference. (Note: `51.5 ms` p50 in the production benchmark above is single-client sequential latency; under 10–50 concurrent users on a single API worker, warm p50 is `310–1500 ms`.)
- Raw CSV outputs are saved to `evals/load_test_{cold,warm}_{10,25,50}u_stats.csv`.

### CI Retrieval Regression Gate

[![CI](https://github.com/labi22/AI-Software-Engineering-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/labi22/AI-Software-Engineering-Agent/actions/workflows/ci.yml)

**How the gate works**: On every push and pull request to `main`, the `retrieval-regression-gate` job in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) clones the sample repository at pinned commit `d60ed53c58c4ecd1a3bb052d685a0e76cc6b5417` (preventing score drift from upstream edits), restores the cached `sentence-transformers/all-MiniLM-L6-v2` HuggingFace model, and runs [`scripts/run_eval.py`](scripts/run_eval.py) in `--retrieval-only` mode against [`evals/benchmark.json`](evals/benchmark.json). If `hybrid_rrf_boost` drops below `--min-recall-at-5 0.95` or `--min-mrr 0.75` (set slightly under the 1.000 Recall@5 and 0.800 MRR baseline to avoid noise), the script exits with code `1` and fails the build.

```bash
python scripts/run_eval.py \
  --repo /tmp/sample-repo \
  --dataset evals/benchmark.json \
  --embedding-provider huggingface \
  --retrieval-only \
  --strategy hybrid_rrf_boost \
  --min-recall-at-5 0.95 \
  --min-mrr 0.75
```

## Configuration

See [`.env.example`](.env.example) for the full list of environment variables:

| Variable | Purpose | Default (`config.py` / Compose) |
| --- | --- | --- |
| `LLM_PROVIDER` | LLM provider (`groq`, `openai`, `ollama`, `fake`) | `openai` (`groq` in Compose) |
| `LLM_MODEL` | LLM model identifier | `gpt-4o-mini` (`openai/gpt-oss-20b` in Compose) |
| `GROQ_API_KEY` | API key for Groq inference | Empty |
| `OPENAI_API_KEY` | API key for OpenAI LLM and embeddings | Empty |
| `EMBEDDING_PROVIDER` | Embedding provider (`openai`, `huggingface`, `fake`) | `openai` (`huggingface` in Compose) |
| `VECTOR_STORE_TYPE` | Vector store backend (`memory`, `pgvector`) | `memory` (`pgvector` when `DATABASE_URL` is set) |
| `DATABASE_URL` | PostgreSQL connection URL | `None` |
| `REDIS_URL` | Redis connection URL (cache, rate limits, idempotency) | `None` |
| `ALLOWED_REPOSITORY_ROOTS` | Comma-separated approved local directory roots | Empty (`/repos` in Compose) |
| `AUTH_ENABLED` | Require `X-API-Key` authentication on protected endpoints | `false` |
| `SANDBOX_MODE` | `run_python` execution mode (`subprocess` or `docker`) | `subprocess` |
| `SANDBOX_DOCKER_IMAGE` | Ephemeral container image for `SANDBOX_MODE=docker` | `python:3.11-slim` |

### Security & Sandbox Threat Model (`run_python`)

When `SANDBOX_MODE=docker`, `run_python` executes code inside an ephemeral, uniquely named container with:

```text
--network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m
--memory 256m --cpus 0.5 --pids-limit 64 --cap-drop ALL --security-opt no-new-privileges
-v <repo_root>:/workspace:ro
```

- **Fail-closed**: If `SANDBOX_MODE=docker` and the Docker CLI/daemon is unavailable, execution fails with `Sandbox Error` rather than silently downgrading to an unsandboxed subprocess.
- **Hard timeout cleanup**: Exceeding `timeout_seconds` triggers `docker kill` + `docker rm -f` on the container name so infinite loops cannot linger.
- **Containerized API limitation (Docker socket threat model)**: When the `api` service itself runs inside Docker, launching sibling containers requires mounting `/var/run/docker.sock`, which grants root-equivalent access to the host Docker daemon. For multi-tenant production deployments, isolate code execution behind a dedicated **sandbox runner service** (separate host/VM with no access to PostgreSQL, Redis, or API keys) or use **gVisor / Firecracker microVMs** rather than mounting the Docker socket into the public API container.

## Tests

Run the full automated test suite offline (uses injected fake LLM/embedding clients and in-memory stores — no API key or database required):

```bash
pytest -v --tb=short
```

## Project Structure

```text
├── .github/workflows/ci.yml        # GitHub Actions CI pipeline
├── docker-compose.yml              # 4-service stack: postgres, redis, api, worker
├── Dockerfile                      # Container build for api and worker
├── .env.example                    # Environment configuration reference
├── docs/
│   ├── IMPLEMENTATION_PLAN.md      # Architecture & implementation plan
│   ├── RESUME_AND_INTERVIEW_NOTES.md # Benchmark, load-test & sandbox threat model notes
│   └── TASKS.md                    # Engineering task breakdown
├── evals/
│   ├── benchmark.json            # 25 pinned retrieval evaluation queries
│   ├── benchmark_results.md        # Live production API & Redis cache benchmark
│   ├── benchmark_results.json      # Raw production benchmark metrics
│   ├── eval_results_groq.md        # 25-query retrieval + Groq generation eval
│   └── eval_results_ecommerce.md   # Cross-repo retrieval eval
├── scripts/
│   ├── benchmark_production.py     # Live stack latency, cache & agent benchmark
│   ├── run_eval.py                 # Offline/Groq retrieval & generation evaluator
│   └── run_ecommerce_retrieval_eval.py
├── src/ai_software_engineering_agent/
│   ├── app.py                      # FastAPI app (REST + MCP endpoints)
│   ├── langgraph_agent.py          # LangGraph compiled StateGraph ReAct agent
│   ├── langchain_adapters.py       # CustomChatModel & tool-binding adapters
│   ├── agent.py                    # Core agent prompt, parser & error types
│   ├── agent_state.py              # AgentStatus, ToolCall, Observation, AgentResult
│   ├── agent_persistence.py        # Durable agent run storage
│   ├── checkpointer.py             # LangGraph state checkpointing
│   ├── worker.py                   # Async background ingestion job worker
│   ├── ingestion_jobs.py           # Ingestion job queue & state store
│   ├── coordination.py             # Redis rate limiting, idempotency & caching
│   ├── auth.py                     # Multi-tenant API-key auth & ownership
│   ├── llm.py                      # Provider-neutral LLM client + Groq/OpenAI/fake
│   ├── llm_admission.py            # RPM admission control & retry policy
│   ├── embeddings.py               # OpenAI, HuggingFace & fake embedding clients
│   ├── rag.py                      # RAGService: ingest, retrieve, answer, cite
│   ├── retrieval.py                # HybridRetriever, RRF fusion, SymbolBoostReranker
│   ├── lexical.py                  # CodeTokenizer & Okapi BM25Index
│   ├── ingestion.py                # Repository scanner, AST & window chunker
│   ├── tree_sitter_parsers.py      # Multi-language Tree-sitter symbol extraction
│   ├── vector_store.py             # InMemoryVectorStore & PgVectorStore
│   ├── tools.py                    # ToolSchema & ToolRegistry
│   ├── engineering_tools.py        # 6 sandboxed engineering tools
│   ├── mcp.py                      # JSON-RPC 2.0 MCP server, client & stdio transport
│   ├── safety.py                   # Path confinement, git ref & pytest allowlists
│   ├── metrics.py                  # Prometheus-style metrics endpoint helpers
│   ├── logging_config.py           # Structured logging configuration
│   ├── evaluation.py               # Retrieval & generation evaluation metrics
│   ├── models.py                   # Shared dataclasses
│   └── config.py                   # Environment-driven Settings
└── tests/                          # Automated unit & integration test suite
```
