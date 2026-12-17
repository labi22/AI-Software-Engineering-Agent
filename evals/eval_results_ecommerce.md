# RAG Retrieval & Generation Benchmark Results

- **Target Repository**: `_eval_ecommerce` (48 files, 227 chunks)
- **Test Suite Size**: 25 technical evaluation queries
- **Embedding / LLM Cost**: $0.00 (Offline IR Evaluation)

## Comparative Retrieval Metrics Table

| Retrieval Strategy | Hit@1 | Hit@3 | Hit@5 | Recall@5 | Precision@5 | MRR | Latency / Query |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dense | 48.0% | 80.0% | 84.0% | 84.0% | 18.4% | 0.641 | 83.7 ms |
| Bm25 | 36.0% | 76.0% | 80.0% | 80.0% | 22.4% | 0.557 | 1.0 ms |
| Hybrid (RRF k=60) | 60.0% | 76.0% | 84.0% | 84.0% | 21.6% | 0.700 | 90.0 ms |
| Hybrid (RRF k=60) + Symbol Boost | 24.0% | 72.0% | 84.0% | 84.0% | 21.6% | 0.497 | 75.8 ms |

## Failure Case Analysis

### Failure Case 1: Query ec01
- **Question**: What components and data flow make up the real-time e-commerce intelligence platform?
- **Expected File**: `docs/ARCHITECTURE.md`
- **Retrieved Files (Top 5)**: `src/__init__.py, README.md, docs/RESUME_AND_INTERVIEW_NOTES.md, docs/PROJECT_STRUCTURE.md, docs/PROJECT_ROADMAP.md`
- **MRR Score**: `0.000` (Rank: Not in top 5)
- **Root Cause Analysis**: Common file imports or overlapping class definitions between dashboard callers and core calculation engines.
### Failure Case 2: Query ec03
- **Question**: Where are Kafka topics created with their partition and retention configuration?
- **Expected File**: `src/admin/kafka_topics.py`
- **Retrieved Files (Top 5)**: `dags/ecommerce_orchestration.py, src/admin/kafka_topics.py, src/admin/kafka_topics.py, docs/KAFKA_TOPICS.md, src/admin/kafka_topics.py`
- **MRR Score**: `0.500` (Rank: 2)
- **Root Cause Analysis**: Common file imports or overlapping class definitions between dashboard callers and core calculation engines.
### Failure Case 3: Query ec04
- **Question**: How does the event generator produce realistic order events?
- **Expected File**: `docs/EVENT_GENERATOR.md`
- **Retrieved Files (Top 5)**: `src/producers/ecommerce_events.py, docs/EVENT_GENERATOR.md, docs/PROJECT_ROADMAP.md, docs/ARCHITECTURE.md, src/producers/ecommerce_producer.py`
- **MRR Score**: `0.500` (Rank: 2)
- **Root Cause Analysis**: Common file imports or overlapping class definitions between dashboard callers and core calculation engines.

