# Faithfulness-First Adaptive Hybrid RAG

A production-oriented **Hybrid Retrieval-Augmented Generation (RAG)** pipeline for commercial contract review, combining **Dense semantic search**, **Sparse BM25 lexical search**, **Reciprocal Rank Fusion (RRF)**, **ONNX Cross-Encoder reranking** over **Qdrant**, **Playbook-driven query routing**, **pre-generation abstention gating**, and **strict JSON LLM reasoning**, with automated **ACORD** (`ranx`) and **ContractNLI** benchmarking.

---

## Retrieval Architecture & Process

```mermaid
flowchart LR
    Q["User Query"] --> D["Dense Search<br/>BAAI/bge-small-en-v1.5<br/>(Top 25)"]
    Q --> S["Sparse Search<br/>Qdrant/bm25<br/>(Top 25)"]
    D --> RRF["Pure-Python RRF<br/>k = 60<br/>(Top 20 Candidates)"]
    S --> RRF
    RRF --> CE["Cross-Encoder Reranker<br/>BAAI/bge-reranker-base (ONNX)<br/>(Top 5)"]
    CE --> OUT["Final Ranked Clauses<br/>+ Provenance"]
```

### End-to-End Workflow
1. **Ingestion & Clause-Aware Chunking (Phase 1)**
   - Extracts text from PDFs (`PyMuPDF`) and CUAD contracts into `ParsedPage` records.
   - Splits contracts along section/clause boundaries into `ClauseChunk` records with strict provenance (`chunk_id`, `doc_id`, `section_title`, `page_num`, `text`).
2. **Dual-Vector Indexing & Baseline Search (Phase 2)**
   - Indexes chunks into a Qdrant collection (`contracts_hybrid`) with two named vector spaces:
     - `dense`: `BAAI/bge-small-en-v1.5` (384-dim cosine similarity)
     - `bm25`: `Qdrant/bm25` (sparse lexical vectors with IDF modifier)
   - Exposes baseline `/health` and `/search` endpoints via FastAPI.
3. **Hybrid RRF, Cross-Encoder Reranking & Benchmarking (Phase 3)**
   - **Reciprocal Rank Fusion (RRF):** Merges Top-25 Dense + Top-25 BM25 results in pure Python using $\text{score}(d) = \sum \frac{w}{60 + \text{rank}(d)}$ into Top-20 candidates.
   - **Cross-Encoder Reranker:** Scores `(query, chunk_text)` pairs using FastEmbed ONNX `BAAI/bge-reranker-base` (or `Xenova/ms-marco-MiniLM-L-6-v2`) to surface the Top-5 most relevant clauses.
   - **Automated Evaluation:** Benchmarks 4 pipelines against the ACORD test split (`qrels/test.tsv`) using `ranx`.
4. **Playbook Routing, Abstention Gate & Grounded Reasoning (Phase 4)**
   - **Risk Playbook & Router:** `rules.yaml` + `QueryRouter` classify queries/rules into weighted Dense/BM25 retrieval plans (`playbook_rule`, `lexical_heavy`, `semantic_heavy`, `balanced`) and risk-tiered abstention thresholds (`-1.5` for `High`-risk rules, `-0.4` for `Medium`-risk rules).
   - **Pre-Generation Abstention Gate:** `check_abstention` short-circuits before calling the LLM when the top Cross-Encoder score is below threshold $\tau$ (default `-0.4`), returning `"Not Mentioned"` (`"Insufficient Evidence"`).
   - **Strict JSON Reasoning:** `OpenAICompatibleLLMClient` (OpenAI, OpenRouter, or Groq defaulting to `qwen/qwen3.8-27b`) outputs structured `LLMRiskOutput` JSON, and `RiskAssessmentEngine` filters `cited_chunk_ids` to retrieved chunks only.
   - **API & Evaluation:** Exposes `/assess` and `/playbook/run` in FastAPI and benchmarks 3-class NLI + abstention metrics on ContractNLI.
5. **Persistence, Citation Verification & Async Backend (Phase 5)**
   - **Post-Generation Citation Verifier:** `verify_citations` deterministically checks every `chunk_id`, `QuotedSpan`, and inline quote (`>= 15` chars) against the Top-5 retrieved chunks, stripping ungrounded claims and flagging unsupported verdicts.
   - **PostgreSQL Persistence & Alembic:** Stores uploaded document metadata (`documents`), risk assessments (`risk_reports`), and per-query stage latencies, reranker scores, and token usage (`query_telemetry`) via SQLAlchemy 2.0 + `psycopg[binary]` + Alembic migrations.
   - **Async PDF Upload:** `POST /documents/upload` (`202 Accepted`) persists metadata and queues `parse_pdf -> chunk_pages -> index_chunks` via FastAPI `BackgroundTasks`, with status polling on `GET /documents/{doc_id}` and audit endpoints `GET /reports` and `GET /telemetry`.

---

## Project Structure

```text
hybrid rag/
├── alembic/
│   ├── env.py                # Alembic environment wired to SQLAlchemy Base.metadata
│   └── versions/             # Database schema migrations (0001_phase5_initial.py)
├── data/
│   ├── raw/                  # Cached CUAD, ContractNLI, and ACORD datasets
│   └── processed/            # cuad_chunks.jsonl and acord_benchmark_results.csv
├── src/hybrid_rag/
│   ├── api/
│   │   ├── app.py            # FastAPI server (/health, /search, /assess, /playbook/run, /documents, /reports, /telemetry)
│   │   └── ingestion_worker.py # Background PDF parse -> chunk -> Qdrant index worker
│   ├── db/
│   │   ├── models.py         # SQLAlchemy 2.0 ORM models (DocumentRecord, RiskReportRecord, QueryTelemetryRecord)
│   │   ├── repository.py     # DB read/write helpers for documents, reports, and telemetry
│   │   └── session.py        # PostgreSQL engine, URL normalizer, and FastAPI get_db dependency
│   ├── evaluation/
│   │   ├── benchmark.py      # 4-pipeline ACORD benchmark runner (ranx)
│   │   └── contract_nli_eval.py # Phase 4 ContractNLI 3-class & abstention evaluator
│   ├── ingestion/
│   │   ├── schemas.py        # ParsedPage & ClauseChunk Pydantic models
│   │   ├── pdf_parser.py     # PyMuPDF & plain-text parser
│   │   └── chunker.py        # Clause-aware contract chunker
│   ├── playbook/
│   │   ├── rules.yaml        # 7 commercial contract risk rules & per-rule thresholds
│   │   ├── loader.py         # YAML playbook loader & Pydantic validation
│   │   └── router.py         # QueryRouter (playbook/lexical/semantic/balanced weights)
│   ├── reasoning/
│   │   ├── schemas.py        # LLMRiskOutput, QuotedSpan, CitationVerificationResult, QueryTelemetry & RiskAssessment
│   │   ├── abstention.py     # Pre-generation Cross-Encoder abstention gate
│   │   ├── citation_verifier.py # Deterministic Top-5 citation & quoted-span verifier
│   │   └── engine.py         # RiskAssessmentEngine & OpenAICompatibleLLMClient
│   ├── retrieval/
│   │   ├── qdrant_store.py   # Qdrant client (URL or local path) & collection setup
│   │   ├── indexer.py        # Dual-vector (Dense + BM25) batch indexer
│   │   ├── baseline.py       # Dense-only & BM25-only search
│   │   └── hybrid.py         # Pure-Python RRF + ONNX Cross-Encoder reranker
│   └── scripts/
│       ├── fetch_datasets.py # Download CUAD, ContractNLI, and ACORD
│       ├── build_corpus.py   # Build data/processed/cuad_chunks.jsonl
│       ├── index_corpus.py   # Index CUAD chunks into Qdrant
│       └── query_example.py  # Print Top-25 Dense, Top-25 BM25, Top-20 RRF, Top-5 Rerank
├── tests/
│   ├── test_chunker.py
│   ├── test_hybrid.py
│   ├── test_phase4.py
│   ├── test_citation_verifier.py
│   └── test_phase5_persistence.py
├── alembic.ini
├── pyproject.toml
└── requirements.txt
```

---

## ACORD Benchmark Results

Evaluated on the **ACORD test split** (**57 queries**, **3,931 contract clauses**, graded `qrels/test.tsv`) using `ranx`:

| Pipeline | Queries | `ndcg@5` | `ndcg@10` | `recall@5` | `precision@5` | `mrr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_BM25_Only` | 57 | 0.1210 | 0.1192 | 0.0259 | 0.1579 | 0.3225 |
| `2_Dense_Only` | 57 | 0.0910 | 0.1196 | 0.0262 | 0.1579 | 0.3125 |
| `3_Hybrid_RRF` | 57 | 0.1196 | **0.1295** | 0.0285 | 0.1719 | **0.3627** |
| `4_Hybrid_RRF_Rerank` | 57 | **0.1263** | 0.0916* | **0.0317** | **0.1895** | 0.3120 |

> **Key Takeaways:**
> - **Hybrid RRF** outperforms both `BM25_Only` and `Dense_Only` on `ndcg@10` (`0.1295`), `recall@5` (`0.0285`), `precision@5` (`0.1719`), and `mrr` (`0.3627`).
> - **Hybrid RRF + Cross-Encoder Rerank** achieves the highest Top-5 quality across all `@5` metrics: **`ndcg@5 = 0.1263`**, **`recall@5 = 0.0317`** (+21% over baselines), and **`precision@5 = 0.1895`** (+20% over baselines).
> - *\*Note:* The `0.0916` `ndcg@10` row above was recorded with `rerank_k=5` (only 5 results passed to `ranx`). [benchmark.py](src/hybrid_rag/evaluation/benchmark.py) has since been updated to `rerank_k=20` for an apples-to-apples `ndcg@10` comparison—re-run the benchmark command below to refresh [acord_benchmark_results.csv](data/processed/acord_benchmark_results.csv).

---

## Phase 4: ContractNLI Benchmark Results

Evaluated on the **ContractNLI `dev` split** (**100 examples**: 56 `Entailment`, 6 `Contradiction`, 38 `Not Mentioned`) using `BAAI/bge-reranker-base` + `qwen/qwen3.8-27b` (Groq) across four abstention thresholds $\tau$:

| Threshold $\tau$ | Accuracy | Macro F1 | Weighted F1 | Abstention Rate | Abstention Precision | Abstention Recall | Entailment Recall | Entailment Precision | False Positive Rate *(lower = better)* |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`+1.5`** *(Strict)* | 0.65 | 0.5278 | 0.6417 | 55% | 45.5% | **65.8%** | 51.8% | **93.5%** | **7.9%** |
| **`0.0`** *(Neutral)* | 0.71 | 0.6177 | 0.7102 | 43% | 53.5% | 60.5% | 62.5% | 92.1% | 10.5% |
| **`-0.4`** *(Medium-risk default)* | 0.71 | 0.6080 | 0.7093 | 40% | 57.5% | 60.5% | 62.5% | 89.7% | 10.5% |
| **`-1.5`** *(High-risk / Permissive)* | **0.78** | **0.6421** | **0.7844** | 24% | **70.8%** | 44.7% | **78.6%** | 89.8% | 15.8% |

> **Key Takeaways:**
> - **Threshold `-1.5`** achieves the highest overall **Accuracy (`78%`)**, **Macro F1 (`0.6421`)**, **Weighted F1 (`0.7844`)**, and **Entailment Recall (`78.6%`)**, because many paraphrased legal clauses receive Cross-Encoder logits between `-0.4` and `-1.5`.
> - **Threshold `+1.5`** minimizes hallucinations (**`7.9%` False Positive Rate**) and maximizes **Entailment Precision (`93.5%`)**, at the cost of abstaining on `55%` of examples.
> - **Risk-Tiered Playbook Defaults:** `rules.yaml` uses **`-1.5`** for `High`-risk rules (prioritizing recall so critical risks are not missed) and **`-0.4`** for `Medium`-risk rules / global default (prioritizing lower hallucination & LLM cost).

---

## Phase 5: Persistence, Citation Verification & Backend Polish *(Completed)*

All Phase 5 deliverables are implemented and verified:

| Component | Implementation | Key Behavior & Results |
| :--- | :--- | :--- |
| **Post-Generation Citation Verifier** | [citation_verifier.py](src/hybrid_rag/reasoning/citation_verifier.py) | Verifies every `chunk_id`, `QuotedSpan`, and inline quote (`>= 15` chars) against the Top-5 retrieved chunks; normalizes whitespace, smart quotes, and case; strips ungrounded citations/spans and flags unsupported `Entailment`/`Contradiction` verdicts. |
| **PostgreSQL Persistence & Alembic** | [models.py](src/hybrid_rag/db/models.py), [repository.py](src/hybrid_rag/db/repository.py), [0001_phase5_initial.py](alembic/versions/0001_phase5_initial.py) | Persists `documents` (status lifecycle `pending` → `processing` → `indexed` / `failed`), `risk_reports` (full assessment + verification report), and `query_telemetry` (retrieval/LLM/verification/total latencies, reranker scores, token usage). |
| **Async PDF Upload Workflow** | [app.py](src/hybrid_rag/api/app.py), [ingestion_worker.py](src/hybrid_rag/api/ingestion_worker.py) | `POST /documents/upload` returns `202 Accepted` immediately while `BackgroundTasks` runs `parse_pdf` → `chunk_pages` → `index_chunks` into Qdrant; exposes `GET /documents`, `GET /documents/{doc_id}`, `GET /reports`, and `GET /telemetry`. |
| **Automated Test Suite** | [test_citation_verifier.py](tests/test_citation_verifier.py), [test_phase5_persistence.py](tests/test_phase5_persistence.py) | **32 passed** (`uv run pytest -q` across all 5 test modules), covering chunking, RRF math, abstention gating, citation verification, Alembic `upgrade head` / `downgrade base`, and async FastAPI + `httpx.AsyncClient` persistence flows. |

---

## Phase 6: Containerization, Profiling & Failure-Case Analysis *(Completed)*

- **One-Command Docker Stack:** [`Dockerfile`](Dockerfile) + [`docker-compose.yml`](docker-compose.yml) spin up **FastAPI** (with automatic `alembic upgrade head` on boot), **Qdrant**, and **PostgreSQL** with healthchecks and persistent volumes:
  ```powershell
  docker compose up --build
  ```
- **Stage-Level Performance Profiling ([`profile_pipeline.py`](src/hybrid_rag/evaluation/profile_pipeline.py)):** Measured over 14 warm queries (2 full 7-rule playbook passes against `acord_benchmark` + `qwen/qwen3.8-27b`, after an `81.8 s` cold-start ONNX model warmup):

  | Stage | P50 Latency (ms) | P95 Latency (ms) |
  | :--- | :---: | :---: |
  | **Retrieval** *(Dense + BM25 + RRF)* | `571.82` | `705.81` |
  | **Rerank** *(ONNX `BAAI/bge-reranker-base`, Top-20)* | `18,907.51` | `20,156.77` |
  | **LLM** *(`qwen/qwen3.8-27b` strict JSON)* | `17,782.68` | `35,899.49` |
  | **Citation Verification** *(Deterministic Top-5)* | `0.39` | `0.69` |
  | **Total End-to-End** | `34,514.91` | `45,941.55` |

- **Token Cost per Contract Review:** Average **`2,291.6` tokens/query** (`1,732.3` prompt + `559.3` completion) = **`16,041.0` tokens** per 7-rule contract review (`$0.004168` / review at `$0.15` input & `$0.60` output per 1M tokens).
- **Bottlenecks Identified & Fixed:**
  1. **Cross-Encoder CPU Bottleneck (`18,907 ms` → `3,162 ms` P50, `6.0x` faster):** Oversized chunks (up to `5,539` chars) forced ONNX `BAAI/bge-reranker-base` to pad/tokenize long sequences across 20 candidates. Fixed in [`hybrid.py`](src/hybrid_rag/retrieval/hybrid.py) and [`engine.py`](src/hybrid_rag/reasoning/engine.py) by capping Cross-Encoder input to `max_doc_chars=1500` (matching its 512-token window while preserving full chunk text for the LLM & Citation Verifier) and tightening `fusion_k` from `20` to `12`.
  2. **Retrieval & Connection-Pool Overhead (`571.8 ms` → `223.6 ms` P50, `2.56x` faster):** Added `@lru_cache` remote `QdrantClient` connection reuse in [`qdrant_store.py`](src/hybrid_rag/retrieval/qdrant_store.py) and concurrent Dense + BM25 execution (`ThreadPoolExecutor`) for remote Qdrant in [`hybrid.py`](src/hybrid_rag/retrieval/hybrid.py).
  3. **Cold-Start Model Stall (`~81.8 s` on first request):** Added a FastAPI `lifespan` warmup in [`app.py`](src/hybrid_rag/api/app.py) (`WARMUP_ON_STARTUP`) to preload Dense, BM25, and Cross-Encoder ONNX models on server boot.
  4. **LLM Fallback Waste, Concurrency & 429 Rate-Limit Resilience:** Cached unsupported `json_schema` endpoints (`_UNSUPPORTED_JSON_SCHEMA_ENDPOINTS`) and `OpenAICompatibleLLMClient` instances, added thread-local token usage tracking + `RateLimitError` backoff retries, and parallelized `run_playbook` LLM calls (`max_concurrency=2`) in [`engine.py`](src/hybrid_rag/reasoning/engine.py).

  | Stage | Before (P50) | After (P50) | Speedup / Notes |
  | :--- | :---: | :---: | :--- |
  | **Retrieval** *(Dense + BM25 + RRF)* | `571.82 ms` | **`223.62 ms`** | **2.56x faster** |
  | **Rerank** *(ONNX `BAAI/bge-reranker-base`)* | `18,907.51 ms` | **`3,161.75 ms`** | **5.98x faster** |
  | **Citation Verification** | `0.39 ms` | **`0.32 ms`** | Deterministic sub-ms check |
  | **LLM** *(`qwen/qwen3.8-27b`)* | `17,782.68 ms` | `36,330.68 ms`* | *Includes Groq 1,000 OTPM 429 backoff retries without failing |

- **Failure-Case Analysis:** See [`docs/failure_analysis.md`](docs/failure_analysis.md) for 4 concrete failure cases (split multi-page clauses, exact-term misses in dense-only search, borderline `-0.4` vs `-1.5` abstention thresholds, and ungrounded citations) and their mitigations.
- **Live Docker E2E Verification (`tnpsa_1951.pdf`, 27 pages → 38 chunks):**
  - **Async Ingestion (`POST /documents/upload` → `GET /documents/{doc_id}`):** Parsed and indexed 38 chunks into Qdrant in ~11.5 s.
  - **Out-of-Domain Abstention (`POST /playbook/run`):** All 7 commercial risk rules correctly abstained (`"Not Mentioned"`, scores `-5.50` to `-9.57`) with **0 LLM tokens** spent.
  - **Grounded Query (`POST /assess`):** Returned `Entailment` with `citation_verified: true` in **`6,492.59 ms`** (`138.28 ms` retrieval, `4,361.26 ms` rerank, `1,991.22 ms` LLM, `1.24 ms` verification; `3,290` tokens on `qwen/qwen3.8-27b`).
- **Automated Tests:** **35 passed** (`uv run pytest -q`).

---

## Quickstart

### 1. Install Dependencies
```powershell
uv sync
# or
uv pip install -r requirements.txt
```

### 2. Download Datasets (CUAD, ContractNLI, ACORD)
```powershell
.\.venv\Scripts\python.exe -m hybrid_rag.scripts.fetch_datasets
```

### 3. Build & Index the Contract Corpus (CUAD)
```powershell
.\.venv\Scripts\python.exe -m hybrid_rag.scripts.build_corpus --limit 50
.\.venv\Scripts\python.exe -m hybrid_rag.scripts.index_corpus --recreate
```

### 4. Trace a Single Query (Top-25 Dense → Top-25 BM25 → Top-20 RRF → Top-5 Rerank)
```powershell
# Against Qdrant server (http://localhost:6333)
.\.venv\Scripts\python.exe -m hybrid_rag.scripts.query_example --query "What are the governing law and termination notice requirements?"

# Or against local disk Qdrant (no Docker required)
.\.venv\Scripts\python.exe -m hybrid_rag.scripts.query_example --collection acord_benchmark --qdrant-path data/qdrant_local --query "Limitation of liability and indemnification cap"
```

### 5. Run the ACORD 4-Pipeline Benchmark
```powershell
.\.venv\Scripts\python.exe -m hybrid_rag.evaluation.benchmark --qdrant-path data/qdrant_local
```
Outputs the comparison table and saves results to `data/processed/acord_benchmark_results.csv`.

### 6. Run the Phase 4 ContractNLI Evaluation
```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m hybrid_rag.evaluation.contract_nli_eval --split dev --limit 100 --threshold -1.5
```

### 7. Initialize PostgreSQL Schema, Run Tests & Start API Server
```powershell
# Apply Alembic migrations (requires DATABASE_URL in .env)
uv run alembic upgrade head

# Run full unit & integration test suite (32 tests)
uv run pytest -v

# Start FastAPI server (Swagger UI at http://127.0.0.1:8000/docs)
uv run uvicorn hybrid_rag.api.app:app --reload
```
