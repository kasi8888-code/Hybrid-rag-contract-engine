# Faithfulness-First Adaptive Hybrid RAG

A production-oriented **Hybrid Retrieval-Augmented Generation (RAG)** pipeline for commercial contract review, combining **Dense semantic search**, **Sparse BM25 lexical search**, **Reciprocal Rank Fusion (RRF)**, and **ONNX Cross-Encoder reranking** over **Qdrant**, with automated **IR benchmarking on ACORD** via `ranx`.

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
   - **Reciprocal Rank Fusion (RRF):** Merges Top-25 Dense + Top-25 BM25 results in pure Python using $\text{score}(d) = \sum \frac{1}{60 + \text{rank}(d)}$ into Top-20 candidates.
   - **Cross-Encoder Reranker:** Scores `(query, chunk_text)` pairs using FastEmbed ONNX `BAAI/bge-reranker-base` (or `Xenova/ms-marco-MiniLM-L-6-v2`) to surface the Top-5 most relevant clauses.
   - **Automated Evaluation:** Benchmarks 4 pipelines against the ACORD test split (`qrels/test.tsv`) using `ranx`.

---

## Project Structure

```text
hybrid rag/
├── data/
│   ├── raw/                  # Cached CUAD, ContractNLI, and ACORD datasets
│   └── processed/            # cuad_chunks.jsonl and acord_benchmark_results.csv
├── src/hybrid_rag/
│   ├── api/app.py            # FastAPI server (/health, /search)
│   ├── evaluation/
│   │   └── benchmark.py      # 4-pipeline ACORD benchmark runner (ranx)
│   ├── ingestion/
│   │   ├── schemas.py        # ParsedPage & ClauseChunk Pydantic models
│   │   ├── pdf_parser.py     # PyMuPDF & plain-text parser
│   │   └── chunker.py        # Clause-aware contract chunker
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
│   └── test_hybrid.py
├── pyproject.toml
└── requirements.txt
```

---

## ACORD Benchmark Results

Evaluated on the **ACORD test split** (**57 queries**, **3,931 contract clauses**, graded `qrels/test.tsv`) using `ranx`:

| Pipeline | Queries | `ndcg@5` | `ndcg@10` | `recall@5` | `precision@5` | `mrr` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_BM25_Only` | 57 | 0.1185 | 0.1181 | 0.0259 | 0.1579 | 0.3134 |
| `2_Dense_Only` | 57 | 0.0915 | 0.1202 | 0.0262 | 0.1579 | 0.3187 |
| `3_Hybrid_RRF` | 57 | 0.1197 | 0.1313 | 0.0291 | 0.1754 | **0.3689** |
| `4_Hybrid_RRF_Rerank` | 57 | **0.1242** | **0.1403** | **0.0310** | **0.1860** | 0.3416 |

> **Key Takeaways:**
> - **Hybrid RRF** outperforms both `BM25_Only` and `Dense_Only` across every metric (`ndcg@5`, `ndcg@10`, `recall@5`, `precision@5`, and `mrr`).
> - **Hybrid RRF + Cross-Encoder Rerank** achieves the highest overall ranking quality: **`ndcg@5 = 0.1242`**, **`ndcg@10 = 0.1403`** (+18.8% over BM25, +16.7% over Dense), **`recall@5 = 0.0310`** (+19.7% over BM25), and **`precision@5 = 0.1860`** (+17.8% over baselines).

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

### 6. Run Unit Tests & API Server
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\uvicorn.exe hybrid_rag.api.app:app --reload
```
