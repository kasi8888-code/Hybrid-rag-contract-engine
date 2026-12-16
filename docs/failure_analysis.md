# Failure-Case Analysis & Engineering Mitigations

This document details **4 concrete failure cases** observed during development and evaluation of the Faithfulness-First Hybrid RAG pipeline across **ACORD**, **CUAD**, and **ContractNLI**, along with the engineering mitigations implemented in the codebase.

---

## 1. Broken Multi-Page Tables & Split Numbered Clauses

- **Failure Mode:** Commercial contracts frequently span page breaks inside pricing schedules, SLA tables, or multi-paragraph limitation-of-liability clauses. Naive fixed-size or page-by-page chunking severs a clause header (e.g., `Section 8. Limitation of Liability`) or a dollar cap from its qualifying exceptions on the next page.
- **Impact:** Retrieval surfaces either the heading without the cap or the cap without its scope, causing the LLM to misclassify risk or abstain.
- **Engineering Mitigation:**
  - **Clause-Aware Section Buffering ([`chunker.py`](../src/hybrid_rag/ingestion/chunker.py)):** `detect_heading()` recognizes Markdown headings, `ARTICLE`/`SECTION`/`EXHIBIT`/`SCHEDULE` headers, numbered clauses (`8.1 ...`), and ALL-CAPS headings across consecutive `ParsedPage` objects, buffering text per logical section rather than hard-splitting at page boundaries.
  - **Boundary-Aware Overlap Fallback:** When a single section exceeds `max_chars` (`1800`), `_split_with_overlap()` prefers paragraph breaks (`\n\n`) and word boundaries with configurable `overlap_chars` so cross-boundary context is preserved in adjacent chunks.

---

## 2. Cross-Referenced Definitions & Exact Legal Terms Missed by Dense Search

- **Failure Mode:** Legal queries rely on both conceptual phrasing (*"can one party walk away without cause?"*) and exact contractual terms (*"non-renewal"*, *"30 days prior"*, *"work made for hire"*, *"hold harmless"*). On the ACORD test split (57 queries, 3,931 clauses), Dense-only search (`BAAI/bge-small-en-v1.5`) scored **`ndcg@5 = 0.0910`**, underperforming BM25-only (`0.1210`) because dense embeddings smooth over exact statutory/defined terms.
- **Impact:** Relevant clauses with exact terminology drop out of Top-5 when relying on semantic similarity alone.
- **Engineering Mitigation:**
  - **Dual-Vector Indexing & Pure-Python RRF ([`qdrant_store.py`](../src/hybrid_rag/retrieval/qdrant_store.py), [`hybrid.py`](../src/hybrid_rag/retrieval/hybrid.py)):** Indexes both `dense` (384-dim cosine) and `bm25` (`Qdrant/bm25` with IDF modifier), fusing Top-25 Dense + Top-25 BM25 via weighted Reciprocal Rank Fusion (`k = 60`) into Top-20 candidates, then reranking with ONNX `BAAI/bge-reranker-base`.
  - **Playbook-Driven Query Routing ([`router.py`](../src/hybrid_rag/playbook/router.py), [`rules.yaml`](../src/hybrid_rag/playbook/rules.yaml)):** Assigns per-rule `dense_weight` / `bm25_weight` ratios (e.g., `0.35 / 0.65` for lexical-heavy `auto_renewal_trap` vs. `0.65 / 0.35` for semantic-heavy `ip_assignment`). On ACORD, Hybrid RRF + Cross-Encoder Rerank achieved the highest `@5` metrics: **`ndcg@5 = 0.1263`**, **`recall@5 = 0.0317`** (+21% over baselines), and **`precision@5 = 0.1895`** (+20% over baselines).

---

## 3. Borderline Cross-Encoder Abstention Thresholds (`-0.4` vs. `-1.5`)

- **Failure Mode:** In ContractNLI `dev` evaluation ([`contract_nli_eval_results.csv`](../data/processed/contract_nli_eval_results.csv)), paraphrased `Entailment` clauses frequently receive Cross-Encoder logits between `-0.4` and `-1.5`—for example, `dev_9` (`top_rerank_score = -1.056`) and `dev_26` (`top_rerank_score = -1.389`) were both `Entailment` examples abstained under $\tau = -0.4$. Conversely, using a permissive threshold (`-1.5`) globally raises the False Positive Rate to **`15.8%`**, whereas a strict threshold (`+1.5`) drops `Entailment` Recall to **`51.8%`**.
- **Impact:** A single global threshold forces an undesirable trade-off between missing critical contract risks (false negatives) and hallucinating on weak evidence (false positives).
- **Engineering Mitigation:**
  - **Risk-Tiered Abstention Gating ([`rules.yaml`](../src/hybrid_rag/playbook/rules.yaml), [`abstention.py`](../src/hybrid_rag/reasoning/abstention.py)):**
    - **`High`-risk rules** (`uncapped_liability`, `unilateral_termination`, `broad_indemnification`, `ip_assignment`) use **`-1.5`** (achieving **`78.6%` Entailment Recall** and **`78%` accuracy** on ContractNLI `dev`) so critical risks are not silently skipped.
    - **`Medium`-risk rules** (`auto_renewal_trap`, `non_compete_exclusivity`, `data_breach_notice`) use **`-0.4`** (reducing False Positive Rate to **`10.5%`** while short-circuiting **`40%`** of weak queries before the LLM, saving latency and token cost).

---

## 4. Ungrounded Citations, Hallucinated `chunk_id`s & Misattributed Quotes

- **Failure Mode:** Even with strict JSON schema prompts, LLMs can cite a `chunk_id` outside the retrieved Top-5, attribute a verbatim quote to the wrong chunk, or paraphrase a clause inside `cited_spans` while claiming it is a verbatim quote.
- **Impact:** Legal reviewers cannot trust or audit the explanation if cited spans do not actually appear in the referenced contract clause.
- **Engineering Mitigation:**
  - **Deterministic Post-Generation Citation Verifier ([`citation_verifier.py`](../src/hybrid_rag/reasoning/citation_verifier.py)):** Every `RiskAssessment` passes through `verify_citations()`, which normalizes whitespace, smart quotes, and case, then verifies every `cited_chunk_id`, `QuotedSpan`, and inline quote (`>= 15` chars) against the Top-5 retrieved chunks.
  - **Automatic Stripping & Flagging:** Ungrounded IDs and spans are stripped from the final `RiskAssessment`, and unsupported `Entailment`/`Contradiction` verdicts are flagged with `citation_verified = False` and persisted in PostgreSQL (`risk_reports.citation_verification`) for auditability.
