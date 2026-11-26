---
title: VietLegal RAG
sdk: streamlit
app_file: web_app.py
pinned: false
---

# VietLegal v2.0 — Temporal Agentic GraphRAG Platform

**VietLegal v2.0** is a production-oriented Vietnamese legal research & compliance platform covering **17,240+ codified articles** across **1,201 Laws, Decrees, and Circulars** (Finance, Banking, Insurance, Enterprise, Investment, Tax, Accounting, Commerce & Labor), layered with an **Amendment & Temporal Overlay** for 2025–2026 statutory updates (`76/2025/QH15`, `143/2025/QH15`, `168/2025/NĐ-CP`).

- **Live Demo (HF Spaces):** https://huggingface.co/spaces/jasongyn/viet-legal-rag
- **Published Models & Datasets (Hugging Face Hub):**
  - Embedding (Matryoshka 1024/512/256d): [`jasongyn/vietlegal-embed-mrl-v2`](https://huggingface.co/jasongyn/vietlegal-embed-mrl-v2)
  - Local Cross-Encoder Reranker: [`jasongyn/vietlegal-reranker-v2`](https://huggingface.co/jasongyn/vietlegal-reranker-v2)
  - 8-Topic Codified Corpus & Graph Edges: [`jasongyn/vietlegal-graphrag-corpus`](https://huggingface.co/jasongyn/vietlegal-graphrag-corpus)
  - Leakage-Free Hard-Negative Training & Held-Out Eval Set: [`jasongyn/vietlegal-hard-negatives`](https://huggingface.co/jasongyn/vietlegal-hard-negatives)

> Technical AI Engineering project — not formal legal advice.

---

## System Architecture

```mermaid
flowchart TD
    U["User Query + Chat History + Time-Travel (as_of_date)"] --> R["1. Contextualizer & Temporal Router (Groq)"]
    R -->|out_of_scope| OOS["Fast Abstention (< 2s)"]
    R -->|sub-queries| RET

    subgraph RETRIEVAL["2. Temporal Hybrid + Graph Retrieval"]
        direction TB
        RET["Qdrant Unified Hybrid\n(MRL-512d INT8 Dense + Sparse IDF)"] --> DEDUP["Canonical Dedup & Multi-Query\nRound-Robin Pool"]
        DEDUP --> RR["Hardware-Aware Reranker\n(Fine-tuned Cross-Encoder / Cohere / RRF)"]
        RR --> GRAPH["1-Hop Temporal LegalGraph\n(AMENDS · REPEALS · CITES · RELATED_TO)"]
    end

    GRAPH --> CRAG["3. CRAG Evidence Grader\n(Facet-Aware Fast-Path)"]
    CRAG -->|missing facet| RET
    CRAG -->|sufficient| GEN

    subgraph GENVER["4. Grounded Generation & Verification"]
        direction TB
        GEN["IRAC Legal Synthesizer\n(Gemini + 10s Failover Watchdog Chain)"] --> VER["Deterministic Citation &\nTemporal Validity Verifier"]
    end

    VER -->|ungrounded / stale| GEN
    VER -->|passed| OUT["Grounded Answer + Amendment Diff + Graph Trace"]
```

## Key Architectural Highlights (v2.0)

1. **Temporal & Amendment-Aware Legal Property Graph (`src/legal_graph.py`, `src/ingest.py`):**
   - Parses amending statutes (`76/2025/QH15`, `03/2022/QH15`) into typed `AMENDS`, `REPEALS`, `SUPPLEMENTS`, and `REPLACES_TERM` patches linked to target articles with `effective_date`.
   - **Consolidated Article Assembler** supports **Time-Travel (`as_of_date`)** queries: querying *Điều 26 Luật Doanh nghiệp 2020* as of 2025 automatically surfaces the repeal of Clauses 3 & 4 under `76/2025/QH15`, whereas querying as of `2024-12-31` returns the pre-amendment active text.
   - Combines **2,343 official MoJ `RELATED_TO` graph edges** (Bộ Pháp Điển) + **600 local `CITES`/`AMENDS`/`REPEALS` edges** (`18,568` nodes, `2,943` edges).
   - **Canonical Deduplication & Query-Aware Graph Expansion (`src/retriever.py`):** Maps 298 Pháp Điển duplicates to their amendment-aware canonical nodes, preserves round-robin facet balance on multi-part queries, and filters zero-overlap `CITES` noise during 1-hop expansion.

2. **Qdrant Unified Hybrid Search + Domain Fine-Tuned Retrieval (`src/qdrant_store.py`, `src/local_reranker.py`):**
   - Single-engine **Qdrant Local/Cloud** collection (**21,225 points**) storing **512d Matryoshka INT8 Dense Vectors** + **Native IDF Sparse Lexical Vectors** with RRF fusion and payload temporal/topic filtering (**8× vector memory reduction** vs. 1024d FP32).
   - Hardware-aware reranker (`auto`): uses fine-tuned local **`jasongyn/vietlegal-reranker-v2`** on GPU (**42.18 ms/query** top-20), optional Cohere API or pre-exported ONNX on CPU, or fine-tuned MRL-512d Hybrid RRF pass-through.

3. **Stateful LangGraph CRAG + Deterministic Citation & Temporal Verifier (`src/agent.py`, `src/verifier.py`):**
   - Multi-turn `Contextualizer & Temporal Router` → `Hybrid+Graph Retriever` → `CRAG Evidence Sufficiency Grader` (facet-aware fast-path + corrective query-rewrite loop) → `IRAC Legal Synthesizer` (Gemini/vLLM with automatic multi-model fallback chain and tight retry/timeout budgets) → `Deterministic Citation & Temporal Verifier` (detects ungrounded article citations, supports Pháp Điển codified IDs like `Điều 20.2.LQ.98`, and prevents repealed-clause blindness).

4. **Production Interfaces & Observability:**
   - **FastAPI Backend (`src/api.py`)**: REST + SSE streaming (`/v1/query`, `/v1/query/stream`, `/v1/article/{id}`, `/v1/graph/{id}`).
   - **FastMCP Server (`src/mcp_server.py`)**: Exposes `search_vietnamese_law`, `get_article_with_amendments`, and `traverse_legal_graph` over Model Context Protocol.
   - **Streamlit Interactive UI (`web_app.py`)**: Multi-turn chat, Time-Travel date selector, **Amendment Diff View**, **Legal Graph Neighbor Inspector**, **LangGraph Trace**, and optional **Langfuse** tracing.

---

## Leakage-Free Retrieval Ablation Study

Evaluated on **300 unseen held-out queries** (disjoint by `subject_id` from training) across the full **17,240-article** Finance/Banking/Enterprise/Tax/Labor corpus (`data/eval/ablation_results.json`), fine-tuned on NVIDIA RTX PRO 6000 Blackwell (96GB BF16):

| Configuration | Dim | Recall@5 | Recall@10 | MRR@10 | NDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25 only | Sparse | 0.7500 | 0.8400 | 0.6291 | 0.6799 |
| `Qwen/Qwen3-Embedding-0.6B` (Zero-shot Dense) | 1024d | 0.8267 | 0.8600 | 0.7177 | 0.7528 |
| `AITeamVN/Vietnamese_Embedding` (Zero-shot Dense) | 1024d | 0.8333 | 0.8733 | 0.7431 | 0.7750 |
| `AITeamVN/Vietnamese_Embedding` + BM25 (Hybrid RRF) | 1024d | 0.8467 | 0.8933 | 0.7386 | 0.7763 |
| **Fine-tuned `vietlegal-embed-mrl-v2` (MRL 512d Dense)** | **512d** | 0.8500 | 0.8867 | 0.7751 | 0.8022 |
| **Fine-tuned `vietlegal-embed-mrl-v2` (1024d Hybrid RRF)** | 1024d | 0.8500 | 0.9200 | 0.7536 | 0.7935 |
| **MRL-512d Hybrid + Zero-shot `bge-reranker-v2-m3`** | 512d | 0.8767 | 0.9033 | 0.7905 | 0.8183 |
| **MRL-512d Hybrid + Fine-tuned `vietlegal-reranker-v2`** | **512d** | **0.8967** | **0.9233** | **0.8180** | **0.8437** |

**Key Takeaways:**
- **+7.94 MRR@10 / +6.74 NDCG@10 / +5.00 Recall@5** over the zero-shot Hybrid RRF baseline (**+18.89 MRR@10 / +16.38 NDCG@10** over BM25).
- **Matryoshka 512d** alone beats the 1024d zero-shot dense baseline by **+2.72 NDCG@10** while halving vector dimensionality.
- **19/19 unit & integration tests** pass covering Amendment Parsing, Time-Travel consolidation, PhapDien canonical deduplication, query-aware graph expansion, multi-part facet coverage, and Deterministic Citation/Temporal Verification.

---

## Repository Structure

```text
vietlegal-agentic-rag-platform/
├── src/
│   ├── agent.py            # LangGraph CRAG StateGraph, Router, Synthesizer (fallback chain), Verifier node
│   ├── retriever.py        # Hybrid Qdrant + Canonical Dedup + Multi-Query Balancing + 1-Hop Graph Expansion
│   ├── legal_graph.py      # Temporal & Amendment-Aware Property Graph + Time-Travel Consolidator
│   ├── qdrant_store.py     # Qdrant Unified Dense (MRL INT8) + Sparse IDF Hybrid Store
│   ├── local_reranker.py   # Hardware-aware Cross-Encoder Reranker (Torch GPU / Cohere / ONNX / RRF)
│   ├── verifier.py         # Deterministic Citation Grounding & Temporal Validity Verifier
│   ├── ingest.py           # Hierarchical Legal & Amendment Clause Parser
│   ├── index_builder.py    # End-to-end Qdrant + LegalGraph index builder
│   ├── api.py              # FastAPI REST & SSE Streaming server
│   ├── mcp_server.py       # FastMCP Model Context Protocol server
│   └── config.py           # Environment-driven configuration
├── tests/                  # 19 unit & integration tests (graph, temporal retrieval, verifier)
├── data/eval/              # Ablation results & temporal amendment trap test suite
├── scripts/                # Retrieval evaluation & Hugging Face Space deployment
├── web_app.py              # Streamlit v2.0 Interactive UI
└── requirements.txt
```

---

## Quickstart

```bash
cp .env.example .env  # Fill GROQ_API_KEY and GOOGLE_GENERATOR_API_KEY
pip install -r requirements.txt

# 1. Build Qdrant Hybrid Index + LegalPropertyGraph (local + optional 17.2K PhapDien corpus)
python -m src.index_builder --rebuild --include-phapdien

# 2. Run Streamlit Interactive UI
streamlit run web_app.py

# 3. Run FastAPI Backend (REST + SSE)
uvicorn src.api:app --host 0.0.0.0 --port 8000

# 4. Run FastMCP Server
python -m src.mcp_server

# 5. Run Unit & Temporal Verification Tests
python -m unittest discover -s tests -v
```
