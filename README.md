---
title: Agentic RAG (Agentic DP + AIMA + MCP)
author: Oleksii Obolonskyi
sdk: streamlit
app_file: app.py
---

# Agentic RAG: Knowledge Retrieval & Offline Evaluation System

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/16bitSega/Agentic_RAG)
[![CI](https://github.com/16bitSega/RAG_project/actions/workflows/ci.yml/badge.svg)](https://github.com/16bitSega/RAG_project/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

An end-to-end Retrieval-Augmented Generation (RAG) system combining dual FAISS vector indexes, SentenceTransformers embeddings, token-aware context budgeting, dual LLM backends (Hugging Face Router and local Ollama), automated offline retrieval evaluation, and CI quality gates.

**Live Interactive Preview (no local install required):** [huggingface.co/spaces/16bitSega/Agentic_RAG](https://huggingface.co/spaces/16bitSega/Agentic_RAG)

---

## Architecture

```mermaid
flowchart LR
    A["Sources: PDFs, MCP Spec Markdowns, Web Articles"] --> B["Ingestion & Normalization (scripts/)"]
    B --> C["Merged Chunks JSONL + SHA-256 Manifests"]
    C --> D["Dual FAISS Vector Indexes (Books/MCP + Articles) + Persistent Disk Cache"]
    Q["User Query"] --> E["SentenceTransformers Embeddings + Per-Doc Diversity Cap"]
    D --> E
    E --> F["Token-Aware Context Packer (max_context_tokens)"]
    F --> G["Dual LLM Backend: HF Router (OpenAI Client) or Local Ollama"]
    G --> H["Cited Answer + GitHub Support Ticket Fallback"]
    C --> I["Offline Retrieval Eval Harness (evals/retrieval_eval.py) + CI Gate"]
```

---

## Key Engineering & AI QA Highlights

- **Dual-Store Vector Retrieval (`app.py`):** Indexes long-form technical books/MCP specification markdowns separately from web articles using normalized `SentenceTransformers` embeddings (`all-MiniLM-L6-v2` with automatic fallback to `paraphrase-MiniLM-L3-v2` and exponential retry backoff on Hub outages).
- **Persistent FAISS Caching with Manifest Fingerprinting:** Persists compiled FAISS indexes across restarts (local `data/cache/` or `/data/rag_cache` on Hugging Face Spaces) and rebuilds automatically only when chunk or manifest fingerprints change.
- **Token-Aware Context Packing & Source Grounding:** Enforces configurable context budgets (`RAG_MAX_CONTEXT_TOKENS`), per-document diversity caps (`per_doc_cap=3`), overlap filtering, inline source citations (`[B#]` / `[A#]`), and an explicit "not found" fallback with integrated GitHub Issue escalation.
- **Dual LLM Backend Support:** Runs against cloud models via the OpenAI-compatible Hugging Face Router (`Qwen2.5-7B-Instruct`, `Mistral-7B`, `Gemma-2-9B`) or 100% locally via Ollama (`llama3.2:1b` or any local tag).
- **Automated Offline Retrieval Evaluation (`evals/retrieval_eval.py`):** Reproducible benchmark suite over 12 grounded Model Context Protocol (MCP 2025-11-25) queries (`evals/golden_queries.jsonl`), tracking Hit@K, Recall@K, MRR, and p50/p95 retrieval latency with a configurable CI quality gate (`--min-hit-rate`).
- **Automated Unit Testing & CI (`.github/workflows/ci.yml`):** Self-contained Arrange-Act-Assert `unittest`/`pytest` suite (`tests/test_rag_pipeline.py`) covering text normalization, overlap chunking, schema validation, manifest deduplication, and retrieval evaluation metrics.

---

## Verified Offline Retrieval Benchmark (MCP Corpus)

Reproducible locally or in CI via `make eval` (`python3 evals/retrieval_eval.py`) against the curated `mcp/` specification corpus and 12 golden queries in `evals/golden_queries.jsonl`:

| Setting | Queries | Hit@K | Mean Recall@K | MRR | p50 Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top-K = 3 (CI Gate >= 85%)** | 12 | **100.00%** | **100.00%** | **0.9028** | 0.07 ms | 0.17 ms |
| **Top-K = 1 (Strict Rank-1)** | 12 | **83.33%** | **75.00%** | **0.8333** | 0.07 ms | 0.14 ms |

---

## Quick Start

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

### 2. Run Automated Tests & Retrieval Evaluation Gate

```bash
make test
make eval
```

### 3. Configure an LLM Backend

See `env.example` for all supported variables.

**Option A - Hugging Face Router (Cloud):**
```bash
export RAG_LLM_BACKEND=hf-router
export HF_TOKEN=hf_your_token_here
export RAG_HF_MODEL=Qwen/Qwen2.5-7B-Instruct-1M:featherless-ai
```

**Option B - Local Ollama (Offline):**
```bash
ollama pull llama3.2:1b
export RAG_LLM_BACKEND=ollama
export RAG_OLLAMA_URL=http://localhost:11434
export RAG_OLLAMA_MODEL=llama3.2:1b
```

### 4. Build Dataset & Launch Streamlit UI

```bash
# Drop PDFs into data/raw_pdfs/ (matching sources.json) and/or update sources_articles.json
make rebuild
make run
```

Open `http://localhost:8501`. On first launch, FAISS indexes are built and cached under `data/cache/`.

---

## Repository Layout

```text
RAG_project/
├── app.py                        # Streamlit UI, FAISS persistence, token budgeting, dual LLM router
├── build_kb.py                   # CLI wrapper invoking the deterministic rebuild pipeline
├── evals/
│   ├── golden_queries.jsonl      # 12 grounded MCP specification benchmark queries
│   └── retrieval_eval.py         # Offline BM25 baseline evaluator (Hit@K, Recall@K, MRR, CI gate)
├── tests/
│   └── test_rag_pipeline.py      # Isolated Arrange-Act-Assert unit tests for ingestion & evals
├── scripts/
│   ├── normalize_all.py          # PDF & MCP markdown extraction, cleaning, overlap chunking
│   ├── ingest_articles.py        # Web article readability extraction & chunking
│   ├── merge_chunks.py           # Schema-validated JSONL & manifest merger with duplicate guard
│   ├── refresh_mcp.sh            # Fetches latest MCP llms-full.txt snapshot
│   ├── split_mcp.py              # Splits MCP snapshot into topic markdown files
│   └── rebuild_all.sh            # End-to-end dataset rebuild script
├── mcp/                          # Curated MCP 2025-11-25 specification markdown corpus
├── docs/BUILD.md                 # Deterministic dataset rebuild guide
├── .github/workflows/ci.yml      # GitHub Actions CI (compile check, pytest, eval gate)
├── Makefile                      # install, rebuild, clean-index, test, eval, run
├── env.example                   # Environment variable template (no committed secrets)
└── requirements.txt              # Runtime and ingestion dependencies
```

---

## Author & License

Built and maintained by **Oleksii Obolonskyi** ([LinkedIn](https://www.linkedin.com/in/qa-ai/) | [GitHub](https://github.com/16bitSega)).  
Licensed under the Apache License 2.0. See [LICENSE](LICENSE).
