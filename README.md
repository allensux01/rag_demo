# RAG Framework Research — HippoRAG / BGE-M3 / Harrier

This project is a RAG framework survey with hands-on experience. The core goal is not to produce a "polished benchmark," but to use a reproducible small experiment to explain: HippoRAG and similar Graph RAG approaches score high on paper metrics, but on small corpora, MVP scenarios, and macOS local dev environments, they are not necessarily more practical than Standard RAG.

## Project Contents

| File | Description |
|------|------|
| `RAG_FRAMEWORK_RESEARCH.md` | Main report, covering HippoRAG, RAG framework comparison, BGE-M3/Harrier, and recommendations |
| `DEMO_REPORT.md` | Hands-on experiment report, documenting successes, failures, and engineering judgments |
| `legal_rag_demo/` | Australian Federal Court case RAG comparison demo |

## Key Conclusions

- HippoRAG's innovation is knowledge graph + Personalized PageRank, enabling single-step multi-hop retrieval.
- In a 30-legal-case small-corpus experiment, Standard RAG outperformed HippoRAG Cloud in both retrieval quality and latency.
- BGE-M3 is a mature, Chinese-friendly, and engineering-reliable embedding model; Harrier scores higher on benchmarks but its 27B parameters are impractical for local and MVP scenarios.
- For startup MVPs, we recommend `BGE-M3 + LlamaIndex + pgvector` or directly using Dify/RAGFlow for fast delivery.

## Quick Start

### Requirements

- Python 3.10
- Ollama, used for local Standard RAG / LightRAG pipeline
- OpenAI API key, required for HippoRAG Cloud pipeline
- Apple Silicon / 16GB RAM verified to run Standard RAG

### Install Dependencies

```bash
cd legal_rag_demo
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run Pipeline

```bash
python 02_prepare_data.py
python 03_standard_rag.py

# HippoRAG Cloud requires OpenAI API key
export OPENAI_API_KEY='sk-...'
python 04_hipporag_cloud.py

python 05_run_comparison.py
```

## Demo Architecture

```text
174 Australian Federal Court cases (2006-2009)
  ├── Standard RAG
  │   └── BGE-M3 (1024d) + FAISS + BM25, avg latency 144ms, quality 0.717
  ├── LightRAG
  │   └── Ollama + nomic-embed-text, local Graph RAG attempt — failed (dimension mismatch)
  └── HippoRAG Cloud
      └── gpt-4o-mini + text-embedding-3-large + KG/PPR, avg latency 1562ms (~11x Std)
```

## Current Results

| Pipeline | Result | Avg Latency | Quality | Notes |
|------|------|----------|------|------|
| Standard RAG | 7/7 | ~144ms | 0.717 | Best performance on small corpus, hybrid retrieval Dense+Sparse |
| HippoRAG Cloud | 7/7 | ~1562ms | 0.7 relevance hits | ~11x slower than Standard RAG; limited advantage on 30 cases |
| LightRAG | Failure record retained | N/A | N/A | Embedding dimension mismatch caused empty results |

## Demo Screenshots

### 1. Data Preparation — XML parsing, case filtering, text chunking

![02_prepare-data](screenshots/02_prepare-data.png)

### 2. Standard RAG — BGE-M3 + FAISS + BM25 hybrid retrieval, 7 queries

![03_standard-rag](screenshots/03_standard-rag.png)

### 3. HippoRAG Cloud — OpenIE KG construction + PPR graph retrieval

![04_hippo-rag](screenshots/04_hippo-rag.png)

### 4. Run Comparison — side-by-side latency & quality head-to-head

![05_run-comparison](screenshots/05_run-comparison.png)

## Known Pitfalls

1. HippoRAG 2.0.0a3 on macOS requires calling `multiprocessing.set_start_method('fork')` first.
2. Local `qwen2.5:3b` cannot reliably drive HippoRAG OpenIE; a GPT-4-level LLM is required.
3. LightRAG v1.5.2 encountered a `768d` vs `1024d` embedding dimension mismatch; the failed result was kept as an engineering record.
4. Paper benchmark scores do not directly translate to production usability, especially for small-data, low-cost, fast-delivery scenarios.
