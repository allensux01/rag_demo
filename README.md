# RAG Framework Research and Legal RAG Demo

This repository contains my follow-up research and hands-on experiment after studying HippoRAG, BGE-M3, Harrier, and several practical RAG framework options.

The goal was not to build a large benchmark. Instead, I wanted to answer a more practical engineering question:

> When would a graph-based RAG framework such as HippoRAG be useful, and when is a simpler Standard RAG pipeline still the better choice?

To make the comparison concrete, I built a small legal retrieval demo using Australian Federal Court cases and compared:

- Standard RAG: BGE-M3 embeddings + FAISS + BM25 hybrid retrieval
- HippoRAG Cloud: gpt-4o-mini + text-embedding-3-large + OpenIE knowledge graph + Personalized PageRank
- LightRAG: a local Graph RAG attempt, retained as a failure/debugging record

## What This Repo Contains

| Path | Purpose |
| --- | --- |
| `RAG_FRAMEWORK_RESEARCH.md` | Main research report covering HippoRAG, BGE-M3, Harrier, Dify, RAGFlow, LlamaIndex, LangChain, and framework selection trade-offs |
| `DEMO_REPORT.md` | Hands-on experiment report with results, pitfalls, and engineering reflections |
| `legal_rag_demo/` | Runnable Python demo for preparing data, running Standard RAG, running HippoRAG Cloud, and comparing results |
| `legal_rag_demo/outputs/` | Saved experiment outputs and comparison JSON files |
| `diagrams/` | Four visual diagrams used to explain the RAG stack, framework taxonomy, and HippoRAG architecture |
| `screenshots/` | Terminal screenshots from the main demo steps |

## Key Takeaways

1. **HippoRAG is conceptually strong for multi-hop retrieval**, especially when information is distributed across a large document graph.

2. **On this small legal dataset, Standard RAG was more practical.** It achieved better retrieval precision and lower latency than HippoRAG Cloud in most queries.

3. **Legal retrieval is keyword-heavy.** Case names, statute references, and legal principles often benefit from sparse retrieval such as BM25, not only dense embeddings or graph traversal.

4. **OpenIE-based graph construction can lose important details.** Compressing legal text into triples introduced information loss and graph noise.

5. **For an MVP knowledge base, I would start simple.** A practical first version would likely use BGE-M3 + LlamaIndex/FAISS/pgvector, then add graph retrieval only when logs show real multi-hop demand.

## Experiment Summary

Dataset:

- 174 Australian Federal Court cases from 2006-2009
- 2,580 chunks for the Standard RAG pipeline
- 30 selected cases for the HippoRAG Cloud graph experiment
- 7 test queries across citation lookup, legal concepts, statute references, and broader semantic retrieval

Architecture:

```text
Australian Federal Court cases
  |
  +-- Standard RAG
  |     BGE-M3 (1024d) + FAISS + BM25
  |
  +-- HippoRAG Cloud
  |     gpt-4o-mini + text-embedding-3-large
  |     OpenIE triples + KG + Personalized PageRank
  |
  +-- LightRAG
        local Graph RAG attempt, kept as failure/debugging record
```

Current results:

| Pipeline | Result | Average latency | Quality signal | Notes |
| --- | --- | ---: | --- | --- |
| Standard RAG | 7/7 queries returned results | ~144 ms | 0.717 average top-3 score | Best practical result on the small corpus |
| HippoRAG Cloud | 7/7 queries returned results | ~1,562 ms | 0.7 average relevance hits | Worked, but showed limited advantage on 30 cases |
| LightRAG | Failed attempt retained | N/A | N/A | Embedding dimension mismatch caused empty results |

Important caveat: this experiment is not a definitive evaluation of HippoRAG. The corpus is small, the queries are synthetic, and HippoRAG is designed for larger-scale multi-hop retrieval. The result is still useful because it shows the operational trade-offs a small team would face when choosing a RAG stack.

## How To Run

### Requirements

- Python 3.10
- OpenAI API key for the HippoRAG Cloud path
- Ollama for the local LightRAG attempt
- Apple Silicon / 16GB RAM was used for the recorded run

### Setup

```bash
cd legal_rag_demo
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run The Pipeline

```bash
# 1. Download and prepare the legal case dataset
python 02_prepare_data.py

# 2. Run Standard RAG
python 03_standard_rag.py

# 3. Run HippoRAG Cloud
export OPENAI_API_KEY="sk-..."
python 04_hipporag_cloud.py

# 4. Compare the outputs
python 05_run_comparison.py
```

Generated outputs are saved under `legal_rag_demo/outputs/`.

## Demo Files

| Script | Description |
| --- | --- |
| `02_prepare_data.py` | Downloads/parses legal cases, filters cases, chunks text, and prepares citation data |
| `03_standard_rag.py` | Builds a Standard RAG retriever using BGE-M3, FAISS, and BM25 |
| `04_hipporag_cloud.py` | Runs HippoRAG with cloud LLM/embedding models |
| `04_graph_rag.py` | LightRAG attempt kept as a debugging record |
| `05_run_comparison.py` | Compares Standard RAG and Graph RAG outputs |

## Demo Screenshots

### 1. Data Preparation - XML parsing, case filtering, and chunking

![Data preparation](screenshots/02_prepare-data.png)

### 2. Standard RAG - BGE-M3 + FAISS + BM25 hybrid retrieval

![Standard RAG](screenshots/03_standard-rag.png)

### 3. HippoRAG Cloud - OpenIE graph construction and retrieval

![HippoRAG Cloud](screenshots/04_hippo-rag.png)

### 4. Comparison - latency and retrieval quality summary

![RAG comparison](screenshots/05_run-comparison.png)

## Diagrams

The `diagrams/` folder contains four diagrams used to explain the project:

1. `01_LLM_RAG_Flow.png` - pure LLM vs LLM + RAG flow
2. `02_RAG_6Layer_Stack.png` - six-layer RAG stack and where HippoRAG/BGE-M3/Harrier fit
3. `03_RAG_Taxonomy.png` - RAG framework taxonomy and selection guidance
4. `04_HippoRAG_Deep_Dive.png` - HippoRAG architecture and legal retrieval example

## Debugging Notes

The demo intentionally keeps failed or imperfect paths because they were useful for understanding production trade-offs:

- HippoRAG 2.0.0a3 needed `multiprocessing.set_start_method("fork", force=True)` on macOS before importing HippoRAG.
- Local `qwen2.5:3b` could not reliably drive HippoRAG OpenIE; it produced unstable triples and failed during indexing.
- LightRAG encountered an embedding dimension mismatch (`768d` vs `1024d`) and returned empty results.
- Paper benchmark scores did not directly map to usability in this small, local, MVP-like setup.

## Practical Recommendation

For a startup knowledge-base MVP, I would start with:

```text
BGE-M3 + LlamaIndex or FAISS/pgvector + BM25 + optional reranking
```

I would consider graph-based RAG only after observing real user queries that require multi-hop reasoning across many documents. In that case, I would likely use Graph RAG as a second-stage retrieval engine rather than replacing Standard RAG entirely.
