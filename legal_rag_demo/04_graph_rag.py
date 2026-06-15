"""Graph RAG: LightRAG (Ollama qwen2.5:3b + nomic-embed-text) on 30 Australian Federal Court cases."""
import json, time, asyncio, os, sys
from pathlib import Path

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "outputs"
LIGHTRAG_DIR = BASE_DIR / "outputs" / "lightrag_data"

os.makedirs(LIGHTRAG_DIR, exist_ok=True)

# 1. Load data
with open(OUTPUT_DIR / "selected_cases.json") as f:
    cases = json.load(f)
with open(OUTPUT_DIR / "citation_graph.json") as f:
    cit_graph = json.load(f)

case_connectivity = {}
for c in cases:
    name = c['name']
    score = len(c.get('citations', [])) + len(cit_graph.get(name, []))
    case_connectivity[c['id']] = score
cases_sorted = sorted(cases, key=lambda c: case_connectivity.get(c['id'], 0), reverse=True)
demo_cases = cases_sorted[:30]

docs = []
for c in demo_cases:
    header = f"Case: {c['name']}\nDate: {c['date']}\n"
    if c['catchwords']:
        header += f"Legal Topics: {c['catchwords']}\n"
    docs.append(header + c['text'][:3000])

print(f"📂 Loaded {len(docs)} highly-connected legal cases")
print(f"   Avg citations per case: {sum(c['citation_count'] for c in demo_cases)/len(demo_cases):.1f}")

# 2. Initialize LightRAG
print("\n🔧 Initializing LightRAG...")

from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.utils import EmbeddingFunc

rag = LightRAG(
    working_dir=str(LIGHTRAG_DIR),
    llm_model_func=ollama_model_complete,
    llm_model_name="qwen2.5:3b",
    llm_model_kwargs={
        "host": "http://localhost:11434",
        "options": {"num_ctx": 8192}
    },
    embedding_func=EmbeddingFunc(
        embedding_dim=768,
        max_token_size=8192,
        func=lambda texts: ollama_embed(
            texts, embed_model="nomic-embed-text", host="http://localhost:11434"
        ),
    ),
)

# 3. Async pipeline
QUERIES = [
    {"id": "Q1", "type": "single-fact",
     "query": "What did the Federal Court decide about trade mark infringement for wine products?"},
    {"id": "Q2", "type": "citation-single",
     "query": "How did later cases apply the principle from Minister for Immigration and Ethnic Affairs v Teoh?"},
    {"id": "Q3", "type": "multi-hop",
     "query": "Find cases where the court considered both copyright infringement AND whether an injunction should be granted."},
    {"id": "Q4", "type": "statute-reference",
     "query": "Which migration cases discuss procedural fairness in visa cancellation decisions under the Migration Act?"},
    {"id": "Q5", "type": "precedent-chain",
     "query": "Was there a case in 2006 that applied legal principles from an earlier native title decision?"},
    {"id": "Q6", "type": "cross-topic",
     "query": "When did the court consider whether a decision was manifestly unreasonable in the context of administrative law?"},
    {"id": "Q7", "type": "semantic",
     "query": "What legal reasoning has the Court applied when dealing with allegations of misleading or deceptive conduct in commercial disputes?"},
]

async def run_pipeline():
    await rag.initialize_storages()

    print(f"\n🔨 Indexing {len(docs)} legal cases...")
    idx_start = time.time()

    for i, doc in enumerate(docs):
        case_name = demo_cases[i]['name'][:60]
        print(f"   [{i+1}/{len(docs)}] {case_name}...", end=" ", flush=True)
        doc_start = time.time()
        await rag.ainsert(doc)
        elapsed = time.time() - doc_start
        print(f"({elapsed:.1f}s)")

    idx_total = time.time() - idx_start
    print(f"\n✅ Indexed {len(docs)} cases in {idx_total/60:.1f} minutes")

    print(f"\n🔍 Running {len(QUERIES)} queries...\n")
    all_results = []

    for q in QUERIES:
        print(f"  {q['id']} [{q['type']}] — {q['query'][:80]}...")
        start = time.time()

        try:
            result = await rag.aquery(q['query'], param=QueryParam(mode="hybrid"))
            elapsed = time.time() - start
            answer = str(result) if result else "[No answer]"
            print(f"    ⏱ {elapsed:.1f}s — {answer[:200]}...")
            all_results.append({
                'query_id': q['id'], 'query_type': q['type'],
                'query': q['query'], 'latency_ms': elapsed * 1000,
                'graph_rag_answer': answer, 'graph_rag_raw': str(result),
                'engine': 'LightRAG',
            })
        except Exception as e:
            elapsed = time.time() - start
            print(f"    ❌ Failed: {e}")
            all_results.append({
                'query_id': q['id'], 'query_type': q['type'],
                'query': q['query'], 'latency_ms': elapsed * 1000,
                'graph_rag_answer': f"ERROR: {e}", 'graph_rag_raw': '',
                'engine': 'LightRAG',
            })

    return all_results

all_results = asyncio.run(run_pipeline())

# 4. Save
with open(OUTPUT_DIR / "graph_rag_results.json", "w") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)

print(f"\n✅ Graph RAG results saved")
print(f"   Avg latency: {sum(r['latency_ms'] for r in all_results)/len(all_results):.0f}ms")
