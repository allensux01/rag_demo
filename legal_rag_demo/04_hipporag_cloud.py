"""HippoRAG (OpenAI): gpt-4o-mini + text-embedding-3-large on 30 Australian Federal Court cases.

Requires fork BEFORE hipporag import on macOS. Cost < $0.10 for this demo.
"""
import json, time, os, sys, multiprocessing
from pathlib import Path

multiprocessing.set_start_method('fork', force=True)

from hipporag import HippoRAG

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "outputs"
SAVE_DIR = str(OUTPUT_DIR / "hipporag_cloud_data")

os.makedirs(SAVE_DIR, exist_ok=True)

# 1. API key
api_key = os.environ.get('OPENAI_API_KEY', '')
if not api_key or not api_key.startswith('sk-'):
    print("❌ OPENAI_API_KEY not set or invalid.")
    print("   Run: export OPENAI_API_KEY='sk-...'")
    sys.exit(1)
print(f"🔑 Using OpenAI API key: sk-...{api_key[-4:]}")

# 2. Load 30 most-connected cases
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

print(f"\n📂 Loaded {len(docs)} highly-connected legal cases")
print(f"   Avg citations: {sum(c['citation_count'] for c in demo_cases)/len(demo_cases):.1f}")
print(f"   Avg text length: {sum(len(d) for d in docs)/len(docs):.0f} chars")

# 3. Initialize HippoRAG
print("\n🔧 Initializing HippoRAG (OpenAI backend)...")

hipporag = HippoRAG(
    save_dir=SAVE_DIR,
    llm_model_name='gpt-4o-mini',
    llm_base_url='https://api.openai.com/v1',
    embedding_model_name='text-embedding-3-large',
)

# 4. Index
print(f"\n🔨 Indexing {len(docs)} legal cases with HippoRAG...")

start_idx = time.time()
hipporag.index(docs=docs)
idx_elapsed = time.time() - start_idx
print(f"\n✅ Indexing complete! ({idx_elapsed/60:.1f} minutes)")

# 5. Queries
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

print(f"\n🔍 Running {len(QUERIES)} queries through HippoRAG...\n")
all_results = []

for q in QUERIES:
    print(f"  {q['id']} [{q['type']}] — {q['query'][:80]}...")
    start = time.time()

    try:
        result = hipporag.rag_qa(queries=[q['query']])
        elapsed = time.time() - start
        answer = str(result) if result else "[No answer]"
        print(f"    ⏱ {elapsed:.1f}s — {answer[:200]}")
        print(f"    {'─'*60}")
        all_results.append({
            'query_id': q['id'], 'query_type': q['type'],
            'query': q['query'], 'latency_ms': elapsed * 1000,
            'hipporag_answer': answer, 'hipporag_raw': str(result),
            'engine': 'HippoRAG (gpt-4o-mini + text-embedding-3-large)',
        })
    except Exception as e:
        elapsed = time.time() - start
        print(f"    ❌ Failed ({elapsed:.1f}s): {e}")
        all_results.append({
            'query_id': q['id'], 'query_type': q['type'],
            'query': q['query'], 'latency_ms': elapsed * 1000,
            'hipporag_answer': f"ERROR: {e}", 'hipporag_raw': '',
            'engine': 'HippoRAG',
        })

# 6. Save
out_path = OUTPUT_DIR / "hipporag_cloud_results.json"
with open(out_path, "w") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)

valid = [r for r in all_results if not r['hipporag_answer'].startswith('ERROR')]
print(f"\n✅ HippoRAG (cloud) complete: {len(valid)}/{len(QUERIES)} queries succeeded")
print(f"   Results saved to: {out_path}")
if valid:
    print(f"   Avg latency: {sum(r['latency_ms'] for r in valid)/len(valid):.0f}ms")
