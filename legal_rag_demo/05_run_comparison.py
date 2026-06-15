"""Side-by-side comparison: Standard RAG vs Graph RAG (LightRAG / HippoRAG)."""
import json
from pathlib import Path

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "outputs"

# 1. Load results
try:
    with open(OUTPUT_DIR / "standard_rag_results.json") as f:
        std_results = json.load(f)
    print(f"✅ Loaded standard RAG results ({len(std_results)} queries)")
except FileNotFoundError:
    print("❌ standard_rag_results.json not found. Run 03_standard_rag.py first.")
    exit(1)

graph_results = None
engine_name = "None"
candidates = [
    ("hipporag_cloud_results.json", "HippoRAG (Cloud)"),
    ("graph_rag_results.json", "LightRAG"),
    ("hipporag_results.json", "HippoRAG"),
]
for fname, ename in candidates:
    try:
        with open(OUTPUT_DIR / fname) as f:
            graph_results = json.load(f)
        engine_name = ename
        print(f"✅ Loaded {ename} results ({len(graph_results)} queries)")
        break
    except FileNotFoundError:
        continue

if graph_results is None:
    print("⚠️  No Graph RAG results found. Comparison will be Standard RAG only.")

# 2. Build comparison
COMPARISON = []

for std in std_results:
    qid = std['query_id']
    qtype = std['query_type']
    query = std['query']

    std_latency = std['latency_ms']
    std_top3 = [(r['case_name'][:60], r['score']) for r in std['results'][:3]]

    graph_entry = None
    if graph_results:
        for g in graph_results:
            if g['query_id'] == qid:
                graph_entry = g
                break

    std_quality = sum(s for _, s in std_top3) / len(std_top3) if std_top3 else 0

    graph_quality = None
    graph_latency = None
    graph_answer_preview = None

    if graph_entry:
        graph_latency = graph_entry['latency_ms']
        answer = (graph_entry.get('hipporag_answer')
                  or graph_entry.get('graph_rag_answer')
                  or '[No answer]')
        graph_answer_preview = answer[:200] if answer else '[No answer]'

        relevant_count = 0
        for r in std['results']:
            case_name_short = r['case_name'].split(' v ')[0][:30] if ' v ' in r['case_name'] else r['case_name'][:30]
            if graph_answer_preview and case_name_short.lower() in graph_answer_preview.lower():
                relevant_count += 1
        graph_quality = relevant_count

    COMPARISON.append({
        'query_id': qid,
        'query_type': qtype,
        'query': query,
        'std_latency_ms': round(std_latency, 1),
        'std_top3': std_top3,
        'std_quality_score': round(std_quality, 3),
        'graph_latency_ms': round(graph_latency, 1) if graph_latency else None,
        'graph_quality_score': graph_quality,
        'graph_answer_preview': graph_answer_preview,
        'graph_engine': engine_name,
    })

# 3. Print report
print("\n" + "=" * 90)
print(f"  RAG COMPARISON: Standard (BGE-M3 + FAISS + BM25) vs Graph ({engine_name})")
print("=" * 90)

print(f"\n{'ID':3s} {'Type':16s} {'Std Lat':>8s} {'Graph Lat':>9s}  {'Std Top-1 Case'}")
print(f"{'-'*3} {'-'*16} {'-'*8} {'-'*9}  {'-'*50}")

for c in COMPARISON:
    std_lat = f"{c['std_latency_ms']:.0f}ms"
    graph_lat = f"{c['graph_latency_ms']:.0f}ms" if c['graph_latency_ms'] else 'N/A'
    top1 = c['std_top3'][0][0] if c['std_top3'] else 'N/A'
    print(f"{c['query_id']:3s} {c['query_type']:16s} {std_lat:>8s} {graph_lat:>9s}  {top1[:50]}")

# 4. Insights
print(f"\n{'='*90}")
print("  KEY INSIGHTS")
print(f"{'='*90}")

avg_std_lat = sum(c['std_latency_ms'] for c in COMPARISON) / len(COMPARISON)
print(f"\n📊 Standard RAG avg latency: {avg_std_lat:.0f}ms")

if graph_results:
    valid_graph = [c for c in COMPARISON if c['graph_latency_ms'] is not None]
    if valid_graph:
        avg_graph_lat = sum(c['graph_latency_ms'] for c in valid_graph) / len(valid_graph)
        print(f"📊 {engine_name} avg latency: {avg_graph_lat:.0f}ms")
        if avg_graph_lat > avg_std_lat:
            print(f"   → {engine_name} is {avg_graph_lat/avg_std_lat:.1f}x slower")
        graph_quality_scores = [c['graph_quality_score'] for c in valid_graph if c['graph_quality_score'] is not None]
        if graph_quality_scores:
            print(f"📊 {engine_name} avg relevance hits: {sum(graph_quality_scores)/len(graph_quality_scores):.1f}")

print(f"\n📈 Per query type:")
from collections import defaultdict
type_stats = defaultdict(list)
for c in COMPARISON:
    type_stats[c['query_type']].append(c['std_quality_score'])
for qtype, scores in type_stats.items():
    print(f"   {qtype:20s}: avg quality {sum(scores)/len(scores):.3f} ({len(scores)} queries)")

# 5. Save
report_path = OUTPUT_DIR / "comparison_report.json"
with open(report_path, "w") as f:
    json.dump(COMPARISON, f, indent=2, ensure_ascii=False)

print(f"\n💾 Full comparison saved to {report_path}")
