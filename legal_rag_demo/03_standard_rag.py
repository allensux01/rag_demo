"""Standard RAG: BGE-M3 + FAISS + BM25 hybrid retrieval on Australian Federal Court cases."""
import json, time, os
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from rank_bm25 import BM25Okapi
from tqdm import tqdm

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "outputs"

# 1. Load data
with open(OUTPUT_DIR / "selected_cases.json") as f:
    cases = json.load(f)
with open(OUTPUT_DIR / "all_chunks.json") as f:
    chunks = json.load(f)

print(f"📂 Loaded {len(cases)} cases, {len(chunks)} chunks")

# 2. Initialize models
print("\n🔧 Loading BGE-M3 embedding model...")
embed_model = SentenceTransformer(
    "BAAI/bge-m3",
    device="mps",
)
EMBED_DIM = embed_model.get_sentence_embedding_dimension()
print(f"   Embedding dimension: {EMBED_DIM}")

# 3. Embeddings & FAISS index
print("\n📊 Computing embeddings for all chunks...")
chunk_texts = [c['text'] for c in chunks]
embeddings = embed_model.encode(
    chunk_texts,
    batch_size=4,
    show_progress_bar=True,
    normalize_embeddings=True,
)

embeddings_np = np.array(embeddings).astype('float32')

index = faiss.IndexFlatIP(EMBED_DIM)
index.add(embeddings_np)
print(f"   FAISS index size: {index.ntotal} vectors")

# 4. BM25 index
print("\n🔤 Building BM25 sparse index...")
tokenized_chunks = [text.split() for text in chunk_texts]
bm25 = BM25Okapi(tokenized_chunks)

# 5. Comparison queries
QUERIES = [
    {
        "id": "Q1",
        "type": "single-fact",
        "query": "What did the Federal Court decide about trade mark infringement for wine products?",
    },
    {
        "id": "Q2",
        "type": "citation-single",
        "query": "How did later cases apply the principle from Minister for Immigration and Ethnic Affairs v Teoh?",
    },
    {
        "id": "Q3",
        "type": "multi-hop",
        "query": "Find cases where the court considered both copyright infringement AND whether an injunction should be granted.",
    },
    {
        "id": "Q4",
        "type": "statute-reference",
        "query": "Which migration cases discuss procedural fairness in visa cancellation decisions under the Migration Act?",
    },
    {
        "id": "Q5",
        "type": "precedent-chain",
        "query": "Was there a case in 2006 that applied legal principles from an earlier native title decision?",
    },
    {
        "id": "Q6",
        "type": "cross-topic",
        "query": "When did the court consider whether a decision was manifestly unreasonable in the context of administrative law?",
    },
    {
        "id": "Q7",
        "type": "semantic",
        "query": "What legal reasoning has the Court applied when dealing with allegations of misleading or deceptive conduct in commercial disputes?",
    },
]

# 6. Hybrid retrieval
def hybrid_retrieve(query, top_k=10, dense_weight=0.6, sparse_weight=0.4):
    q_embedding = embed_model.encode(
        [query],
        normalize_embeddings=True,
    )
    q_embedding = np.array(q_embedding).astype('float32')
    dense_scores, dense_indices = index.search(q_embedding, top_k * 3)

    tokenized_query = query.split()
    sparse_scores = bm25.get_scores(tokenized_query)

    sparse_max = sparse_scores.max()
    if sparse_max > 0:
        sparse_scores = sparse_scores / sparse_max
    top_sparse_indices = np.argsort(sparse_scores)[::-1][:top_k * 3]

    combined = {}
    for rank, idx in enumerate(dense_indices[0]):
        combined[idx] = dense_weight * (1.0 - rank / len(dense_indices[0]))
    for rank, idx in enumerate(top_sparse_indices):
        if idx in combined:
            combined[idx] += sparse_weight * (1.0 - rank / len(top_sparse_indices))
        else:
            combined[idx] = sparse_weight * (1.0 - rank / len(top_sparse_indices))

    sorted_results = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_k]

    results = []
    for chunk_idx, score in sorted_results:
        chunk = chunks[chunk_idx]
        results.append({
            'chunk_idx': int(chunk_idx),
            'score': float(score),
            'case_id': chunk['case_id'],
            'case_name': chunk['case_name'],
            'case_date': chunk['case_date'],
            'catchwords': chunk['catchwords'],
            'text_snippet': chunk['text'][:300] + '...' if len(chunk['text']) > 300 else chunk['text'],
            'citations': chunk['citations'],
        })
    return results

# 7. Run queries
print("\n🔍 Running 7 comparison queries...\n")

all_results = []

for q in tqdm(QUERIES):
    start = time.time()
    results = hybrid_retrieve(q['query'], top_k=5)
    elapsed = time.time() - start

    print(f"\n{'='*80}")
    print(f"  {q['id']} [{q['type']}] — {q['query']}")
    print(f"  Latency: {elapsed*1000:.0f}ms")
    print(f"  Top 3 results:")
    for i, r in enumerate(results[:3]):
        print(f"    {i+1}. [{r['case_date']}] {r['case_name'][:80]}")
        print(f"       Catchwords: {r['catchwords'][:100]}")
        print(f"       Score: {r['score']:.4f}")

    all_results.append({
        'query_id': q['id'],
        'query_type': q['type'],
        'query': q['query'],
        'latency_ms': elapsed * 1000,
        'results': results,
    })

# 8. Save
with open(OUTPUT_DIR / "standard_rag_results.json", "w") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)

print(f"\n{'='*80}")
print(f"✅ Standard RAG results saved to {OUTPUT_DIR / 'standard_rag_results.json'}")
print(f"   Average latency: {sum(r['latency_ms'] for r in all_results)/len(all_results):.0f}ms")
