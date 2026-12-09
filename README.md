# ai-bm25-vector-fuse

Lightweight Reciprocal Rank Fusion (RRF) library for combining BM25 keyword scores with dense vector similarity in hybrid search pipelines.

Built in Python for local AI, LLM, and RAG engineering workflows—designed to run offline with deterministic tests and zero paid API dependencies.

## The problem

Pure vector search misses exact keyword matches; pure keyword search misses semantic similarity. Hybrid search runs both and merges results. Reciprocal Rank Fusion is a parameter-light, score-agnostic method that works well across domains without training.

This library provides a minimal, dependency-conscious implementation: BM25 scoring, optional dense vector cosine similarity, and RRF merging with a single tunable constant `k`.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Index documents
ai-bm25-vector-fuse index docs.jsonl --output index.npz

# Search with hybrid RRF
ai-bm25-vector-fuse search "error handling" --index index.npz --top-k 10
```

## Architecture

```
Documents
   │
   ├── BM25 Index (term frequencies, IDF, doc lengths)
   │       │
   ├── Dense Embeddings (optional, pre-computed)
   │       │
   └── RRF Merger
           │
           ▼
    Fused Ranking
```

### Components

| Component | Description |
| --- | --- |
| `BM25Index` | In-memory BM25 index with term frequencies, IDF, and document lengths |
| `VectorIndex` | Optional wrapper around pre-computed dense vectors (numpy arrays) |
| `RRFMerger` | Reciprocal Rank Fusion with configurable `k` (default 60) |
| `HybridSearcher` | High-level API combining both indexes |

## Usage

### Python API

```python
from ai_bm25_vector_fuse import BM25Index, VectorIndex, RRFMerger, HybridSearcher

documents = [
    {"id": "1", "text": "Error handling in async functions"},
    {"id": "2", "text": "Async error handling patterns"},
    {"id": "3", "text": "Database connection pooling"},
]

# BM25 only
bm25 = BM25Index()
bm25.add_documents(documents)
results = bm25.search("async error", top_k=5)

# With dense vectors (pre-computed embeddings)
import numpy as np

vectors = np.random.rand(3, 384).astype(np.float32)  # shape: (n_docs, dim)
vec_index = VectorIndex(vectors)
vec_results = vec_index.search(query_vector, top_k=5)

# Hybrid via RRF
merger = RRFMerger(k=60)
fused = merger.merge([bm25_results, vec_results], top_k=10)

# Or use the high-level searcher
searcher = HybridSearcher(bm25, vec_index, k=60)
results = searcher.search("async error", query_vector, top_k=10)
```

### CLI

```bash
# Build index from JSONL (each line: {"id": "...", "text": "..."})
ai-bm25-vector-fuse index docs.jsonl --output index.npz --k1 1.2 --b 0.75

# Search
ai-bm25-vector-fuse search "query terms" --index index.npz --top-k 10 --json
```

## BM25 Formula

```
score(D, Q) = sum( IDF(q) * (f(q,D) * (k1 + 1)) / (f(q,D) + k1 * (1 - b + b * |D|/avgdl)) )
```

Defaults: `k1=1.2`, `b=0.75`.

## RRF Formula

```
score(d) = sum( 1 / (k + rank_i(d)) ) for each result list i
```

Default: `k=60`.

## License

Apache-2.0. See [LICENSE](LICENSE).