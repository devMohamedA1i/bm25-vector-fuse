"""BM25 + dense vector hybrid search with Reciprocal Rank Fusion."""

from __future__ import annotations

from .bm25 import BM25Index, BM25Params, tokenize
from .hybrid import HybridSearcher, load_hybrid_index
from .rrf import RRFMerger, rrf_merge
from .vector import VectorIndex

__version__ = "0.1.0"

__all__ = [
    "BM25Index",
    "BM25Params",
    "HybridSearcher",
    "RRFMerger",
    "VectorIndex",
    "__version__",
    "load_hybrid_index",
    "rrf_merge",
    "tokenize",
]
