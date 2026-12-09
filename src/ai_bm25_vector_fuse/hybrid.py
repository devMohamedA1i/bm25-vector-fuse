"""High-level hybrid searcher combining BM25 and dense vectors."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .bm25 import BM25Index
from .rrf import RRFMerger
from .vector import VectorIndex

__all__ = ["HybridSearcher", "load_hybrid_index"]


class HybridSearcher:
    """Combines BM25 and dense vector search via RRF."""

    def __init__(
        self,
        bm25: BM25Index | None = None,
        vector_index: VectorIndex | None = None,
        k: int = 60,
    ) -> None:
        if bm25 is None and vector_index is None:
            raise ValueError("at least one of bm25 or vector_index must be provided")
        self._bm25 = bm25
        self._vector_index = vector_index
        self._merger = RRFMerger(k=k)

    @property
    def bm25(self) -> BM25Index | None:
        return self._bm25

    @property
    def vector_index(self) -> VectorIndex | None:
        return self._vector_index

    def search(
        self,
        query: str,
        query_vector: NDArray[np.float32] | None = None,
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        """Run hybrid search.

        If query_vector is None and vector_index exists, the query text is not
        embedded automatically - caller must provide pre-computed embeddings.
        """
        results: list[list[tuple[str, float]]] = []

        if self._bm25 is not None:
            bm25_results = self._bm25.search(query, top_k=top_k)
            if bm25_results:
                results.append(bm25_results)

        if self._vector_index is not None and query_vector is not None:
            vec_results = self._vector_index.search(query_vector, top_k=top_k)
            if vec_results:
                results.append(vec_results)

        if not results:
            return []

        return self._merger.merge(results, top_k=top_k)

    def add_documents(self, documents: list[dict[str, Any]]) -> None:
        """Add documents to BM25 index (vector index not updated)."""
        if self._bm25 is not None:
            self._bm25.add_documents(documents)

    def save(self, path: str) -> None:
        """Save both indexes to a directory."""
        import os

        os.makedirs(path, exist_ok=True)
        if self._bm25 is not None:
            self._bm25.save(os.path.join(path, "bm25.npz"))
        if self._vector_index is not None:
            self._vector_index.save(os.path.join(path, "vectors.npz"))

    @classmethod
    def load(cls, path: str, k: int = 60) -> HybridSearcher:
        """Load hybrid index from a directory."""
        import os

        bm25 = None
        vector_index = None
        bm25_path = os.path.join(path, "bm25.npz")
        vec_path = os.path.join(path, "vectors.npz")
        if os.path.exists(bm25_path):
            bm25 = BM25Index.load(bm25_path)
        if os.path.exists(vec_path):
            vector_index = VectorIndex.load(vec_path)
        return cls(bm25=bm25, vector_index=vector_index, k=k)


def load_hybrid_index(path: str, k: int = 60) -> HybridSearcher:
    """Convenience function to load a HybridSearcher."""
    return HybridSearcher.load(path, k=k)
