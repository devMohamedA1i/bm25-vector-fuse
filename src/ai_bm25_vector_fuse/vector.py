"""Dense vector index for cosine similarity search."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["VectorIndex"]


class VectorIndex:
    """Simple dense vector index with cosine similarity search.

    Vectors should be L2-normalized for correct cosine similarity.
    """

    def __init__(
        self,
        vectors: NDArray[np.float32],
        doc_ids: list[str] | None = None,
    ) -> None:
        """
        Args:
            vectors: Shape (n_docs, dim), should be L2-normalized.
            doc_ids: Optional document identifiers. Defaults to string indices.
        """
        if vectors.ndim != 2:
            raise ValueError(f"vectors must be 2D, got {vectors.ndim}D")
        self._vectors = vectors.astype(np.float32, copy=False)
        self._doc_ids = doc_ids or [str(i) for i in range(len(vectors))]
        if len(self._doc_ids) != len(vectors):
            raise ValueError("doc_ids length must match vectors shape[0]")

    @property
    def vectors(self) -> NDArray[np.float32]:
        return self._vectors

    @property
    def doc_ids(self) -> list[str]:
        return self._doc_ids

    @property
    def dim(self) -> int:
        return self._vectors.shape[1]

    def search(
        self,
        query_vector: NDArray[np.float32],
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        """Cosine similarity search (assumes vectors are L2-normalized)."""
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        if query_vector.shape[1] != self.dim:
            raise ValueError(f"query dim {query_vector.shape[1]} != index dim {self.dim}")

        # Cosine similarity = dot product for normalized vectors
        scores = self._vectors @ query_vector.T  # (n_docs, 1)
        scores = scores.ravel()

        top_k = min(top_k, len(scores))
        top_indices = np.argpartition(-scores, top_k - 1)[:top_k]
        top_indices = top_indices[np.argsort(-scores[top_indices])]
        return [(self._doc_ids[i], float(scores[i])) for i in top_indices]

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            vectors=self._vectors,
            doc_ids=np.array(self._doc_ids, dtype=object),
        )

    @classmethod
    def load(cls, path: str) -> VectorIndex:
        data = np.load(path, allow_pickle=True)
        return cls(
            vectors=data["vectors"],
            doc_ids=list(data["doc_ids"]),
        )
