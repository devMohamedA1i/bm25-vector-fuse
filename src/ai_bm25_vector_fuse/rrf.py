"""Reciprocal Rank Fusion merger."""

from __future__ import annotations

from collections import defaultdict

__all__ = ["RRFMerger", "rrf_merge"]


def rrf_merge(
    result_lists: list[list[tuple[str, float]]],
    k: int = 60,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """Merge ranked lists using Reciprocal Rank Fusion.

    Args:
        result_lists: List of (doc_id, score) lists, each sorted by relevance.
        k: RRF constant (default 60). Larger k gives more weight to lower ranks.
        top_k: Number of fused results to return.

    Returns:
        List of (doc_id, fused_score) sorted by fused score descending.
    """
    if not result_lists:
        return []

    scores: dict[str, float] = defaultdict(float)
    for results in result_lists:
        for rank, (doc_id, _score) in enumerate(results, start=1):
            scores[doc_id] += 1.0 / (k + rank)

    fused = sorted(scores.items(), key=lambda x: -x[1])
    return fused[:top_k]


class RRFMerger:
    """Configurable RRF merger."""

    def __init__(self, k: int = 60) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k

    def merge(
        self,
        result_lists: list[list[tuple[str, float]]],
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        return rrf_merge(result_lists, k=self.k, top_k=top_k)
