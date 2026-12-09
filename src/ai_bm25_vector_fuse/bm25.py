"""BM25 indexing and scoring."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["BM25Index", "BM25Params", "tokenize"]


_DEFAULT_K1 = 1.2
_DEFAULT_B = 0.75
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Simple word tokenizer: lowercase alphanumeric + underscore."""
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True, slots=True)
class BM25Params:
    k1: float = _DEFAULT_K1
    b: float = _DEFAULT_B

    def __post_init__(self) -> None:
        if self.k1 <= 0:
            raise ValueError("k1 must be > 0")
        if not 0 <= self.b <= 1:
            raise ValueError("b must be in [0, 1]")


@dataclass(slots=True)
class BM25Index:
    """In-memory BM25 index."""

    params: BM25Params = field(default_factory=BM25Params)
    _doc_ids: list[str] = field(default_factory=list, init=False, repr=False)
    _doc_tokens: list[list[str]] = field(default_factory=list, init=False, repr=False)
    _doc_lengths: list[int] = field(default_factory=list, init=False, repr=False)
    _term_freqs: list[Counter] = field(default_factory=list, init=False, repr=False)
    _df: Counter = field(default_factory=Counter, init=False, repr=False)
    _idf: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _avgdl: float = field(default=0.0, init=False, repr=False)
    _built: bool = field(default=False, init=False, repr=False)

    def add_documents(self, documents: list[dict[str, Any]]) -> None:
        """Add documents. Each document must have 'id' and 'text' fields."""
        for doc in documents:
            doc_id = str(doc["id"])
            text = str(doc.get("text", ""))
            tokens = tokenize(text)
            self._doc_ids.append(doc_id)
            self._doc_tokens.append(tokens)
            self._doc_lengths.append(len(tokens))
            tf = Counter(tokens)
            self._term_freqs.append(tf)
            for term in tf:
                self._df[term] += 1
        self._built = False

    def _build(self) -> None:
        if self._built:
            return
        n = len(self._doc_ids)
        if n == 0:
            self._avgdl = 0.0
            self._idf = {}
            self._built = True
            return
        self._avgdl = sum(self._doc_lengths) / n
        # IDF with smoothing
        self._idf = {
            term: math.log((n - df + 0.5) / (df + 0.5) + 1) for term, df in self._df.items()
        }
        self._built = True

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return list of (doc_id, score) sorted by descending score."""
        self._build()
        if not self._doc_ids:
            return []

        query_terms = tokenize(query)
        if not query_terms:
            return []

        scores = np.zeros(len(self._doc_ids), dtype=np.float32)
        k1 = self.params.k1
        b = self.params.b
        avgdl = self._avgdl

        for i, (doc_len, tf) in enumerate(zip(self._doc_lengths, self._term_freqs, strict=False)):
            if doc_len == 0:
                continue
            score = 0.0
            for term in query_terms:
                tf_val = tf.get(term, 0)
                if tf_val == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                if idf == 0.0:
                    continue
                denom = tf_val + k1 * (1 - b + b * doc_len / avgdl)
                score += idf * (tf_val * (k1 + 1)) / denom
            scores[i] = score

        top_indices = np.argpartition(-scores, min(top_k, len(scores) - 1))[:top_k]
        top_indices = top_indices[np.argsort(-scores[top_indices])]
        return [(self._doc_ids[i], float(scores[i])) for i in top_indices if scores[i] > 0]

    def save(self, path: str) -> None:
        """Save index to a compressed .npz file."""
        self._build()
        data = {
            "doc_ids": np.array(self._doc_ids, dtype=object),
            "doc_lengths": np.array(self._doc_lengths, dtype=np.int32),
            "params_k1": np.array(self.params.k1, dtype=np.float32),
            "params_b": np.array(self.params.b, dtype=np.float32),
        }
        # Store term frequencies as separate arrays
        max_terms = max((len(tf) for tf in self._term_freqs), default=0)
        if max_terms > 0:
            terms_list = []
            freqs_list = []
            for tf in self._term_freqs:
                terms = list(tf.keys())
                freqs = list(tf.values())
                terms_list.append(terms)
                freqs_list.append(freqs)
            data["term_keys"] = np.array(terms_list, dtype=object)
            data["term_vals"] = np.array(freqs_list, dtype=object)
        np.savez_compressed(path, **data)

    @classmethod
    def load(cls, path: str) -> BM25Index:
        """Load index from a .npz file."""
        data = np.load(path, allow_pickle=True)
        index = cls(
            params=BM25Params(
                k1=float(data["params_k1"]),
                b=float(data["params_b"]),
            )
        )
        index._doc_ids = list(data["doc_ids"])
        index._doc_lengths = list(data["doc_lengths"])
        if "term_keys" in data:
            term_keys = data["term_keys"]
            term_vals = data["term_vals"]
            index._term_freqs = [
                Counter(dict(zip(keys, vals, strict=False)))
                for keys, vals in zip(term_keys, term_vals, strict=False)
            ]
            index._doc_tokens = [
                [term for term, count in tf.items() for _ in range(count)]
                for tf in index._term_freqs
            ]
        else:
            index._term_freqs = []
            index._doc_tokens = []
        # Rebuild DF and IDF
        for tf in index._term_freqs:
            for term in tf:
                index._df[term] += 1
        index._avgdl = sum(index._doc_lengths) / len(index._doc_ids) if index._doc_ids else 0.0
        index._idf = {
            term: math.log((len(index._doc_ids) - df + 0.5) / (df + 0.5) + 1)
            for term, df in index._df.items()
        }
        index._built = True
        return index
