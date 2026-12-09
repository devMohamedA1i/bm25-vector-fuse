import json
from pathlib import Path

import numpy as np
import pytest

from ai_bm25_vector_fuse import (
    BM25Index,
    BM25Params,
    HybridSearcher,
    RRFMerger,
    VectorIndex,
    load_hybrid_index,
    rrf_merge,
    tokenize,
)


class TestTokenize:
    def test_basic(self) -> None:
        assert tokenize("hello world") == ["hello", "world"]
        assert tokenize("Hello World") == ["hello", "world"]
        assert tokenize("") == []
        assert tokenize("123 abc") == ["123", "abc"]
        assert tokenize("special_chars!@#") == ["special_chars"]


class TestBM25Params:
    def test_defaults(self) -> None:
        params = BM25Params()
        assert params.k1 == 1.2
        assert params.b == 0.75

    def test_custom(self) -> None:
        params = BM25Params(k1=2.0, b=0.5)
        assert params.k1 == 2.0
        assert params.b == 0.5

    def test_invalid_k1(self) -> None:
        with pytest.raises(ValueError):
            BM25Params(k1=0)

    def test_invalid_b(self) -> None:
        with pytest.raises(ValueError):
            BM25Params(b=1.5)


class TestBM25Index:
    def setup_method(self) -> None:
        self.docs = [
            {"id": "1", "text": "Error handling in async functions"},
            {"id": "2", "text": "Async error handling patterns"},
            {"id": "3", "text": "Database connection pooling"},
            {"id": "4", "text": "Error handling best practices"},
        ]

    def test_add_documents(self) -> None:
        index = BM25Index()
        index.add_documents(self.docs)
        assert len(index._doc_ids) == 4

    def test_search_basic(self) -> None:
        index = BM25Index()
        index.add_documents(self.docs)
        results = index.search("async error", top_k=5)
        assert len(results) >= 2
        # Should find docs 1 and 2
        doc_ids = [r[0] for r in results]
        assert "1" in doc_ids
        assert "2" in doc_ids

    def test_search_scores_descending(self) -> None:
        index = BM25Index()
        index.add_documents(self.docs)
        results = index.search("error", top_k=10)
        scores = [r[1] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_empty_query(self) -> None:
        index = BM25Index()
        index.add_documents(self.docs)
        results = index.search("", top_k=5)
        assert results == []

    def test_search_no_index(self) -> None:
        index = BM25Index()
        results = index.search("test", top_k=5)
        assert results == []

    def test_save_load(self, tmp_path: Path) -> None:
        index = BM25Index()
        index.add_documents(self.docs)
        path = tmp_path / "test.npz"
        index.save(str(path))

        loaded = BM25Index.load(str(path))
        assert loaded._doc_ids == index._doc_ids
        assert loaded._doc_lengths == index._doc_lengths
        results = loaded.search("async error", top_k=5)
        assert len(results) >= 2

    def test_save_load_preserves_params(self, tmp_path: Path) -> None:
        index = BM25Index(params=BM25Params(k1=2.0, b=0.5))
        index.add_documents(self.docs)
        path = tmp_path / "test.npz"
        index.save(str(path))

        loaded = BM25Index.load(str(path))
        assert loaded.params.k1 == 2.0
        assert loaded.params.b == 0.5


class TestVectorIndex:
    def setup_method(self) -> None:
        self.vectors = np.random.rand(5, 384).astype(np.float32)
        # Normalize
        self.vectors = self.vectors / np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.doc_ids = ["a", "b", "c", "d", "e"]

    def test_init(self) -> None:
        index = VectorIndex(self.vectors, self.doc_ids)
        assert index.vectors.shape == (5, 384)
        assert index.doc_ids == self.doc_ids

    def test_init_invalid_shape(self) -> None:
        with pytest.raises(ValueError):
            VectorIndex(np.random.rand(5, 3, 10).astype(np.float32))

    def test_init_mismatched_ids(self) -> None:
        with pytest.raises(ValueError):
            VectorIndex(self.vectors, ["a", "b"])

    def test_search(self) -> None:
        index = VectorIndex(self.vectors, self.doc_ids)
        # Query similar to first vector
        query = self.vectors[0:1] + np.random.rand(1, 384).astype(np.float32) * 0.01
        query = query / np.linalg.norm(query)
        results = index.search(query, top_k=3)
        assert len(results) == 3
        assert results[0][0] == "a"

    def test_save_load(self, tmp_path: Path) -> None:
        index = VectorIndex(self.vectors, self.doc_ids)
        path = tmp_path / "vectors.npz"
        index.save(str(path))

        loaded = VectorIndex.load(str(path))
        assert loaded.doc_ids == self.doc_ids
        assert np.allclose(loaded.vectors, self.vectors)


class TestRRFMerger:
    def test_empty(self) -> None:
        merger = RRFMerger()
        assert merger.merge([], top_k=10) == []

    def test_single_list(self) -> None:
        merger = RRFMerger(k=60)
        results = [("a", 1.0), ("b", 0.5), ("c", 0.3)]
        fused = merger.merge([results], top_k=10)
        assert len(fused) == 3
        assert fused[0][0] == "a"

    def test_two_lists_same_order(self) -> None:
        merger = RRFMerger(k=60)
        list1 = [("a", 1.0), ("b", 0.5), ("c", 0.3)]
        list2 = [("a", 0.9), ("b", 0.4), ("c", 0.2)]
        fused = merger.merge([list1, list2], top_k=10)
        assert fused[0][0] == "a"

    def test_two_lists_different_order(self) -> None:
        merger = RRFMerger(k=60)
        list1 = [("a", 1.0), ("b", 0.5)]
        list2 = [("b", 0.9), ("a", 0.4)]
        fused = merger.merge([list1, list2], top_k=10)
        # Both should be present, order depends on RRF scores
        assert set(r[0] for r in fused) == {"a", "b"}

    def test_k_parameter(self) -> None:
        # Smaller k gives more weight to high ranks
        merger1 = RRFMerger(k=1)
        merger2 = RRFMerger(k=100)
        list1 = [("a", 1.0), ("b", 0.5)]
        list2 = [("b", 0.9), ("a", 0.4)]
        fused1 = merger1.merge([list1, list2], top_k=10)
        fused2 = merger2.merge([list1, list2], top_k=10)
        # With k=1, rank 1 gets 1/2=0.5, rank 2 gets 1/3=0.33
        # With k=100, rank 1 gets 1/101=0.01, rank 2 gets 1/102=0.0098
        # Both should rank 'a' and 'b' similarly but scores differ
        assert len(fused1) == 2
        assert len(fused2) == 2

    def test_rrf_merge_function(self) -> None:
        list1 = [("a", 1.0), ("b", 0.5)]
        list2 = [("b", 0.9), ("a", 0.4)]
        fused = rrf_merge([list1, list2], k=60, top_k=10)
        assert len(fused) == 2


class TestHybridSearcher:
    def setup_method(self) -> None:
        self.docs = [
            {"id": "1", "text": "Error handling in async functions"},
            {"id": "2", "text": "Async error handling patterns"},
            {"id": "3", "text": "Database connection pooling"},
        ]
        self.vectors = np.random.rand(3, 128).astype(np.float32)
        self.vectors = self.vectors / np.linalg.norm(self.vectors, axis=1, keepdims=True)

    def test_bm25_only(self) -> None:
        bm25 = BM25Index()
        bm25.add_documents(self.docs)
        searcher = HybridSearcher(bm25=bm25)
        results = searcher.search("async error", top_k=5)
        assert len(results) >= 2

    def test_vector_only(self) -> None:
        vec_index = VectorIndex(self.vectors, ["1", "2", "3"])
        searcher = HybridSearcher(vector_index=vec_index)
        query_vec = self.vectors[0:1]
        results = searcher.search("", query_vector=query_vec, top_k=5)
        assert len(results) >= 1

    def test_hybrid(self) -> None:
        bm25 = BM25Index()
        bm25.add_documents(self.docs)
        vec_index = VectorIndex(self.vectors, ["1", "2", "3"])
        searcher = HybridSearcher(bm25=bm25, vector_index=vec_index)
        query_vec = self.vectors[0:1]
        results = searcher.search("async error", query_vector=query_vec, top_k=5)
        assert len(results) >= 1

    def test_neither_index_raises(self) -> None:
        with pytest.raises(ValueError):
            HybridSearcher()

    def test_add_documents(self) -> None:
        bm25 = BM25Index()
        searcher = HybridSearcher(bm25=bm25)
        searcher.add_documents(self.docs)
        results = searcher.search("async", top_k=5)
        assert len(results) >= 1

    def test_save_load(self, tmp_path: Path) -> None:
        bm25 = BM25Index()
        bm25.add_documents(self.docs)
        vec_index = VectorIndex(self.vectors, ["1", "2", "3"])
        searcher = HybridSearcher(bm25=bm25, vector_index=vec_index, k=50)
        searcher.save(str(tmp_path))

        loaded = HybridSearcher.load(str(tmp_path), k=50)
        assert loaded.bm25 is not None
        assert loaded.vector_index is not None
        assert loaded._merger.k == 50
        results = loaded.search("async error", query_vector=self.vectors[0:1], top_k=5)
        assert len(results) >= 1

    def test_load_hybrid_index_convenience(self, tmp_path: Path) -> None:
        bm25 = BM25Index()
        bm25.add_documents(self.docs)
        bm25.save(str(tmp_path / "bm25.npz"))
        loaded = load_hybrid_index(str(tmp_path))
        assert loaded.bm25 is not None


class TestCLI:
    def test_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        from ai_bm25_vector_fuse.cli import main

        with pytest.raises(SystemExit) as exc:
            main(["--help"])
        assert exc.value.code == 0

    def test_version(self, capsys: pytest.CaptureFixture[str]) -> None:
        from ai_bm25_vector_fuse.cli import main

        with pytest.raises(SystemExit) as exc:
            main(["--version"])
        assert exc.value.code == 0

    def test_index_and_search(self, tmp_path: Path) -> None:
        from ai_bm25_vector_fuse.cli import main

        # Create test data
        docs_file = tmp_path / "docs.jsonl"
        with docs_file.open("w") as f:
            for doc in [
                {"id": "1", "text": "Error handling in async functions"},
                {"id": "2", "text": "Async error handling patterns"},
                {"id": "3", "text": "Database connection pooling"},
            ]:
                f.write(json.dumps(doc) + "\n")

        index_file = tmp_path / "index.npz"

        # Index
        exit_code = main(["index", str(docs_file), "--output", str(index_file)])
        assert exit_code == 0
        assert index_file.exists()

        # Search
        exit_code = main(["search", "async error", "--index", str(index_file), "--top-k", "5"])
        assert exit_code == 0

    def test_search_json_output(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        from ai_bm25_vector_fuse.cli import main

        docs_file = tmp_path / "docs.jsonl"
        with docs_file.open("w") as f:
            f.write(json.dumps({"id": "1", "text": "Error handling"}) + "\n")

        index_file = tmp_path / "index.npz"
        main(["index", str(docs_file), "--output", str(index_file)])
        exit_code = main(["search", "error", "--index", str(index_file), "--json"])
        assert exit_code == 0
        out = capsys.readouterr().out
        data = json.loads(out)
        assert isinstance(data, list)
        assert data[0]["id"] == "1"
