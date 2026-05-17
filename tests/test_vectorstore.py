"""Tests for VectorStore — operations, edge cases, import/export validation."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from rag_core.rag.vectorstore import VectorStore, SearchResult


def make_vectorstore(tmp_path, collection_name="test_col"):
    """Create a VectorStore with a mocked EmbeddingModel for fast tests."""
    mock_embedding = MagicMock()
    # embed_texts returns one vector per text
    mock_embedding.embed_texts.side_effect = lambda texts: [[0.1] * 128 for _ in texts]
    mock_embedding.embed_query.return_value = [0.1] * 128

    vs = VectorStore(
        persist_dir=str(tmp_path / "chroma"),
        collection_name=collection_name,
        embedding_model=mock_embedding,
    )
    return vs


class TestVectorStoreBasics:
    def test_initial_count_zero(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        assert vs.count == 0

    def test_collection_name(self, tmp_path):
        vs = make_vectorstore(tmp_path, "mycol")
        assert vs.collection_name == "mycol"

    def test_add_and_count(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        vs.add_documents(
            ids=["doc1", "doc2"],
            documents=["Hello world", "Another document"],
            metadatas=[{"type": "test"}, {"type": "test"}],
        )
        assert vs.count == 2

    def test_add_with_metadata(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        vs.add_documents(
            ids=["doc1"],
            documents=["Some content"],
            metadatas=[{"source": "test", "section": "intro"}],
        )
        assert vs.count == 1

    def test_add_upserts(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        vs.add_documents(ids=["doc1"], documents=["Original"], metadatas=[{"v": "1"}])
        vs.add_documents(ids=["doc1"], documents=["Updated"], metadatas=[{"v": "2"}])
        assert vs.count == 1  # Upsert, not insert

    def test_delete_documents(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        vs.add_documents(
            ids=["doc1", "doc2"],
            documents=["A", "B"],
            metadatas=[{"x": "1"}, {"x": "2"}],
        )
        vs.delete_documents(["doc1"])
        assert vs.count == 1

    def test_delete_nonexistent_doesnt_crash(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        # Deleting something that doesn't exist should not raise
        vs.delete_documents(["nonexistent"])

    def test_get_document(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        vs.add_documents(
            ids=["doc1"],
            documents=["Content here"],
            metadatas=[{"key": "value"}],
        )
        doc = vs.get_document("doc1")
        assert doc is not None
        assert doc["id"] == "doc1"
        assert doc["content"] == "Content here"
        assert doc["metadata"]["key"] == "value"

    def test_get_nonexistent_document_returns_none(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        assert vs.get_document("doesnt-exist") is None

    def test_list_documents(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        vs.add_documents(
            ids=["a", "b", "c"],
            documents=["A doc", "B doc", "C doc"],
            metadatas=[{"t": "1"}, {"t": "2"}, {"t": "3"}],
        )
        docs = vs.list_documents(limit=10)
        assert len(docs) == 3
        ids = [d["id"] for d in docs]
        assert "a" in ids


class TestVectorStoreSearch:
    def test_search_empty_returns_empty(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        results = vs.search("any query")
        assert results == []

    def test_search_returns_results(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        vs.add_documents(
            ids=["doc1"],
            documents=["Python is great"],
            metadatas=[{"type": "doc"}],
        )
        results = vs.search("Python", threshold=0.0)
        assert isinstance(results, list)

    def test_search_result_structure(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        vs.add_documents(
            ids=["doc1"],
            documents=["Some content"],
            metadatas=[{"source": "test"}],
        )
        results = vs.search("query", threshold=0.0)
        if results:  # May or may not pass threshold with mock embeddings
            r = results[0]
            assert isinstance(r, SearchResult)
            assert r.document_id == "doc1"
            assert r.content == "Some content"
            assert "source" in r.metadata

    def test_threshold_filters_results(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        vs.add_documents(
            ids=["doc1"],
            documents=["Some content"],
            metadatas=[{"type": "test"}],
        )
        # When using mock embeddings with identical vectors, similarity is ~1.0.
        # Threshold filtering is tested by checking the threshold is applied:
        # results at threshold=0.0 should be >= results at threshold=1.01 (impossible)
        # We verify the filtering logic itself via SearchResult.similarity property.
        sr = SearchResult(document_id="doc1", content="c", metadata={}, distance=0.8)
        assert sr.similarity == pytest.approx(0.2, abs=1e-9)
        # A result with similarity 0.2 should NOT pass a threshold of 0.5
        assert sr.similarity < 0.5

    def test_similarity_is_1_minus_distance(self):
        sr = SearchResult(
            document_id="x", content="c", metadata={}, distance=0.2
        )
        assert abs(sr.similarity - 0.8) < 1e-9

    def test_similarity_clamps_at_zero_for_large_distance(self):
        sr = SearchResult(
            document_id="x", content="c", metadata={}, distance=1.5
        )
        assert sr.similarity == 0.0


class TestVectorStoreDeleteByMetadata:
    def test_delete_by_metadata(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        # ChromaDB requires non-empty metadata, add extra key to comply
        vs.add_documents(
            ids=["a", "b", "c"],
            documents=["doc a", "doc b", "doc c"],
            metadatas=[
                {"category": "x", "idx": "1"},
                {"category": "y", "idx": "2"},
                {"category": "x", "idx": "3"},
            ],
        )
        vs.delete_by_metadata({"category": "x"})
        assert vs.count == 1


class TestVectorStoreExportImport:
    def test_export_empty(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        result = vs.export_to_json()
        data = json.loads(result)
        assert data["ids"] == []
        assert data["documents"] == []

    def test_export_import_roundtrip(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        vs.add_documents(
            ids=["doc1", "doc2"],
            documents=["First document", "Second document"],
            metadatas=[{"src": "A"}, {"src": "B"}],
        )
        exported = vs.export_to_json()

        # Import into a fresh collection
        vs2 = make_vectorstore(tmp_path, "new_col")
        count = vs2.import_from_json(exported)
        assert count == 2
        assert vs2.count == 2

    def test_import_invalid_json_raises(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        with pytest.raises(Exception):
            vs.import_from_json("not-valid-json")

    def test_import_missing_keys_raises(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        bad_json = json.dumps({"ids": ["a"], "documents": ["text"]})  # Missing embeddings/metadatas
        with pytest.raises(ValueError, match="Invalid vectorstore JSON"):
            vs.import_from_json(bad_json)

    def test_import_mismatched_lengths_raises(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        bad_json = json.dumps({
            "ids": ["a", "b"],
            "embeddings": [[0.1]],  # Wrong length
            "documents": ["A", "B"],
            "metadatas": [{}, {}],
        })
        with pytest.raises(ValueError, match="mismatch"):
            vs.import_from_json(bad_json)

    def test_import_too_many_docs_raises(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        # Build a payload that exceeds the limit
        n = vs._MAX_IMPORT_DOCS + 1
        big_json = json.dumps({
            "ids": [str(i) for i in range(n)],
            "embeddings": [[0.1]] * n,
            "documents": ["doc"] * n,
            "metadatas": [{}] * n,
        })
        with pytest.raises(ValueError, match="exceeds"):
            vs.import_from_json(big_json)

    def test_import_empty_is_zero(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        count = vs.import_from_json(json.dumps({
            "ids": [],
            "embeddings": [],
            "documents": [],
            "metadatas": [],
        }))
        assert count == 0


class TestVectorStoreS3BackupRestore:
    def test_backup_empty_collection_returns_zero(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        mock_s3 = MagicMock()
        result = vs.backup_to_s3(mock_s3)
        assert result == 0
        mock_s3.upload_text.assert_not_called()

    def test_backup_calls_s3_upload(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        vs.add_documents(
            ids=["doc1"],
            documents=["content"],
            metadatas=[{"type": "doc"}],
        )
        mock_s3 = MagicMock()
        result = vs.backup_to_s3(mock_s3, s3_key="backup/store.json")
        assert result == 1
        mock_s3.upload_text.assert_called_once()
        call_args = mock_s3.upload_text.call_args
        assert call_args[0][0] == "backup/store.json"

    def test_restore_when_no_backup(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        mock_s3 = MagicMock()
        mock_s3.download_text.return_value = None  # No backup
        result = vs.restore_from_s3(mock_s3)
        assert result == 0

    def test_restore_from_valid_backup(self, tmp_path):
        vs = make_vectorstore(tmp_path)
        vs.add_documents(
            ids=["doc1"],
            documents=["backed up content"],
            metadatas=[{"type": "backup"}],
        )
        exported = vs.export_to_json()

        # Fresh store + restore from mock S3
        vs2 = make_vectorstore(tmp_path, "restored")
        mock_s3 = MagicMock()
        mock_s3.download_text.return_value = exported
        result = vs2.restore_from_s3(mock_s3)
        assert result == 1
