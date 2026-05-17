"""Tests for EmbeddingModel — mocked sentence-transformers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import numpy as np

from rag_core.rag.embeddings import EmbeddingModel


def make_embedding_model(model_name="all-MiniLM-L6-v2"):
    """Create an EmbeddingModel with a mocked SentenceTransformer."""
    with patch("rag_core.rag.embeddings.SentenceTransformer") as mock_st:
        mock_model_instance = MagicMock()
        mock_st.return_value = mock_model_instance
        em = EmbeddingModel(model_name=model_name)
        # Return the mock class so tests can configure it
        return em, mock_st, mock_model_instance


class TestEmbeddingModel:
    def test_model_name_stored(self):
        em = EmbeddingModel("my-model")
        assert em._model_name == "my-model"

    def test_model_lazy_loaded(self):
        with patch("rag_core.rag.embeddings.SentenceTransformer") as mock_st:
            mock_st.return_value = MagicMock()
            em = EmbeddingModel("lazy-model")
            # Model should NOT be loaded at construction time
            mock_st.assert_not_called()

    def test_model_loaded_on_first_embed(self):
        with patch("rag_core.rag.embeddings.SentenceTransformer") as mock_st:
            mock_instance = MagicMock()
            mock_instance.encode.return_value = np.array([[0.1, 0.2, 0.3]])
            mock_st.return_value = mock_instance

            em = EmbeddingModel("test-model")
            em.embed_texts(["hello"])
            mock_st.assert_called_once_with("test-model")

    def test_model_loaded_only_once(self):
        with patch("rag_core.rag.embeddings.SentenceTransformer") as mock_st:
            mock_instance = MagicMock()
            mock_instance.encode.return_value = np.array([[0.1, 0.2]])
            mock_st.return_value = mock_instance

            em = EmbeddingModel("test-model")
            em.embed_texts(["a"])
            em.embed_texts(["b"])
            em.embed_query("c")
            # Should only call SentenceTransformer constructor once
            mock_st.assert_called_once()

    def test_embed_texts_returns_list_of_lists(self):
        with patch("rag_core.rag.embeddings.SentenceTransformer") as mock_st:
            mock_instance = MagicMock()
            mock_instance.encode.return_value = np.array([
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
            ])
            mock_st.return_value = mock_instance

            em = EmbeddingModel()
            result = em.embed_texts(["text1", "text2"])

        assert isinstance(result, list)
        assert len(result) == 2
        assert isinstance(result[0], list)
        assert isinstance(result[0][0], float)

    def test_embed_query_returns_single_vector(self):
        with patch("rag_core.rag.embeddings.SentenceTransformer") as mock_st:
            mock_instance = MagicMock()
            mock_instance.encode.return_value = np.array([[0.1, 0.2, 0.3]])
            mock_st.return_value = mock_instance

            em = EmbeddingModel()
            result = em.embed_query("a single query")

        assert isinstance(result, list)
        # Should be a single vector (list of floats), not a list of lists
        assert isinstance(result[0], float)

    def test_embed_texts_passes_show_progress_bar_false(self):
        with patch("rag_core.rag.embeddings.SentenceTransformer") as mock_st:
            mock_instance = MagicMock()
            mock_instance.encode.return_value = np.array([[0.1]])
            mock_st.return_value = mock_instance

            em = EmbeddingModel()
            em.embed_texts(["text"])

        call_kwargs = mock_instance.encode.call_args[1]
        assert call_kwargs.get("show_progress_bar") is False

    def test_default_model_name(self):
        em = EmbeddingModel()
        assert em._model_name == "all-MiniLM-L6-v2"

    def test_embed_empty_list(self):
        with patch("rag_core.rag.embeddings.SentenceTransformer") as mock_st:
            mock_instance = MagicMock()
            mock_instance.encode.return_value = np.array([]).reshape(0, 3)
            mock_st.return_value = mock_instance

            em = EmbeddingModel()
            result = em.embed_texts([])
        assert result == []
