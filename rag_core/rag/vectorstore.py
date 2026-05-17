"""ChromaDB vector store wrapper."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings as ChromaSettings

from rag_core.rag.embeddings import EmbeddingModel

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """A single search result from the vector store."""

    document_id: str
    content: str
    metadata: dict
    distance: float

    @property
    def similarity(self) -> float:
        """Convert distance to a 0-1 similarity score."""
        return max(0.0, 1.0 - self.distance)


class VectorStore:
    """Thin wrapper around a ChromaDB collection with persistent storage."""

    def __init__(
        self,
        persist_dir: str,
        collection_name: str,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        self._embedding = embedding_model or EmbeddingModel()
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "VectorStore ready — collection '%s' (%d documents)",
            collection_name,
            self._collection.count(),
        )

    @property
    def count(self) -> int:
        """Return the number of documents in the collection."""
        return self._collection.count()

    @property
    def collection_name(self) -> str:
        return self._collection.name

    def add_documents(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict] | None = None,
    ) -> None:
        """Add or upsert documents into the vector store."""
        embeddings = self._embedding.embed_texts(documents)
        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas or [{}] * len(ids),
        )
        logger.info("Upserted %d documents into vector store.", len(ids))

    def search(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.3,
        where: dict | None = None,
    ) -> list[SearchResult]:
        """Search for documents similar to *query*."""
        if self._collection.count() == 0:
            return []

        query_embedding = self._embedding.embed_query(query)
        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, self._collection.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        results = self._collection.query(**kwargs)

        hits: list[SearchResult] = []
        for i, doc_id in enumerate(results["ids"][0]):
            distance = results["distances"][0][i]
            result = SearchResult(
                document_id=doc_id,
                content=results["documents"][0][i],
                metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                distance=distance,
            )
            if result.similarity >= threshold:
                hits.append(result)

        return hits

    def delete_documents(self, ids: list[str]) -> None:
        """Remove documents by ID."""
        self._collection.delete(ids=ids)
        logger.info("Deleted %d documents from vector store.", len(ids))

    def delete_by_metadata(self, where: dict) -> None:
        """Delete all documents matching a metadata filter."""
        # ChromaDB doesn't support delete with where filter directly,
        # so we query first then delete by IDs
        results = self._collection.get(where=where, include=[])
        if results["ids"]:
            self._collection.delete(ids=results["ids"])
            logger.info("Deleted %d documents matching %s", len(results["ids"]), where)

    def get_document(self, doc_id: str) -> dict | None:
        """Get a single document by ID."""
        try:
            result = self._collection.get(
                ids=[doc_id], include=["documents", "metadatas"]
            )
            if result["ids"]:
                return {
                    "id": result["ids"][0],
                    "content": result["documents"][0] if result["documents"] else "",
                    "metadata": result["metadatas"][0] if result["metadatas"] else {},
                }
        except Exception:
            logger.exception("Failed to get document %s", doc_id)
        return None

    def list_documents(self, limit: int = 100) -> list[dict]:
        """List stored documents (IDs + metadata, no embeddings)."""
        result = self._collection.peek(limit=limit)
        docs = []
        for i, doc_id in enumerate(result["ids"]):
            docs.append({
                "id": doc_id,
                "metadata": result["metadatas"][i] if result["metadatas"] else {},
                "content_preview": (result["documents"][i] or "")[:200],
            })
        return docs
