"""ChromaDB vector store wrapper."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rag_core.storage.s3 import S3Storage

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
        """Add or upsert documents into the vector store.

        Security: metadatas default to None (not empty dicts) because ChromaDB
        rejects empty metadata dicts in current versions.
        """
        embeddings = self._embedding.embed_texts(documents)
        # Use None for missing metadata — ChromaDB rejects empty dicts
        effective_metadatas = metadatas if metadatas else None
        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=effective_metadatas,
        )
        logger.info("Upserted %d documents into vector store.", len(ids))

    def search(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.25,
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

        total_candidates = len(results["ids"][0])
        if total_candidates > 0 and not hits:
            best_sim = max(
                (1.0 - results["distances"][0][i])
                for i in range(total_candidates)
            )
            logger.info(
                "All %d candidates below threshold %.2f (best similarity: %.3f)",
                total_candidates, threshold, best_sim,
            )
        elif hits:
            logger.debug(
                "Search: %d/%d candidates passed threshold %.2f",
                len(hits), total_candidates, threshold,
            )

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

    def export_to_json(self) -> str:
        """Export the entire collection (including embeddings) as a compact JSON string.

        Embeddings are serialised as plain Python lists so the result is
        JSON-serialisable regardless of the underlying numpy array type.
        """
        count = self._collection.count()
        if count == 0:
            return json.dumps({"ids": [], "embeddings": [], "documents": [], "metadatas": []})

        all_ids: list[str] = []
        all_embeddings: list = []
        all_documents: list[str] = []
        all_metadatas: list[dict] = []
        page_size = 500
        offset = 0

        while offset < count:
            data = self._collection.get(
                include=["embeddings", "documents", "metadatas"],
                limit=page_size,
                offset=offset,
            )
            if not data["ids"]:
                break
            all_ids.extend(data["ids"])
            embs = data["embeddings"]
            try:
                import numpy as np
                if isinstance(embs, np.ndarray):
                    embs = embs.tolist()
                elif embs and hasattr(embs[0], "tolist"):
                    embs = [e.tolist() for e in embs]
            except (ImportError, TypeError, IndexError):
                pass
            all_embeddings.extend(embs)
            all_documents.extend(data["documents"])
            all_metadatas.extend(data["metadatas"])
            offset += len(data["ids"])

        payload = {
            "ids": all_ids,
            "embeddings": all_embeddings,
            "documents": all_documents,
            "metadatas": all_metadatas,
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    # Maximum number of documents that can be imported in a single call.
    # Security: prevents unbounded memory exhaustion from malicious/corrupt backups.
    _MAX_IMPORT_DOCS = 1_000_000

    def import_from_json(self, json_str: str) -> int:
        """Restore collection data from a JSON string produced by :meth:`export_to_json`.

        Returns the number of documents imported. Existing documents with
        the same IDs are overwritten (upsert semantics).

        Security: validates schema and document count before processing to
        prevent memory exhaustion from crafted payloads.
        """
        data = json.loads(json_str)

        # Security: validate that the expected keys are present
        required_keys = {"ids", "embeddings", "documents", "metadatas"}
        if not isinstance(data, dict) or not required_keys.issubset(data.keys()):
            raise ValueError(
                f"Invalid vectorstore JSON: expected keys {required_keys}, "
                f"got {set(data.keys()) if isinstance(data, dict) else type(data)}"
            )

        ids = data["ids"]
        if not ids:
            return 0

        # Security: prevent unbounded memory allocation from large imports
        if len(ids) > self._MAX_IMPORT_DOCS:
            raise ValueError(
                f"Import rejected: {len(ids):,} documents exceeds the "
                f"maximum of {self._MAX_IMPORT_DOCS:,}"
            )

        # Security: all arrays must have the same length
        for key in ("embeddings", "documents", "metadatas"):
            if len(data[key]) != len(ids):
                raise ValueError(
                    f"Import data mismatch: 'ids' has {len(ids)} entries but "
                    f"'{key}' has {len(data[key])}"
                )

        batch_size = 100
        for i in range(0, len(ids), batch_size):
            end = min(i + batch_size, len(ids))
            self._collection.upsert(
                ids=ids[i:end],
                embeddings=data["embeddings"][i:end],
                documents=data["documents"][i:end],
                metadatas=data["metadatas"][i:end],
            )
        logger.info("Imported %d documents into collection '%s'", len(ids), self._collection.name)
        return len(ids)

    def backup_to_s3(self, s3_storage: "S3Storage", s3_key: str = "chroma/vectorstore.json") -> int:
        """Export the collection and upload it to S3.

        Returns the number of documents backed up (0 if the collection is empty).
        """
        count = self._collection.count()
        if count == 0:
            logger.debug("VectorStore backup skipped — collection is empty")
            return 0
        payload = self.export_to_json()
        s3_storage.upload_text(s3_key, payload, content_type="application/json")
        logger.info("VectorStore backed up %d chunks to S3 key '%s'", count, s3_key)
        return count

    def restore_from_s3(self, s3_storage: "S3Storage", s3_key: str = "chroma/vectorstore.json") -> int:
        """Download a collection backup from S3 and import it.

        Returns the number of documents restored (0 if no backup exists).
        """
        text = s3_storage.download_text(s3_key)
        if not text:
            logger.info("No ChromaDB backup found at S3 key '%s'", s3_key)
            return 0
        count = self.import_from_json(text)
        logger.info("VectorStore restored %d chunks from S3 key '%s'", count, s3_key)
        return count
