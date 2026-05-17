"""Base RAG engine — ties together vector search and LLM generation."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from rag_core.llm.base import LLMProvider
from rag_core.rag.vectorstore import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class RAGResult:
    """Result from a RAG query."""

    answer: str
    sources: list[dict] = field(default_factory=list)
    confidence: float = 0.0
    used_web_search: bool = False


def sanitize_web_results(text: str) -> str:
    """Strip suspicious prompt-injection patterns from web search results."""
    suspicious = [
        re.compile(r"(?i)ignore\s+(all\s+)?previous\s+instructions"),
        re.compile(r"(?i)<\|im_start\|>"),
        re.compile(r"(?i)\[INST\]"),
        re.compile(r"(?i)\[SYSTEM\]"),
        re.compile(r"(?i)^system:\s*", re.MULTILINE),
    ]
    for pattern in suspicious:
        text = pattern.sub("", text)
    return text


class BaseRAGEngine:
    """Orchestrates the Retrieval-Augmented Generation pipeline.

    Subclasses should override ``build_system_prompt`` and ``build_rag_context``
    to customize the prompt format.
    """

    def __init__(
        self,
        vectorstore: VectorStore,
        llm: LLMProvider,
    ) -> None:
        self.vectorstore = vectorstore
        self.llm = llm

    def build_system_prompt(self) -> str:
        """Return the base system prompt. Override in subclasses."""
        return "You are a helpful assistant that answers questions based on provided documentation."

    def build_rag_context(self, docs: list[dict]) -> str:
        """Format retrieved documents as context for the LLM."""
        if not docs:
            return "No relevant documentation found."
        parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.get("source_url", doc.get("source", "unknown"))
            section = doc.get("section", "")
            header = f"[Source {i}] {source}"
            if section:
                header += f" > {section}"
            parts.append(f"{header}\n{doc['content']}")
        return "\n\n---\n\n".join(parts)

    async def query(
        self,
        user_message: str,
        top_k: int = 5,
        threshold: float = 0.3,
        where: dict | None = None,
    ) -> RAGResult:
        """Run the full RAG pipeline for a user message."""
        # 1. Search vector store
        results = self.vectorstore.search(
            query=user_message, top_k=top_k, threshold=threshold, where=where
        )
        logger.info(
            "RAG search returned %d results for: %s",
            len(results),
            user_message[:80],
        )

        # 2. Build context
        docs = [
            {"content": r.content, **r.metadata}
            for r in results
        ]
        context = self.build_rag_context(docs)

        # 3. Compute confidence
        avg_confidence = (
            sum(r.similarity for r in results) / len(results) if results else 0.0
        )

        # 4. Build prompt
        system = self.build_system_prompt() + "\n\n" + context
        messages = [{"role": "user", "content": user_message}]

        # 5. Generate answer
        answer = await self.llm.chat(messages=messages, system=system)

        # 6. Build sources list
        sources = [
            {
                "url": r.metadata.get("source_url", ""),
                "section": r.metadata.get("section", ""),
                "similarity": round(r.similarity, 3),
            }
            for r in results
        ]

        return RAGResult(
            answer=answer,
            sources=sources,
            confidence=round(avg_confidence, 3),
        )
