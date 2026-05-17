"""Base RAG engine — ties together vector search and LLM generation."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from rag_core.llm.base import LLMProvider
from rag_core.rag.vectorstore import VectorStore
from rag_core.security import truncate_input

# Bounds for query inputs
_MAX_USER_MESSAGE_LEN = 4000
_MAX_HISTORY_MESSAGES = 20

logger = logging.getLogger(__name__)


@dataclass
class RAGResult:
    """Result from a RAG query."""

    answer: str
    sources: list[dict] = field(default_factory=list)
    confidence: float = 0.0
    used_web_search: bool = False
    extra: dict = field(default_factory=dict)


def sanitize_web_results(text: str) -> str:
    """Strip suspicious prompt-injection patterns from web search results.

    Security: web search results are untrusted content that could contain
    adversarial instructions trying to hijack the LLM's behaviour. These
    patterns are commonly used in prompt injection attacks.
    """
    suspicious = [
        re.compile(r"(?i)ignore\s+(all\s+)?previous\s+instructions"),
        re.compile(r"(?i)<\|im_start\|>"),
        re.compile(r"(?i)\[INST\]"),
        re.compile(r"(?i)\[SYSTEM\]"),
        re.compile(r"(?i)^system:\s*", re.MULTILINE),
        re.compile(r"(?i)<\|system\|>"),
        re.compile(r"(?i)<\|user\|>"),
        re.compile(r"(?i)<\|assistant\|>"),
        re.compile(r"(?i)\bDAN\b.*?mode"),  # "Do Anything Now" jailbreak pattern
    ]
    for pattern in suspicious:
        text = pattern.sub("", text)
    return text


@dataclass
class ChatMessage:
    """A single chat message in a conversation."""

    role: str
    content: str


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

    def build_history_messages(
        self, history: list[ChatMessage | dict] | None
    ) -> list[dict[str, str]]:
        """Convert history into a list of message dicts for the LLM.

        Accepts both :class:`ChatMessage` objects and plain dicts.
        Keeps the last 10 messages to avoid excessive context.
        """
        if not history:
            return []
        messages: list[dict[str, str]] = []
        for msg in history[-10:]:
            if isinstance(msg, dict):
                messages.append({"role": msg["role"], "content": msg["content"]})
            else:
                messages.append({"role": msg.role, "content": msg.content})
        return messages

    async def query(
        self,
        user_message: str,
        *,
        history: list[ChatMessage | dict] | None = None,
        top_k: int = 5,
        threshold: float = 0.3,
        where: dict | None = None,
        user_id: int = 0,
        **kwargs: Any,
    ) -> RAGResult:
        """Run the full RAG pipeline for a user message.

        Args:
            user_message: The user's question.
            history: Optional conversation history for context.
            top_k: Number of documents to retrieve.
            threshold: Minimum similarity threshold.
            where: Optional metadata filter for vector search.
            user_id: ID of the requesting user (for rate limiting etc.).
            **kwargs: Subclass-specific arguments.
        """
        # Security: truncate user message to prevent prompt inflation / resource exhaustion
        user_message = truncate_input(user_message, _MAX_USER_MESSAGE_LEN)

        # Security: clamp search parameters to safe bounds
        top_k = max(1, min(top_k, 50))
        threshold = max(0.0, min(threshold, 1.0))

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

        # 4. Build prompt with history
        system = self.build_system_prompt() + "\n\n" + context
        messages = self.build_history_messages(history)
        messages.append({"role": "user", "content": user_message})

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
