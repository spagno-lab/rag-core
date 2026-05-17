"""Abstract base class for LLM providers."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

logger = logging.getLogger(__name__)


class LLMProvider(ABC):
    """Common interface that every LLM backend must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier, e.g. 'anthropic/claude-opus-4-6'."""

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> str:
        """Send a list of messages and return the full assistant reply."""

    @abstractmethod
    async def stream(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream the assistant reply token-by-token."""
        yield ""  # pragma: no cover

    async def health_check(self) -> bool:
        """Return True if the provider is reachable. Override for real checks."""
        return True
