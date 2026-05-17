"""LLM Router — failover chain across multiple providers."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

from rag_core.llm.base import LLMProvider

logger = logging.getLogger(__name__)


class AllProvidersFailedError(Exception):
    """Raised when every provider in the chain has failed."""


class LLMRouter(LLMProvider):
    """Routes requests through an ordered chain of LLM providers with automatic failover.

    The first provider in the chain is the primary; subsequent ones are
    tried in order if the primary fails.
    """

    def __init__(self, chain: list[LLMProvider]) -> None:
        if not chain:
            raise ValueError("LLMRouter requires at least one provider in the chain")
        self._chain = chain

    @property
    def name(self) -> str:
        names = ", ".join(p.name for p in self._chain)
        return f"router[{names}]"

    @property
    def chain(self) -> list[LLMProvider]:
        return list(self._chain)

    async def chat(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> str:
        errors: list[str] = []
        for provider in self._chain:
            try:
                response = await provider.chat(messages, system=system)
                logger.info("Provider %s responded successfully", provider.name)
                return response
            except Exception as e:
                logger.warning("Provider %s failed: %s — trying next…", provider.name, e)
                errors.append(f"{provider.name}: {e}")
                continue
        raise AllProvidersFailedError(
            f"All {len(self._chain)} LLM providers in the chain failed:\n"
            + "\n".join(f"  • {err}" for err in errors)
        )

    async def stream(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> AsyncIterator[str]:
        errors: list[str] = []
        for provider in self._chain:
            try:
                async for token in provider.stream(messages, system=system):
                    yield token
                logger.info("Provider %s streamed successfully", provider.name)
                return
            except Exception as e:
                logger.warning("Provider %s stream failed: %s — trying next…", provider.name, e)
                errors.append(f"{provider.name}: {e}")
                continue
        raise AllProvidersFailedError(
            f"All {len(self._chain)} LLM providers in the chain failed (stream):\n"
            + "\n".join(f"  • {err}" for err in errors)
        )

    async def health_check(self) -> bool:
        """Return True if at least one provider in the chain is healthy."""
        for provider in self._chain:
            try:
                if await provider.health_check():
                    return True
            except Exception:
                continue
        return False
