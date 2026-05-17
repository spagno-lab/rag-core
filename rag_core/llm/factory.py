"""Factory functions to instantiate LLM providers and the failover router."""

from __future__ import annotations

import json
import logging
import os

from rag_core.llm.base import LLMProvider
from rag_core.llm.router import LLMRouter

logger = logging.getLogger(__name__)

_DEFAULT_CHAIN = '[{"provider":"llama_cpp","model":"default","base_url":"http://localhost:8080"}]'


def create_client(provider: str, model: str, base_url: str | None = None) -> LLMProvider:
    """Instantiate a single LLM provider by name.

    Args:
        provider: Provider type (``anthropic``, ``llama_cpp``, ``openai``,
                  ``copilot``, ``lmstudio``, ``ollama``).
        model: Model identifier to use.
        base_url: Optional base URL for HTTP-based providers.

    Returns:
        An :class:`LLMProvider` instance.
    """
    provider = provider.lower()

    if provider == "anthropic":
        from rag_core.llm.anthropic import AnthropicProvider
        return AnthropicProvider(model=model)

    elif provider == "llama_cpp":
        from rag_core.llm.llama_cpp import LlamaCppProvider
        return LlamaCppProvider(
            base_url=base_url or "http://localhost:8080",
            model=model,
        )

    elif provider == "openai":
        from rag_core.llm.openai import OpenAIProvider
        return OpenAIProvider(model=model, base_url=base_url)

    elif provider == "copilot":
        from rag_core.llm.copilot import CopilotProvider
        return CopilotProvider(
            base_url=base_url or "https://api.githubcopilot.com",
            model=model,
        )

    elif provider == "lmstudio":
        from rag_core.llm.lmstudio import LMStudioProvider
        return LMStudioProvider(
            base_url=base_url or "http://localhost:1234",
            model=model,
        )

    elif provider == "ollama":
        from rag_core.llm.ollama import OllamaProvider
        return OllamaProvider(
            base_url=base_url or "http://localhost:11434",
            model=model,
        )

    else:
        raise ValueError(
            f"Unknown LLM provider: '{provider}'. "
            f"Valid options: anthropic, llama_cpp, openai, copilot, lmstudio, ollama"
        )


def create_router(chain_config: list[dict] | None = None) -> LLMRouter:
    """Build an :class:`LLMRouter` from a chain configuration list.

    Each entry in *chain_config* must have at least ``provider`` and
    ``model`` keys, with an optional ``base_url``.

    If *chain_config* is ``None`` the ``LLM_CHAIN`` environment variable
    is parsed (JSON array).
    """
    if chain_config is None:
        raw = os.environ.get("LLM_CHAIN", _DEFAULT_CHAIN)
        try:
            chain_config = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"LLM_CHAIN is not valid JSON: {exc}") from exc

    clients: list[LLMProvider] = []
    for entry in chain_config:
        prov = entry.get("provider")
        model = entry.get("model")
        if not prov or not model:
            raise ValueError(f"Each chain entry needs 'provider' and 'model': {entry}")
        client = create_client(prov, model, entry.get("base_url"))
        clients.append(client)
        logger.info("Chain: added %s", client.name)

    router = LLMRouter(clients)
    logger.info("LLM router ready with %d providers", len(clients))
    return router
