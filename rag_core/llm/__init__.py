"""LLM providers with failover routing."""

from rag_core.llm.base import LLMProvider
from rag_core.llm.copilot import CopilotProvider
from rag_core.llm.factory import create_client, create_router
from rag_core.llm.lmstudio import LMStudioProvider
from rag_core.llm.ollama import OllamaProvider
from rag_core.llm.router import AllProvidersFailedError, LLMRouter

__all__ = [
    "AllProvidersFailedError",
    "CopilotProvider",
    "LLMProvider",
    "LLMRouter",
    "LMStudioProvider",
    "OllamaProvider",
    "create_client",
    "create_router",
]
