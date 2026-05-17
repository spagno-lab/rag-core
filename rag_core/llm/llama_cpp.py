"""llama.cpp LLM provider — OpenAI-compatible server."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

import httpx

from rag_core.llm.base import LLMProvider

logger = logging.getLogger(__name__)


class LlamaCppProvider(LLMProvider):
    """LLM provider for llama.cpp server.

    Communicates via the OpenAI-compatible ``/v1/chat/completions`` endpoint.
    No API key required for local deployments.
    """

    def __init__(self, base_url: str = "http://localhost:8080", model: str = "default", disable_thinking: bool = True) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._disable_thinking = disable_thinking

    @property
    def name(self) -> str:
        return f"llama_cpp/{self._model}"

    def _build_payload(
        self,
        messages: list[dict[str, str]],
        system: str | None,
        stream: bool,
    ) -> dict:
        msgs = list(messages)
        if system:
            msgs = [{"role": "system", "content": system}] + msgs
        payload = {"model": self._model, "messages": msgs, "stream": stream}
        # Disable thinking/reasoning for Qwen3 and similar models
        # This prevents generation of hidden <think> tokens that waste time
        if self._disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    async def chat(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> str:
        payload = self._build_payload(messages, system, stream=False)
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{self._base_url}/v1/chat/completions", json=payload
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    async def stream(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> AsyncIterator[str]:
        payload = self._build_payload(messages, system, stream=True)
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST", f"{self._base_url}/v1/chat/completions", json=payload
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        delta = chunk["choices"][0].get("delta", {})
                        token = delta.get("content", "")
                        if token:
                            yield token
                    except (json.JSONDecodeError, KeyError, IndexError):
                        logger.warning("llama.cpp: bad SSE chunk: %s", data_str[:120])

    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self._base_url}/health")
                return resp.status_code == 200
        except Exception:
            return False
