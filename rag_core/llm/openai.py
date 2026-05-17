"""OpenAI-compatible LLM provider."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator

import openai

from rag_core.llm.base import LLMProvider

logger = logging.getLogger(__name__)


class OpenAIProvider(LLMProvider):
    """LLM provider using the official OpenAI Python SDK.

    Works with any OpenAI-compatible endpoint. Reads ``OPENAI_API_KEY``
    from the environment.
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self._model = model
        key = api_key or os.environ.get("OPENAI_API_KEY", "")
        kwargs: dict = {"api_key": key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = openai.AsyncOpenAI(**kwargs)

    @property
    def name(self) -> str:
        return f"openai/{self._model}"

    def _build_messages(
        self,
        messages: list[dict[str, str]],
        system: str | None,
    ) -> list[dict[str, str]]:
        msgs = list(messages)
        if system:
            msgs = [{"role": "system", "content": system}] + msgs
        return msgs

    async def chat(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> str:
        msgs = self._build_messages(messages, system)
        response = await self.client.chat.completions.create(
            model=self._model,
            messages=msgs,
            max_tokens=4096,
        )
        return response.choices[0].message.content or ""

    async def stream(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> AsyncIterator[str]:
        msgs = self._build_messages(messages, system)
        stream = await self.client.chat.completions.create(
            model=self._model,
            messages=msgs,
            max_tokens=4096,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content
