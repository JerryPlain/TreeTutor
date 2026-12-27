"""A small client for any OpenAI-compatible chat server, such as vLLM."""

from __future__ import annotations

import asyncio
import os
import random
import re
from typing import Protocol

import httpx


class LLMError(Exception):
    """No usable answer from the server. It is raised, never written into a tree as if it were an answer."""


class Incomplete(LLMError):
    """The server answered, but every answer was cut off or empty."""


class Chat(Protocol):
    async def chat(
        self, messages: list[dict], n: int = 1, temperature: float = 0.0, max_tokens: int = 1024
    ) -> list[str]: ...


class ChatClient:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, max_concurrency: int = 64,
                 timeout: float = 600.0, retries: int = 5):  # fmt: skip
        self.model = model
        self.retries = retries
        self._slots = asyncio.Semaphore(max_concurrency)
        key = api_key or os.environ.get("VERDICTTREE_API_KEY", "EMPTY")
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {key}"},
            timeout=timeout,
            limits=httpx.Limits(max_connections=max_concurrency),
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def chat(
        self, messages: list[dict], n: int = 1, temperature: float = 0.0, max_tokens: int = 1024
    ) -> list[str]:
        """Return up to ``n`` completions. Those cut off at ``max_tokens`` are left out: half a step is not a step."""
        body = {"model": self.model, "messages": messages, "n": n, "temperature": temperature, "max_tokens": max_tokens}
        async with self._slots:
            reply = await self._post(body)
        texts = [c["message"].get("content") or "" for c in reply["choices"] if c.get("finish_reason") != "length"]
        texts = [text for text in map(without_thoughts, texts) if text]
        if not texts:
            raise Incomplete(f"no complete answer within {max_tokens} tokens")
        return texts

    async def _post(self, body: dict) -> dict:
        problem = ""
        for attempt in range(self.retries):
            if attempt:
                await asyncio.sleep(min(30, 2**attempt) * random.uniform(0.5, 1.0))
            try:
                response = await self._http.post("chat/completions", json=body)
            except httpx.TransportError as error:
                problem = f"{type(error).__name__}: {error}"
                continue
            if response.status_code == 200:
                return response.json()
            problem = f"HTTP {response.status_code}: {response.text[:300]}"
            if response.status_code < 500 and response.status_code not in (408, 429):
                break  # the request itself is wrong; sending it again will not help
        raise LLMError(f"{self.model}: {problem}")


def without_thoughts(text: str) -> str:
    """Drop the ``<think>...</think>`` part of a reasoning model's answer."""
    return re.sub(r"^.*</think>", "", text, flags=re.DOTALL).strip()
