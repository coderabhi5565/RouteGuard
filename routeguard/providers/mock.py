"""In-process provider that fakes OpenAI responses so the gateway runs with no API keys."""

import asyncio
import random
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from routeguard.config import FailureMode
from routeguard.providers.base import (
    Completion,
    InvalidResponse,
    ProviderClientError,
    ProviderError,
    ProviderRateLimited,
    ProviderServerError,
    ProviderTimeout,
)
from routeguard.schemas import ChatRequest

Sleep = Callable[[float], Awaitable[None]]


def _error_for(mode: FailureMode) -> ProviderError:
    if mode == "timeout":
        return ProviderTimeout("mock timeout")
    if mode == "rate_limited":
        return ProviderRateLimited("mock rate limited", status_code=429)
    if mode == "server_error":
        return ProviderServerError("mock server error", status_code=503)
    if mode == "client_error":
        return ProviderClientError("mock client error", status_code=400)
    # "empty" and "malformed" are both surfaced as an invalid response on complete().
    return InvalidResponse(f"mock {mode} response")


def _tokens(request: ChatRequest, content: str) -> tuple[int, int]:
    # Rough estimate: ~4 characters per token, never zero.
    return max(1, len(request.prompt_text()) // 4), max(1, len(content) // 4)


def _chunk(
    meta: dict[str, Any],
    delta: dict[str, Any],
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    chunk: dict[str, Any] = {
        **meta,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


class MockProvider:
    def __init__(
        self,
        name: str,
        latency_ms: float = 0.0,
        failure_rate: float = 0.0,
        failure_mode: FailureMode = "server_error",
        rng: random.Random | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self.name = name
        self.latency_ms = latency_ms
        self.failure_rate = failure_rate
        self.failure_mode = failure_mode
        self._rng = rng if rng is not None else random.Random()
        self._sleep = sleep

    async def _simulate(self) -> FailureMode | None:
        """Apply latency, then decide whether this call fails. Returns the failure mode or None."""
        if self.latency_ms:
            await self._sleep(self.latency_ms / 1000)
        if self._rng.random() < self.failure_rate:
            return self.failure_mode
        return None

    def _reply(self, model: str) -> str:
        # Deliberately does not echo the prompt.
        return f"Mock reply from {self.name} ({model})."

    async def complete(self, request: ChatRequest, model: str) -> Completion:
        mode = await self._simulate()
        if mode is not None:
            raise _error_for(mode)

        content = self._reply(model)
        prompt_tokens, completion_tokens = _tokens(request, content)
        body = {
            "id": f"mock-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        return Completion(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            body=body,
        )

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[dict[str, Any]]:
        mode = await self._simulate()
        if mode is not None and mode != "empty":
            raise _error_for(mode)

        meta = {
            "id": f"mock-{uuid.uuid4().hex}",
            "created": int(time.time()),
            "model": model,
        }
        yield _chunk(meta, {"role": "assistant"})

        if mode == "empty":
            yield _chunk(meta, {}, finish_reason="stop")
            return

        content = self._reply(model)
        # Split on spaces and re-add them so the pieces join back to exactly `content`.
        words = content.split(" ")
        for i, word in enumerate(words):
            piece = word + " " if i < len(words) - 1 else word
            yield _chunk(meta, {"content": piece})

        prompt_tokens, completion_tokens = _tokens(request, content)
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        yield _chunk(meta, {}, finish_reason="stop", usage=usage)
