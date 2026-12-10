"""Generic adapter for providers that expose an OpenAI-compatible /chat/completions endpoint."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from routeguard.providers.base import (
    Completion,
    InvalidResponse,
    ProviderClientError,
    ProviderConnectionError,
    ProviderError,
    ProviderRateLimited,
    ProviderRejected,
    ProviderServerError,
    ProviderTimeout,
)
from routeguard.schemas import ChatRequest
from routeguard.validation import parse_completion


class OpenAICompatProvider:
    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        timeout_s: float,
        client: httpx.AsyncClient,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._api_key = api_key
        self._client = client
        self._extra_headers = dict(extra_headers or {})
        self._url = f"{self.base_url}/chat/completions"

    def __repr__(self) -> str:
        return f"OpenAICompatProvider(name={self.name!r}, base_url={self.base_url!r})"

    async def complete(self, request: ChatRequest, model: str) -> Completion:
        body = self._body(request, model, stream=False)
        try:
            # httpx's timeout is per network phase, so a slow-dripping upstream could outlast
            # timeout_s; this total deadline covers the POST and the body read together.
            async with asyncio.timeout(self.timeout_s):
                resp = await self._client.post(
                    self._url, headers=self._headers(), json=body, timeout=self.timeout_s
                )
        except TimeoutError:
            raise ProviderTimeout(f"{self.name} timed out") from None
        except httpx.TimeoutException:
            raise ProviderTimeout(f"{self.name} timed out") from None
        except httpx.TransportError:
            raise ProviderConnectionError(f"{self.name} connection failed") from None
        if resp.status_code >= 400:
            raise self._status_error(resp.status_code)
        try:
            data = resp.json()
        except ValueError:
            raise InvalidResponse(f"{self.name} returned a non-JSON body") from None
        return parse_completion(data)

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[dict[str, Any]]:
        body = self._body(request, model, stream=True)
        # No total deadline here on purpose: long streams are legitimate, so timeout_s is per read.
        try:
            async with self._client.stream(
                "POST", self._url, headers=self._headers(), json=body, timeout=self.timeout_s
            ) as resp:
                # Check the status before yielding so a failed upstream never looks like a
                # partial stream to the caller.
                if resp.status_code >= 400:
                    await resp.aread()
                    raise self._status_error(resp.status_code)
                async for line in resp.aiter_lines():
                    payload = _sse_data(line)
                    if payload is None:
                        continue
                    if payload == "[DONE]":
                        return
                    yield _parse_chunk(self.name, payload)
        except httpx.TimeoutException:
            raise ProviderTimeout(f"{self.name} timed out") from None
        except httpx.TransportError:
            raise ProviderConnectionError(f"{self.name} connection failed") from None

    def _headers(self) -> dict[str, str]:
        # Extra headers go first so they cannot override auth or content type.
        return {
            **self._extra_headers,
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _body(self, request: ChatRequest, model: str, *, stream: bool) -> dict[str, Any]:
        body = request.provider_payload(model)
        body["stream"] = stream
        if not stream:
            body.pop("stream_options", None)
        return body

    def _status_error(self, status: int) -> ProviderError:
        # The message names only the status: upstream bodies may echo the prompt.
        message = f"{self.name} returned HTTP {status}"
        if status == 429:
            return ProviderRateLimited(message, status_code=status)
        if status >= 500:
            return ProviderServerError(message, status_code=status)
        if status in ProviderRejected.STATUSES:
            return ProviderRejected(message, status_code=status)
        return ProviderClientError(message, status_code=status)


def _sse_data(line: str) -> str | None:
    """Payload of a `data:` line, or None for blank lines, comments and other SSE fields."""
    # Blank lines separate events; lines starting with ":" are keep-alive comments.
    if not line.startswith("data:"):
        return None
    return line[len("data:") :].strip()


def _parse_chunk(name: str, payload: str) -> dict[str, Any]:
    try:
        chunk = json.loads(payload)
    except json.JSONDecodeError:
        raise InvalidResponse(f"{name} sent a malformed stream chunk") from None
    if not isinstance(chunk, dict):
        raise InvalidResponse(f"{name} sent a malformed stream chunk")
    # Some providers (e.g. OpenRouter) report upstream failures mid-stream with HTTP 200.
    if "error" in chunk:
        raise ProviderServerError(f"{name} reported an error inside the stream")
    return chunk
