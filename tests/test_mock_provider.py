import random
from typing import Any

import pytest

from routeguard.providers.base import (
    InvalidResponse,
    ProviderClientError,
    ProviderError,
    ProviderRateLimited,
    ProviderServerError,
    ProviderTimeout,
)
from routeguard.providers.mock import MockProvider
from routeguard.schemas import ChatRequest

PROMPT = "Summarize the quarterly zebra migration report please"
MODEL = "mock-small"
EXPECTED_REPLY = "Mock reply from mock_test (mock-small)."


class FakeSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def _request(text: str = PROMPT) -> ChatRequest:
    return ChatRequest.model_validate(
        {"model": "auto", "messages": [{"role": "user", "content": text}]}
    )


def _provider(**kwargs: Any) -> tuple[MockProvider, FakeSleep]:
    sleep = FakeSleep()
    return MockProvider("mock_test", sleep=sleep, **kwargs), sleep


async def _collect(provider: MockProvider) -> list[dict[str, Any]]:
    return [chunk async for chunk in provider.stream(_request(), MODEL)]


async def test_success_body_shape():
    provider, _ = _provider()
    result = await provider.complete(_request(), MODEL)

    body = result.body
    assert body["id"].startswith("mock-")
    assert body["object"] == "chat.completion"
    assert isinstance(body["created"], int)
    assert body["model"] == MODEL
    assert len(body["choices"]) == 1
    choice = body["choices"][0]
    assert choice["index"] == 0
    assert choice["message"] == {"role": "assistant", "content": EXPECTED_REPLY}
    assert choice["finish_reason"] == "stop"
    assert result.content == EXPECTED_REPLY


async def test_token_counts_match_usage():
    provider, _ = _provider()
    result = await provider.complete(_request(), MODEL)

    assert result.prompt_tokens == len(PROMPT) // 4
    assert result.completion_tokens == len(EXPECTED_REPLY) // 4
    assert result.body["usage"] == {
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.prompt_tokens + result.completion_tokens,
    }


async def test_token_counts_never_zero():
    provider, _ = _provider()
    result = await provider.complete(_request(""), MODEL)

    assert result.prompt_tokens == 1
    assert result.completion_tokens >= 1


async def test_content_does_not_echo_prompt():
    provider, _ = _provider()
    result = await provider.complete(_request(), MODEL)

    assert "zebra" not in result.content
    assert PROMPT not in result.content


async def test_latency_uses_injected_sleep():
    provider, sleep = _provider(latency_ms=50)
    await provider.complete(_request(), MODEL)
    assert sleep.delays == [0.05]


async def test_zero_latency_does_not_sleep():
    provider, sleep = _provider(latency_ms=0)
    await provider.complete(_request(), MODEL)
    assert sleep.delays == []


@pytest.mark.parametrize(
    ("mode", "error_type", "status"),
    [
        ("timeout", ProviderTimeout, None),
        ("rate_limited", ProviderRateLimited, 429),
        ("server_error", ProviderServerError, 503),
        ("client_error", ProviderClientError, 400),
        ("empty", InvalidResponse, None),
        ("malformed", InvalidResponse, None),
    ],
)
async def test_complete_failure_modes(mode, error_type, status):
    provider, _ = _provider(failure_rate=1.0, failure_mode=mode)
    with pytest.raises(error_type) as excinfo:
        await provider.complete(_request(), MODEL)
    assert excinfo.value.status_code == status


@pytest.mark.parametrize(
    ("mode", "error_type"),
    [
        ("timeout", ProviderTimeout),
        ("rate_limited", ProviderRateLimited),
        ("server_error", ProviderServerError),
        ("client_error", ProviderClientError),
        ("malformed", InvalidResponse),
    ],
)
async def test_stream_failure_modes_raise_before_any_chunk(mode, error_type):
    provider, _ = _provider(failure_rate=1.0, failure_mode=mode)
    chunks: list[dict[str, Any]] = []
    with pytest.raises(error_type):
        async for chunk in provider.stream(_request(), MODEL):
            chunks.append(chunk)
    assert chunks == []


async def test_stream_empty_mode_yields_no_content():
    provider, _ = _provider(failure_rate=1.0, failure_mode="empty")
    chunks = await _collect(provider)

    assert len(chunks) == 2
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert chunks[-1]["choices"][0]["delta"] == {}
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert all("content" not in c["choices"][0]["delta"] for c in chunks)


async def test_zero_failure_rate_never_fails():
    provider, _ = _provider(failure_rate=0.0, failure_mode="timeout", rng=random.Random(1))
    for _ in range(100):
        await provider.complete(_request(), MODEL)
        await _collect(provider)


async def test_half_failure_rate_is_roughly_half():
    provider, _ = _provider(failure_rate=0.5, failure_mode="server_error", rng=random.Random(42))
    failures = 0
    for _ in range(200):
        try:
            await provider.complete(_request(), MODEL)
        except ProviderError:
            failures += 1
    assert 70 <= failures <= 130


async def test_stream_reconstructs_content():
    provider, _ = _provider()
    chunks = await _collect(provider)

    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    pieces = [c["choices"][0]["delta"]["content"] for c in chunks[1:-1]]
    assert "".join(pieces) == EXPECTED_REPLY
    assert all(p.endswith(" ") for p in pieces[:-1])
    assert not pieces[-1].endswith(" ")


async def test_stream_chunk_shape_and_final_usage():
    provider, _ = _provider()
    chunks = await _collect(provider)

    ids = {c["id"] for c in chunks}
    assert len(ids) == 1
    assert ids.pop().startswith("mock-")
    assert {c["object"] for c in chunks} == {"chat.completion.chunk"}
    assert {c["model"] for c in chunks} == {MODEL}
    assert {c["created"] for c in chunks} == {chunks[0]["created"]}

    final = chunks[-1]
    assert final["choices"][0]["delta"] == {}
    assert final["choices"][0]["finish_reason"] == "stop"
    assert final["usage"] == {
        "prompt_tokens": len(PROMPT) // 4,
        "completion_tokens": len(EXPECTED_REPLY) // 4,
        "total_tokens": len(PROMPT) // 4 + len(EXPECTED_REPLY) // 4,
    }
