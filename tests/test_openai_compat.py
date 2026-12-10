import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
import respx

from routeguard.providers.base import (
    Completion,
    InvalidResponse,
    ProviderClientError,
    ProviderConnectionError,
    ProviderRateLimited,
    ProviderRejected,
    ProviderServerError,
    ProviderTimeout,
)
from routeguard.providers.openai_compat import OpenAICompatProvider
from routeguard.schemas import ChatRequest
from routeguard.validation import chunk_text, chunk_usage

BASE_URL = "https://api.example.test/v1"
URL = f"{BASE_URL}/chat/completions"
API_KEY = "sk-test-SECRET-KEY-123"
UPSTREAM_BODY = "UPSTREAM-ECHO-PROMPT-TEXT"


def _request(**extra: Any) -> ChatRequest:
    data = {"model": "cheap", "messages": [{"role": "user", "content": "hi"}], **extra}
    return ChatRequest.model_validate(data)


def _ok_body(content: str = "hello") -> dict[str, Any]:
    return {
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as mock:
        yield mock


@pytest.fixture
async def http_client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as client:
        yield client


def _provider(
    client: httpx.AsyncClient,
    extra_headers: dict[str, str] | None = None,
    timeout_s: float = 5.0,
) -> OpenAICompatProvider:
    return OpenAICompatProvider(
        name="groq",
        base_url=f"{BASE_URL}/",
        api_key=API_KEY,
        timeout_s=timeout_s,
        client=client,
        extra_headers=extra_headers,
    )


def _sse(*lines: str) -> bytes:
    return ("\n".join(lines) + "\n").encode()


# Non-streaming


async def test_complete_success(router: respx.MockRouter, http_client: httpx.AsyncClient) -> None:
    route = router.post(URL).mock(return_value=httpx.Response(200, json=_ok_body("hi back")))
    result = await _provider(http_client).complete(_request(), "llama-real")

    assert isinstance(result, Completion)
    assert result.content == "hi back"
    assert (result.prompt_tokens, result.completion_tokens) == (3, 2)
    request = route.calls.last.request
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert request.headers["Content-Type"] == "application/json"
    body = json.loads(request.content)
    assert body["model"] == "llama-real"
    assert body["stream"] is False


async def test_complete_strips_stream_options(
    router: respx.MockRouter, http_client: httpx.AsyncClient
) -> None:
    route = router.post(URL).mock(return_value=httpx.Response(200, json=_ok_body()))
    request = _request(stream=True, stream_options={"include_usage": True})
    await _provider(http_client).complete(request, "m")
    body = json.loads(route.calls.last.request.content)
    assert body["stream"] is False
    assert "stream_options" not in body


async def test_extra_headers_sent(router: respx.MockRouter, http_client: httpx.AsyncClient) -> None:
    route = router.post(URL).mock(return_value=httpx.Response(200, json=_ok_body()))
    provider = _provider(http_client, extra_headers={"HTTP-Referer": "https://app.example.test"})
    await provider.complete(_request(), "m")
    assert route.calls.last.request.headers["HTTP-Referer"] == "https://app.example.test"


@pytest.mark.parametrize(
    ("status", "error_type", "retryable", "counts_as_failure"),
    [
        (429, ProviderRateLimited, True, True),
        (500, ProviderServerError, True, True),
        (503, ProviderServerError, True, True),
        (400, ProviderClientError, False, False),
        (422, ProviderClientError, False, False),
        (401, ProviderRejected, True, True),
        (403, ProviderRejected, True, True),
        (404, ProviderRejected, True, True),
        (408, ProviderRejected, True, True),
    ],
)
async def test_http_status_mapping(
    router: respx.MockRouter,
    http_client: httpx.AsyncClient,
    status: int,
    error_type: type[Exception],
    retryable: bool,
    counts_as_failure: bool,
) -> None:
    router.post(URL).mock(return_value=httpx.Response(status, text=UPSTREAM_BODY))
    with pytest.raises(error_type) as info:
        await _provider(http_client).complete(_request(), "m")
    assert info.value.status_code == status
    assert info.value.retryable is retryable
    assert info.value.counts_as_failure is counts_as_failure
    assert str(info.value) == f"groq returned HTTP {status}"


async def test_timeout_maps_to_provider_timeout(
    router: respx.MockRouter, http_client: httpx.AsyncClient
) -> None:
    router.post(URL).mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(ProviderTimeout):
        await _provider(http_client).complete(_request(), "m")


async def test_complete_total_deadline_maps_to_provider_timeout(
    router: respx.MockRouter, http_client: httpx.AsyncClient
) -> None:
    async def slow_upstream(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200, json=_ok_body())

    router.post(URL).mock(side_effect=slow_upstream)
    with pytest.raises(ProviderTimeout):
        await _provider(http_client, timeout_s=0.05).complete(_request(), "m")


async def test_connect_error_maps_to_connection_error(
    router: respx.MockRouter, http_client: httpx.AsyncClient
) -> None:
    router.post(URL).mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(ProviderConnectionError):
        await _provider(http_client).complete(_request(), "m")


async def test_non_json_success_body_is_invalid(
    router: respx.MockRouter, http_client: httpx.AsyncClient
) -> None:
    router.post(URL).mock(return_value=httpx.Response(200, text="<html>oops</html>"))
    with pytest.raises(InvalidResponse):
        await _provider(http_client).complete(_request(), "m")


async def test_empty_content_is_invalid(
    router: respx.MockRouter, http_client: httpx.AsyncClient
) -> None:
    router.post(URL).mock(return_value=httpx.Response(200, json=_ok_body("   ")))
    with pytest.raises(InvalidResponse):
        await _provider(http_client).complete(_request(), "m")


async def test_errors_never_leak_key_or_upstream_body(
    router: respx.MockRouter, http_client: httpx.AsyncClient
) -> None:
    router.post(URL).mock(return_value=httpx.Response(500, text=UPSTREAM_BODY))
    with pytest.raises(ProviderServerError) as info:
        await _provider(http_client).complete(_request(), "m")
    message = str(info.value)
    assert API_KEY not in message
    assert UPSTREAM_BODY not in message


async def test_invalid_body_error_does_not_leak_upstream_text(
    router: respx.MockRouter, http_client: httpx.AsyncClient
) -> None:
    router.post(URL).mock(return_value=httpx.Response(200, json={"echo": UPSTREAM_BODY}))
    with pytest.raises(InvalidResponse) as info:
        await _provider(http_client).complete(_request(), "m")
    assert UPSTREAM_BODY not in str(info.value)
    assert API_KEY not in str(info.value)


def test_repr_hides_key(http_client: httpx.AsyncClient) -> None:
    text = repr(_provider(http_client))
    assert "groq" in text
    assert BASE_URL in text
    assert API_KEY not in text


# Streaming


async def test_stream_yields_chunks_in_order(
    router: respx.MockRouter, http_client: httpx.AsyncClient
) -> None:
    sse = _sse(
        ": OPENROUTER PROCESSING",
        "",
        'data: {"choices": [{"delta": {"content": "Hel"}}]}',
        "",
        'data: {"choices": [{"delta": {"content": "lo"}}]}',
        "",
        'data: {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2}}',
        "",
        "data: [DONE]",
        "",
    )
    route = router.post(URL).mock(
        return_value=httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
    )
    chunks = [c async for c in _provider(http_client).stream(_request(), "real-model")]

    assert len(chunks) == 3
    assert chunk_text(chunks[0]) == "Hel"
    assert chunk_text(chunks[1]) == "lo"
    assert chunk_usage(chunks[2]) == (4, 2)
    body = json.loads(route.calls.last.request.content)
    assert body["stream"] is True
    assert body["model"] == "real-model"


async def test_stream_keeps_stream_options(
    router: respx.MockRouter, http_client: httpx.AsyncClient
) -> None:
    route = router.post(URL).mock(return_value=httpx.Response(200, content=_sse("data: [DONE]")))
    request = _request(stream_options={"include_usage": True})
    chunks = [c async for c in _provider(http_client).stream(request, "m")]
    assert chunks == []
    body = json.loads(route.calls.last.request.content)
    assert body["stream_options"] == {"include_usage": True}


async def test_stream_http_error_raises_before_any_chunk(
    router: respx.MockRouter, http_client: httpx.AsyncClient
) -> None:
    router.post(URL).mock(return_value=httpx.Response(500, text=UPSTREAM_BODY))
    yielded: list[dict[str, Any]] = []
    with pytest.raises(ProviderServerError) as info:
        async for chunk in _provider(http_client).stream(_request(), "m"):
            yielded.append(chunk)
    assert yielded == []
    assert info.value.status_code == 500
    assert UPSTREAM_BODY not in str(info.value)
    assert API_KEY not in str(info.value)


async def test_stream_malformed_data_line_is_invalid(
    router: respx.MockRouter, http_client: httpx.AsyncClient
) -> None:
    sse = _sse('data: {"choices": [{"delta": {"content": "ok"}}]}', "data: {not json", "")
    router.post(URL).mock(return_value=httpx.Response(200, content=sse))
    with pytest.raises(InvalidResponse):
        async for _ in _provider(http_client).stream(_request(), "m"):
            pass


async def test_stream_error_chunk_raises_server_error(
    router: respx.MockRouter, http_client: httpx.AsyncClient
) -> None:
    sse = _sse(f'data: {{"error": {{"message": "{UPSTREAM_BODY}", "code": 502}}}}', "")
    router.post(URL).mock(return_value=httpx.Response(200, content=sse))
    with pytest.raises(ProviderServerError) as exc:
        async for _ in _provider(http_client).stream(_request(), "m"):
            pass
    assert UPSTREAM_BODY not in str(exc.value)


async def test_stream_timeout_maps_to_provider_timeout(
    router: respx.MockRouter, http_client: httpx.AsyncClient
) -> None:
    router.post(URL).mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(ProviderTimeout):
        async for _ in _provider(http_client).stream(_request(), "m"):
            pass


# Helpers


def test_chunk_text_and_usage_on_sample_chunks() -> None:
    assert chunk_text({"choices": [{"delta": {"content": "x"}}]}) == "x"
    assert chunk_text({"choices": [{"delta": {}}]}) == ""
    assert chunk_usage({"choices": []}) is None
    assert chunk_usage({"usage": {"prompt_tokens": 1, "completion_tokens": 2}}) == (1, 2)
