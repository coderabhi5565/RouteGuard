import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import fakeredis.aioredis
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from routeguard.cache import MemoryCache, RedisCache, ResponseCache, cache_key, is_cacheable
from routeguard.clock import FakeClock
from routeguard.schemas import ChatRequest

VALUE: dict[str, Any] = {"id": "abc", "choices": [{"message": {"content": "hi"}}]}


def make_request(**overrides: Any) -> ChatRequest:
    data: dict[str, Any] = {
        "model": "auto",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0,
    }
    data.update(overrides)
    return ChatRequest.model_validate(data)


class BrokenRedis:
    """Stand-in whose every call fails the way a dropped connection would."""

    async def get(self, key: str) -> None:
        raise RedisConnectionError("connection refused")

    async def set(self, key: str, data: str, ex: int) -> None:
        raise RedisConnectionError("connection refused")


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
async def redis_client() -> AsyncIterator[fakeredis.aioredis.FakeRedis]:
    client = fakeredis.aioredis.FakeRedis()
    yield client
    await client.aclose()


@pytest.fixture(params=["memory", "redis"])
def cache(request: pytest.FixtureRequest, clock: FakeClock) -> ResponseCache:
    if request.param == "memory":
        return MemoryCache(clock)
    return RedisCache(request.getfixturevalue("redis_client"), clock)


# is_cacheable


@pytest.mark.parametrize("temperature", [0, 0.0])
def test_cacheable_at_zero_temperature(temperature: float) -> None:
    assert is_cacheable(make_request(temperature=temperature)) is True


@pytest.mark.parametrize("temperature", [None, 0.7])
def test_not_cacheable_without_zero_temperature(temperature: float | None) -> None:
    assert is_cacheable(make_request(temperature=temperature)) is False


def test_not_cacheable_when_streaming() -> None:
    assert is_cacheable(make_request(stream=True)) is False


# cache_key


def test_key_has_prefix_and_is_stable() -> None:
    key = cache_key(make_request())
    assert key.startswith("rg:cache:")
    assert key == cache_key(make_request())
    assert cache_key(make_request(), prefix="x").startswith("x:")


def test_key_ignores_input_field_order() -> None:
    a = ChatRequest.model_validate(
        {
            "model": "auto",
            "messages": [{"role": "user", "content": "hi", "name": "bob"}],
            "temperature": 0,
            "top_p": 0.5,
            "stop": ["\n"],
        }
    )
    b = ChatRequest.model_validate(
        {
            "stop": ["\n"],
            "top_p": 0.5,
            "temperature": 0,
            "messages": [{"name": "bob", "content": "hi", "role": "user"}],
            "model": "auto",
        }
    )
    assert cache_key(a) == cache_key(b)


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": "cheap"},
        {"messages": [{"role": "user", "content": "bye"}]},
        {"messages": [{"role": "assistant", "content": "hello"}]},
        {"messages": [{"role": "user", "content": "hello"}, {"role": "user", "content": "x"}]},
        {"temperature": 0.0, "top_p": 0.9},
        {"top_p": 0.9},
        {"max_tokens": 10},
        {"seed": 42},
        {"stop": ["\n"]},
    ],
)
def test_key_changes_with_model_messages_or_params(overrides: dict[str, Any]) -> None:
    assert cache_key(make_request(**overrides)) != cache_key(make_request())


def test_key_ignores_stream_and_user() -> None:
    base = cache_key(make_request())
    assert cache_key(make_request(user="alice")) == base
    assert cache_key(make_request(stream=False, user="bob")) == base


def test_key_ignores_stream_options() -> None:
    base = cache_key(make_request())
    assert cache_key(make_request(stream_options={"include_usage": True})) == base


def test_key_includes_unknown_extra_fields() -> None:
    base = cache_key(make_request())
    assert cache_key(make_request(reasoning_effort="high")) != base
    assert cache_key(make_request(reasoning_effort="high")) != cache_key(
        make_request(reasoning_effort="low")
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"top_k": 40},
        {"min_p": 0.1},
        {"repetition_penalty": 1.2},
        {"logprobs": True, "top_logprobs": 3},
        {"parallel_tool_calls": False},
        {"verbosity": "low"},
        {"modalities": ["text"]},
    ],
)
def test_key_changes_with_provider_extra_params(overrides: dict[str, Any]) -> None:
    assert cache_key(make_request(**overrides)) != cache_key(make_request())


def test_key_keeps_message_order() -> None:
    a = make_request(messages=[{"role": "user", "content": "a"}, {"role": "user", "content": "b"}])
    b = make_request(messages=[{"role": "user", "content": "b"}, {"role": "user", "content": "a"}])
    assert cache_key(a) != cache_key(b)


def test_key_ignores_nested_dict_field_order() -> None:
    a = make_request(response_format={"type": "json_object", "x": 1})
    b = make_request(response_format={"x": 1, "type": "json_object"})
    assert cache_key(a) == cache_key(b)


# ResponseCache backends


async def test_get_miss(cache: ResponseCache) -> None:
    assert await cache.get("rg:cache:missing") is None


async def test_set_then_get_hit(cache: ResponseCache) -> None:
    await cache.set("k", VALUE, ttl_s=10)
    assert await cache.get("k") == VALUE


async def test_expires_exactly_at_ttl(cache: ResponseCache, clock: FakeClock) -> None:
    await cache.set("k", VALUE, ttl_s=10)
    clock.advance(9)
    assert await cache.get("k") == VALUE
    clock.advance(1)
    assert await cache.get("k") is None


# RedisCache specifics


async def test_redis_errors_are_misses_and_noops() -> None:
    cache = RedisCache(BrokenRedis(), FakeClock())  # type: ignore[arg-type]
    await cache.set("k", VALUE, ttl_s=10)
    assert await cache.get("k") is None


async def test_redis_errors_are_logged_without_value(caplog: pytest.LogCaptureFixture) -> None:
    cache = RedisCache(BrokenRedis(), FakeClock())  # type: ignore[arg-type]
    with caplog.at_level(logging.WARNING, logger="routeguard.cache"):
        await cache.set("rg:cache:abcdef0123456789", VALUE, ttl_s=10)
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert "abcdef0123456789" not in caplog.text
    assert '"hi"' not in caplog.text


@pytest.mark.parametrize("raw", [b"not json", b"[1, 2]", b'{"value": 1}', b'{"expires_at": "x"}'])
async def test_corrupt_redis_entry_is_a_miss(
    redis_client: fakeredis.aioredis.FakeRedis, clock: FakeClock, raw: bytes
) -> None:
    await redis_client.set("k", raw)
    cache = RedisCache(redis_client, clock)
    assert await cache.get("k") is None


async def test_redis_entry_is_stored_with_expiry_envelope(
    redis_client: fakeredis.aioredis.FakeRedis, clock: FakeClock
) -> None:
    cache = RedisCache(redis_client, clock)
    await cache.set("k", VALUE, ttl_s=30)
    envelope = json.loads(await redis_client.get("k"))
    assert envelope == {"expires_at": clock.now() + 30, "value": VALUE}
    assert 0 < await redis_client.ttl("k") <= 30
