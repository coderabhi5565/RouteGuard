"""Gateway behaviour: routing, fallback, breakers, cache, cost logging, and streaming."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any

import pytest

from routeguard.breaker import BreakerRegistry, BreakerState
from routeguard.cache import MemoryCache
from routeguard.clock import FakeClock
from routeguard.config import CacheConfig, FailureMode, RoutingConfig, Tier, TierEntry
from routeguard.gateway import (
    AllProvidersFailedError,
    BadRequestError,
    Gateway,
    GatewayDeps,
    GatewayStream,
    UpstreamClientError,
)
from routeguard.guards.output_guard import StreamLeakGuard
from routeguard.providers.base import (
    Provider,
    ProviderClientError,
    ProviderRejected,
    ProviderServerError,
)
from routeguard.providers.mock import MockProvider
from routeguard.schemas import ChatRequest
from routeguard.scorer import tier_for_score
from routeguard.storage.log_store import MemoryLogStore
from routeguard.storage.models import RequestLog, estimate_cost
from routeguard.validation import chunk_text

MARKER = "ZQX-PROMPT-MARKER-42"
CHEAP_REPLY = "Mock reply from cheap-a (cheap-a-model)."
INTERRUPTED_PAYLOAD = (
    '{"error": {"message": "upstream stream interrupted", "type": "upstream_error"}}'
)


def entry(provider: str, price_in: float = 0.0, price_out: float = 0.0) -> TierEntry:
    return TierEntry(
        provider=provider,
        model=f"{provider}-model",
        price_in_per_mtok=price_in,
        price_out_per_mtok=price_out,
    )


def mock(name: str, rate: float = 0.0, mode: FailureMode = "server_error") -> MockProvider:
    return MockProvider(name, latency_ms=0, failure_rate=rate, failure_mode=mode)


class Counting:
    """Wraps a provider and counts calls, so tests can assert a provider was never reached."""

    def __init__(self, inner: Provider) -> None:
        self.inner = inner
        self.name = inner.name
        self.calls = 0
        self.stream_calls = 0

    async def complete(self, request: ChatRequest, model: str) -> Any:
        self.calls += 1
        return await self.inner.complete(request, model)

    def stream(self, request: ChatRequest, model: str) -> AsyncIterator[dict[str, Any]]:
        self.stream_calls += 1
        return self.inner.stream(request, model)


@dataclass
class Env:
    gateway: Gateway
    logs: MemoryLogStore
    clock: FakeClock
    breakers: BreakerRegistry


def make_env(
    providers: Sequence[Any],
    tiers: dict[Tier, list[TierEntry]],
    *,
    cache_enabled: bool = True,
    ttl_s: int = 3600,
    threshold: int = 2,
) -> Env:
    clock = FakeClock()
    logs = MemoryLogStore()
    breakers = BreakerRegistry(failure_threshold=threshold, cooldown_s=30, clock=clock)
    deps = GatewayDeps(
        tiers=tiers,
        providers={p.name: p for p in providers},
        breakers=breakers,
        cache=MemoryCache(clock),
        cache_config=CacheConfig(enabled=cache_enabled, ttl_s=ttl_s),
        routing=RoutingConfig(),
        log_store=logs,
        clock=clock,
    )
    return Env(Gateway(deps), logs, clock, breakers)


def req(
    text: str = "hello",
    model: str = "cheap",
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    stream: bool = False,
) -> ChatRequest:
    return ChatRequest(
        model=model,
        messages=[{"role": "user", "content": text}],
        temperature=temperature,
        max_tokens=max_tokens,
        stream=stream,
    )


async def all_logs(env: Env) -> list[RequestLog]:
    return await env.logs.recent(1000)


async def collect(stream: GatewayStream) -> list[bytes]:
    return [event async for event in stream.events]


def parse_sse(events: list[bytes]) -> list[str]:
    """Return the payload of each `data: ...` SSE event, in order."""
    payloads = []
    for event in events:
        text = event.decode()
        assert text.startswith("data: ") and text.endswith("\n\n"), text
        payloads.append(text[len("data: ") : -2])
    return payloads


def content_of(payloads: list[str]) -> str:
    return "".join(chunk_text(json.loads(p)) for p in payloads[:-1])


# ---------------------------------------------------------------- routing


async def test_forced_cheap_and_strong_use_their_tier() -> None:
    cheap, strong = mock("cheap-a"), mock("strong-a")
    env = make_env(
        [cheap, strong],
        {"cheap": [entry("cheap-a")], "strong": [entry("strong-a")]},
    )

    low = await env.gateway.complete("app", req(model="cheap"))
    high = await env.gateway.complete("app", req(model="strong"))

    assert low.headers["x-routeguard-provider"] == "cheap-a"
    assert high.headers["x-routeguard-provider"] == "strong-a"
    logs = await all_logs(env)
    assert [r.tier for r in logs] == ["strong", "cheap"]
    assert all(r.complexity_score is None for r in logs)
    assert "x-routeguard-score" not in low.headers


async def test_auto_logs_score_and_tier() -> None:
    env = make_env(
        [mock("cheap-a"), mock("strong-a")],
        {"cheap": [entry("cheap-a")], "strong": [entry("strong-a")]},
    )

    resp = await env.gateway.complete("app", req(model="auto"))

    (log,) = await all_logs(env)
    assert log.complexity_score is not None
    assert log.tier == tier_for_score(log.complexity_score, RoutingConfig().strong_threshold)
    assert resp.headers["x-routeguard-tier"] == log.tier
    assert resp.headers["x-routeguard-score"] == f"{log.complexity_score:.3f}"


async def test_unknown_model_is_bad_request_and_logged() -> None:
    env = make_env([mock("cheap-a")], {"cheap": [entry("cheap-a")], "strong": [entry("cheap-a")]})

    with pytest.raises(BadRequestError) as info:
        await env.gateway.complete("app", req(model="gpt-9"))

    assert info.value.status_code == 400
    assert info.value.code == "unknown_model"
    (log,) = await all_logs(env)
    assert (log.status, log.http_status, log.error_type) == ("bad_request", 400, "unknown_model")
    assert log.tier is None


# ---------------------------------------------------------------- fallback


@pytest.mark.parametrize("mode", ["timeout", "rate_limited", "server_error", "empty", "malformed"])
async def test_retryable_failure_falls_back(mode: FailureMode) -> None:
    primary = mock("primary", rate=1.0, mode=mode)
    backup = mock("backup")
    env = make_env(
        [primary, backup],
        {"cheap": [entry("primary"), entry("backup")], "strong": [entry("backup")]},
    )

    resp = await env.gateway.complete("app", req())

    assert resp.headers["x-routeguard-provider"] == "backup"
    assert resp.headers["x-routeguard-fallbacks"] == "1"
    (log,) = await all_logs(env)
    assert log.provider == "backup"
    assert log.fallbacks == 1
    assert (log.status, log.http_status) == ("ok", 200)


async def test_client_error_does_not_fall_back() -> None:
    primary = mock("primary", rate=1.0, mode="client_error")
    backup = Counting(mock("backup"))
    env = make_env(
        [primary, backup],
        {"cheap": [entry("primary"), entry("backup")], "strong": [entry("backup")]},
    )

    with pytest.raises(UpstreamClientError) as info:
        await env.gateway.complete("app", req())

    assert info.value.status_code == 400
    assert info.value.code == "upstream_rejected"
    assert backup.calls == 0
    assert env.breakers.get("primary").snapshot()["consecutive_failures"] == 0
    (log,) = await all_logs(env)
    assert (log.status, log.http_status, log.error_type) == ("error", 400, "client_error")


class Rejecting:
    """Fake provider that always fails with the given upstream HTTP status error."""

    def __init__(self, name: str, status: int) -> None:
        self.name = name
        self.status = status
        self.calls = 0

    def _error(self) -> Exception:
        if self.status in ProviderRejected.STATUSES:
            return ProviderRejected("rejected", status_code=self.status)
        return ProviderClientError("rejected", status_code=self.status)

    async def complete(self, request: ChatRequest, model: str) -> Any:
        self.calls += 1
        raise self._error()

    def stream(self, request: ChatRequest, model: str) -> AsyncIterator[dict[str, Any]]:
        raise self._error()


@pytest.mark.parametrize("upstream_status", [401, 403, 404, 408])
async def test_provider_rejecting_gateway_credentials_falls_back(
    upstream_status: int, caplog: pytest.LogCaptureFixture
) -> None:
    # A wrong provider key / model id is the gateway's problem, so the next provider serves.
    primary = Rejecting("primary", upstream_status)
    backup = Counting(mock("backup"))
    env = make_env(
        [primary, backup],
        {"cheap": [entry("primary"), entry("backup")], "strong": [entry("backup")]},
    )

    with caplog.at_level(logging.WARNING, logger="routeguard.gateway"):
        resp = await env.gateway.complete("app", req())

    assert resp.headers["x-routeguard-provider"] == "backup"
    assert resp.headers["x-routeguard-fallbacks"] == "1"
    assert backup.calls == 1
    assert env.breakers.get("primary").snapshot()["consecutive_failures"] == 1
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == [
        f"provider primary returned HTTP {upstream_status}; check its API key / model id in config"
    ]


async def test_all_providers_rejecting_credentials_gives_502() -> None:
    env = make_env(
        [Rejecting("a", 401), Rejecting("b", 403)],
        {"cheap": [entry("a"), entry("b")], "strong": [entry("a")]},
    )

    with pytest.raises(AllProvidersFailedError) as info:
        await env.gateway.complete("app", req())

    assert info.value.status_code == 502
    (log,) = await all_logs(env)
    assert log.error_type == "provider_rejected"


async def test_upstream_bad_request_still_passes_through_as_400() -> None:
    env = make_env(
        [Rejecting("primary", 400), mock("backup")],
        {"cheap": [entry("primary"), entry("backup")], "strong": [entry("backup")]},
    )

    with pytest.raises(UpstreamClientError) as info:
        await env.gateway.complete("app", req())

    assert info.value.status_code == 400
    assert info.value.code == "upstream_rejected"
    (log,) = await all_logs(env)
    assert log.http_status == 400


async def test_all_providers_fail_raises_502_and_logs() -> None:
    env = make_env(
        [mock("a", rate=1.0), mock("b", rate=1.0)],
        {"cheap": [entry("a"), entry("b")], "strong": [entry("a")]},
    )

    with pytest.raises(AllProvidersFailedError) as info:
        await env.gateway.complete("app", req())

    assert info.value.status_code == 502
    assert info.value.code == "all_providers_failed"
    (log,) = await all_logs(env)
    assert (log.status, log.http_status, log.error_type) == ("error", 502, "server_error")


# ---------------------------------------------------------------- breakers


async def test_open_breaker_skips_provider_and_counts_as_fallback() -> None:
    primary = Counting(mock("primary", rate=1.0))
    backup = mock("backup")
    env = make_env(
        [primary, backup],
        {"cheap": [entry("primary"), entry("backup")], "strong": [entry("backup")]},
    )

    for _ in range(2):
        resp = await env.gateway.complete("app", req())
        assert resp.headers["x-routeguard-fallbacks"] == "1"
    assert primary.calls == 2
    assert env.breakers.get("primary").state is BreakerState.OPEN

    resp = await env.gateway.complete("app", req())

    assert primary.calls == 2
    assert resp.headers["x-routeguard-provider"] == "backup"
    assert resp.headers["x-routeguard-fallbacks"] == "1"


async def test_all_breakers_open_returns_503() -> None:
    primary = Counting(mock("primary", rate=1.0))
    env = make_env([primary], {"cheap": [entry("primary")], "strong": [entry("primary")]})

    for _ in range(2):
        with pytest.raises(AllProvidersFailedError) as info:
            await env.gateway.complete("app", req())
        assert info.value.status_code == 502

    with pytest.raises(AllProvidersFailedError) as info:
        await env.gateway.complete("app", req())

    assert info.value.status_code == 503
    assert info.value.code == "all_breakers_open"
    assert primary.calls == 2
    logs = await all_logs(env)
    assert logs[0].http_status == 503
    assert logs[0].error_type == "all_breakers_open"


async def test_half_open_admits_one_probe_then_success_closes() -> None:
    primary = Counting(mock("primary", rate=1.0))
    backup = mock("backup")
    env = make_env(
        [primary, backup],
        {"cheap": [entry("primary"), entry("backup")], "strong": [entry("backup")]},
    )
    for _ in range(2):
        await env.gateway.complete("app", req())
    assert env.breakers.get("primary").state is BreakerState.OPEN

    env.clock.advance(30)
    primary.inner.failure_rate = 0.0
    assert env.breakers.get("primary").state is BreakerState.HALF_OPEN

    resp = await env.gateway.complete("app", req())

    assert resp.headers["x-routeguard-provider"] == "primary"
    assert primary.calls == 3
    assert env.breakers.get("primary").state is BreakerState.CLOSED


async def test_only_one_probe_while_half_open() -> None:
    gate = asyncio.Event()

    async def wait_for_gate(_seconds: float) -> None:
        await gate.wait()

    primary = Counting(MockProvider("primary", latency_ms=1, failure_rate=0.0, sleep=wait_for_gate))
    backup = mock("backup")
    env = make_env(
        [primary, backup],
        {"cheap": [entry("primary"), entry("backup")], "strong": [entry("backup")]},
    )
    env.breakers.get("primary").record_failure()
    env.breakers.get("primary").record_failure()
    env.clock.advance(30)

    probe = asyncio.create_task(env.gateway.complete("app", req()))
    await asyncio.sleep(0)
    second = await env.gateway.complete("app", req())
    gate.set()
    first = await probe

    assert primary.calls == 1
    assert first.headers["x-routeguard-provider"] == "primary"
    assert second.headers["x-routeguard-provider"] == "backup"
    assert second.headers["x-routeguard-fallbacks"] == "1"


# ---------------------------------------------------------------- cache


def _cheap_env(**kwargs: Any) -> tuple[Env, Counting]:
    provider = Counting(mock("cheap-a"))
    env = make_env(
        [provider], {"cheap": [entry("cheap-a")], "strong": [entry("cheap-a")]}, **kwargs
    )
    return env, provider


async def test_temperature_zero_second_call_is_a_hit() -> None:
    env, provider = _cheap_env()
    first = await env.gateway.complete("app", req(temperature=0.0))
    second = await env.gateway.complete("app", req(temperature=0.0))

    assert first.headers["x-routeguard-cache"] == "miss"
    assert second.headers["x-routeguard-cache"] == "hit"
    assert second.body == first.body
    assert provider.calls == 1
    hit_log, _ = await all_logs(env)  # newest first
    assert hit_log.cache_hit is True
    assert hit_log.cost_usd == 0.0
    assert hit_log.fallbacks == 0


async def test_mutating_returned_body_does_not_corrupt_cache() -> None:
    env, _ = _cheap_env()
    first = await env.gateway.complete("app", req(temperature=0.0))
    original = json.loads(json.dumps(first.body))
    first.body["choices"][0]["message"]["content"] = "tampered"

    second = await env.gateway.complete("app", req(temperature=0.0))
    second.body["choices"][0]["message"]["content"] = "tampered again"
    third = await env.gateway.complete("app", req(temperature=0.0))

    assert third.body == original


@pytest.mark.parametrize("temperature", [0.7, None])
async def test_non_zero_or_missing_temperature_bypasses_cache(temperature: float | None) -> None:
    env, provider = _cheap_env()

    first = await env.gateway.complete("app", req(temperature=temperature))
    second = await env.gateway.complete("app", req(temperature=temperature))

    assert first.headers["x-routeguard-cache"] == "bypass"
    assert second.headers["x-routeguard-cache"] == "bypass"
    assert provider.calls == 2


async def test_different_max_tokens_is_a_miss() -> None:
    env, provider = _cheap_env()
    await env.gateway.complete("app", req(temperature=0.0, max_tokens=10))
    second = await env.gateway.complete("app", req(temperature=0.0, max_tokens=20))

    assert second.headers["x-routeguard-cache"] == "miss"
    assert provider.calls == 2


async def test_cache_entry_expires_after_ttl() -> None:
    env, provider = _cheap_env(ttl_s=3600)
    await env.gateway.complete("app", req(temperature=0.0))

    env.clock.advance(3599)
    assert (await env.gateway.complete("app", req(temperature=0.0))).headers[
        "x-routeguard-cache"
    ] == "hit"

    env.clock.advance(1)
    expired = await env.gateway.complete("app", req(temperature=0.0))
    assert expired.headers["x-routeguard-cache"] == "miss"
    assert provider.calls == 2


async def test_disabled_cache_bypasses() -> None:
    env, provider = _cheap_env(cache_enabled=False)
    first = await env.gateway.complete("app", req(temperature=0.0))
    second = await env.gateway.complete("app", req(temperature=0.0))

    assert first.headers["x-routeguard-cache"] == "bypass"
    assert second.headers["x-routeguard-cache"] == "bypass"
    assert provider.calls == 2


# ---------------------------------------------------------------- cost and privacy


async def test_cost_uses_tier_prices_and_logs_tokens() -> None:
    env = make_env(
        [mock("cheap-a")],
        {"cheap": [entry("cheap-a", price_in=2.0, price_out=4.0)], "strong": [entry("cheap-a")]},
    )

    resp = await env.gateway.complete("app", req(text="a" * 400))

    (log,) = await all_logs(env)
    usage = resp.body["usage"]
    assert log.prompt_tokens == usage["prompt_tokens"] > 0
    assert log.completion_tokens == usage["completion_tokens"] > 0
    assert log.cost_usd == pytest.approx(
        estimate_cost(log.prompt_tokens, log.completion_tokens, 2.0, 4.0)
    )


async def test_logs_never_contain_message_text() -> None:
    env, _ = _cheap_env()
    prompt = f"please process {MARKER}"

    await env.gateway.complete("app", req(prompt, temperature=0.0))
    await env.gateway.complete("app", req(prompt, temperature=0.0))
    with pytest.raises(BadRequestError):
        await env.gateway.complete("app", req(prompt, model="gpt-9"))
    await env.gateway.complete("app", req(prompt, stream=True))
    stream = await env.gateway.stream("app", req(prompt))
    await collect(stream)

    logs = await all_logs(env)
    assert len(logs) == 5
    for record in logs:
        assert MARKER not in repr(record)


# ---------------------------------------------------------------- streaming


async def test_stream_joins_to_mock_content_and_logs_once() -> None:
    env = make_env([mock("cheap-a")], {"cheap": [entry("cheap-a")], "strong": [entry("cheap-a")]})

    stream = await env.gateway.stream("app", req(stream=True))
    payloads = parse_sse(await collect(stream))

    assert payloads[-1] == "[DONE]"
    assert content_of(payloads) == CHEAP_REPLY
    assert stream.headers["x-routeguard-cache"] == "bypass"
    usage = next(json.loads(p)["usage"] for p in payloads[:-1] if "usage" in json.loads(p))
    (log,) = await all_logs(env)
    assert (log.status, log.http_status, log.stream) == ("ok", 200, True)
    assert log.prompt_tokens == usage["prompt_tokens"]
    assert log.completion_tokens == usage["completion_tokens"]


@pytest.mark.parametrize("mode", ["server_error", "empty"])
async def test_stream_falls_back_before_commit(mode: FailureMode) -> None:
    env = make_env(
        [mock("primary", rate=1.0, mode=mode), mock("backup")],
        {"cheap": [entry("primary"), entry("backup")], "strong": [entry("backup")]},
    )

    stream = await env.gateway.stream("app", req(stream=True))
    payloads = parse_sse(await collect(stream))

    assert stream.headers["x-routeguard-provider"] == "backup"
    assert stream.headers["x-routeguard-fallbacks"] == "1"
    assert content_of(payloads) == "Mock reply from backup (backup-model)."
    (log,) = await all_logs(env)
    assert (log.provider, log.fallbacks, log.status) == ("backup", 1, "ok")


async def test_stream_client_error_raises_without_fallback() -> None:
    backup = Counting(mock("backup"))
    env = make_env(
        [mock("primary", rate=1.0, mode="client_error"), backup],
        {"cheap": [entry("primary"), entry("backup")], "strong": [entry("backup")]},
    )

    with pytest.raises(UpstreamClientError):
        await env.gateway.stream("app", req(stream=True))

    assert backup.stream_calls == 0
    (log,) = await all_logs(env)
    assert (log.status, log.http_status, log.error_type) == ("error", 400, "client_error")


async def test_stream_all_fail_raises_from_stream_call() -> None:
    env = make_env(
        [mock("a", rate=1.0), mock("b", rate=1.0)],
        {"cheap": [entry("a"), entry("b")], "strong": [entry("a")]},
    )

    with pytest.raises(AllProvidersFailedError) as info:
        await env.gateway.stream("app", req(stream=True))

    assert info.value.status_code == 502
    (log,) = await all_logs(env)
    assert (log.status, log.http_status, log.stream) == ("error", 502, True)


class CrashAfterContent:
    """Emits one content chunk, then fails mid-stream."""

    name = "crashy"

    async def complete(self, request: ChatRequest, model: str) -> Any:
        raise NotImplementedError

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[dict[str, Any]]:
        yield {"choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": None}]}
        raise ProviderServerError("boom", status_code=503)


async def test_error_after_commit_emits_error_event_and_no_done() -> None:
    env = make_env([CrashAfterContent()], {"cheap": [entry("crashy")], "strong": [entry("crashy")]})

    stream = await env.gateway.stream("app", req(stream=True))
    payloads = parse_sse(await collect(stream))

    assert payloads[0].startswith('{"choices"')
    assert payloads[-1] == INTERRUPTED_PAYLOAD
    assert "[DONE]" not in payloads
    assert env.breakers.get("crashy").snapshot()["consecutive_failures"] == 1
    (log,) = await all_logs(env)
    assert (log.status, log.http_status, log.error_type) == ("error", 200, "stream_interrupted")


async def test_consumer_closing_early_logs_client_disconnected() -> None:
    env = make_env([mock("cheap-a")], {"cheap": [entry("cheap-a")], "strong": [entry("cheap-a")]})

    stream = await env.gateway.stream("app", req(stream=True))
    events = stream.events
    await anext(events)
    await events.aclose()

    (log,) = await all_logs(env)
    assert log.status == "client_disconnected"
    assert log.stream is True


async def test_log_rejection_writes_rate_limited_record() -> None:
    env = make_env([mock("cheap-a")], {"cheap": [entry("cheap-a")], "strong": [entry("cheap-a")]})

    await env.gateway.log_rejection("app", "auto", "rate_limited", 429, "rate_limited")

    (log,) = await all_logs(env)
    assert (log.status, log.http_status, log.error_type) == ("rate_limited", 429, "rate_limited")
    assert log.tier is None and log.provider is None and log.latency_ms == 0


async def test_failure_log_records_passed_over_count() -> None:
    env = make_env(
        [mock("a", rate=1.0), mock("b", rate=1.0)],
        {"cheap": [entry("a"), entry("b")], "strong": [entry("a")]},
    )

    with pytest.raises(AllProvidersFailedError):
        await env.gateway.complete("app", req())

    (log,) = await all_logs(env)
    assert log.fallbacks == 2


class _BrokenLogStore(MemoryLogStore):
    async def write(self, record: RequestLog) -> None:
        raise RuntimeError("log store down")


async def test_log_store_failure_does_not_fail_request() -> None:
    env = make_env([mock("cheap-a")], {"cheap": [entry("cheap-a")], "strong": [entry("cheap-a")]})
    env.gateway._deps.log_store = _BrokenLogStore()

    resp = await env.gateway.complete("app", req())

    assert resp.body["choices"][0]["message"]["content"] == CHEAP_REPLY


# ---------------------------------------------------------------- request id and output check


async def test_request_id_is_used_as_log_id() -> None:
    env = make_env([mock("cheap-a")], {"cheap": [entry("cheap-a")], "strong": [entry("cheap-a")]})

    await env.gateway.complete("app", req(), request_id="abc123")

    (log,) = await all_logs(env)
    assert log.id == "abc123"


class FireOnSecond:
    """Output filter that passes deltas through and reports a leak on the second one."""

    def __init__(self) -> None:
        self.calls = 0

    def feed(self, delta: str) -> tuple[str, bool]:
        self.calls += 1
        return ("", True) if self.calls == 2 else (delta, False)

    def flush(self) -> str:
        return ""


async def test_output_filter_withholds_chunk_and_ends_with_content_filter() -> None:
    env = make_env([mock("cheap-a")], {"cheap": [entry("cheap-a")], "strong": [entry("cheap-a")]})
    check = FireOnSecond()

    stream = await env.gateway.stream("app", req(stream=True), output_filter=check)
    payloads = parse_sse(await collect(stream))

    assert check.calls == 2
    assert content_of(payloads) == "Mock "
    final = json.loads(payloads[-2])
    assert final["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "content_filter"}
    assert payloads[-1] == "[DONE]"
    (log,) = await all_logs(env)
    assert (log.status, log.http_status, log.error_type) == ("ok", 200, "output_blocked")


class Scripted:
    """Streams the given content deltas, then a finish chunk unless `finish` is False."""

    def __init__(self, name: str, deltas: list[str], *, finish: bool = True) -> None:
        self.name = name
        self.deltas = deltas
        self.finish = finish

    async def complete(self, request: ChatRequest, model: str) -> Any:
        raise NotImplementedError

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[dict[str, Any]]:
        meta = {"id": "scripted-1", "object": "chat.completion.chunk", "created": 1, "model": model}
        yield {
            **meta,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
        for delta in self.deltas:
            yield {
                **meta,
                "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
            }
        if self.finish:
            yield {**meta, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}


SCRIPT_PROTECTED = {"phone": {"9876543210"}}


async def _stream_scripted(deltas: list[str], *, finish: bool = True) -> tuple[Env, list[bytes]]:
    provider = Scripted("scripted", deltas, finish=finish)
    env = make_env([provider], {"cheap": [entry("scripted")], "strong": [entry("scripted")]})
    stream = await env.gateway.stream(
        "app", req(stream=True), output_filter=StreamLeakGuard(SCRIPT_PROTECTED)
    )
    return env, await collect(stream)


async def test_output_filter_without_leak_reconstructs_content() -> None:
    deltas = ["Room 301", " is free, call 555", " 1234 after 9 pm."]
    env, events = await _stream_scripted(deltas)
    payloads = parse_sse(events)

    assert payloads[-1] == "[DONE]"
    assert content_of(payloads) == "".join(deltas)
    (log,) = await all_logs(env)
    assert (log.status, log.error_type) == ("ok", None)


async def test_output_filter_sends_held_text_before_finish_chunk() -> None:
    _, events = await _stream_scripted(["call 555"])
    payloads = parse_sse(events)

    finish = json.loads(payloads[-2])
    assert finish["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop"}
    assert payloads[-1] == "[DONE]"
    assert content_of(payloads) == "call 555"
    held = next(json.loads(p) for p in payloads if "555" in p)
    assert held["id"] == "scripted-1" and held["model"] == "scripted-model"


async def test_output_filter_sends_held_text_before_done_when_no_finish_chunk() -> None:
    _, events = await _stream_scripted(["x 555"], finish=False)
    payloads = parse_sse(events)

    assert payloads[-1] == "[DONE]"
    assert content_of(payloads) == "x 555"


async def test_output_filter_leak_never_sends_protected_digits() -> None:
    env, events = await _stream_scripted(["call 98765", " 43210 ok"])
    payloads = parse_sse(events)

    assert b"98765" not in b"".join(events)
    assert content_of(payloads) == "call "
    final = json.loads(payloads[-2])
    assert final["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "content_filter"}
    assert payloads[-1] == "[DONE]"
    (log,) = await all_logs(env)
    assert (log.status, log.http_status, log.error_type) == ("ok", 200, "output_blocked")
