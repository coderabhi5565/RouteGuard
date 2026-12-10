"""Gateway core: route a request, serve from cache, fail over across providers, log each request."""

import asyncio
import copy
import logging
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, NoReturn

from routeguard.breaker import BreakerRegistry, CircuitBreaker
from routeguard.cache import ResponseCache, cache_key, is_cacheable
from routeguard.clock import Clock
from routeguard.config import CacheConfig, RoutingConfig, Tier, TierEntry
from routeguard.gateway_stream import (
    Chunk,
    FinishCallback,
    StreamResult,
    buffer_until_content,
    relay_events,
)
from routeguard.providers.base import Completion, Provider, ProviderError
from routeguard.router import ROUTABLE_MODELS, RouteDecision, UnknownModelError, resolve_route
from routeguard.schemas import ChatRequest
from routeguard.storage.log_store import LogStore
from routeguard.storage.models import RequestLog, estimate_cost

logger = logging.getLogger(__name__)

# Upstream 4xx codes that point at the gateway's own provider config (key, model id, access),
# not at the client's request. They reach the client as 502 so the client does not blame its key.
_UPSTREAM_MISCONFIGURED_STATUSES = frozenset({401, 403, 404, 408})


@dataclass
class GatewayDeps:
    tiers: dict[Tier, list[TierEntry]]
    providers: Mapping[str, Provider]
    breakers: BreakerRegistry
    cache: ResponseCache
    cache_config: CacheConfig
    routing: RoutingConfig
    log_store: LogStore
    clock: Clock


class GatewayError(Exception):
    """Base error. `message` is client-safe: it never holds prompt or response text."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class BadRequestError(GatewayError):
    def __init__(self) -> None:
        allowed = ", ".join(ROUTABLE_MODELS)
        super().__init__(400, "unknown_model", f"unknown model; allowed values: {allowed}")


class UpstreamClientError(GatewayError):
    def __init__(self, status_code: int = 400) -> None:
        super().__init__(status_code, "upstream_rejected", "upstream provider rejected the request")


class UpstreamMisconfiguredError(GatewayError):
    def __init__(self) -> None:
        super().__init__(
            502,
            "upstream_misconfigured",
            "upstream provider rejected the gateway's credentials or configuration",
        )


class AllProvidersFailedError(GatewayError):
    def __init__(self, *, all_breakers_open: bool) -> None:
        if all_breakers_open:
            super().__init__(
                503, "all_breakers_open", "all providers for this tier are unavailable"
            )
        else:
            super().__init__(502, "all_providers_failed", "all providers for this tier failed")


@dataclass
class GatewayResponse:
    body: dict[str, Any]
    headers: dict[str, str]


@dataclass
class GatewayStream:
    headers: dict[str, str]
    events: AsyncIterator[bytes]


@dataclass
class _RequestContext:
    client: str
    requested_model: str
    stream: bool
    t0: float
    route: RouteDecision | None = None


class Gateway:
    def __init__(self, deps: GatewayDeps) -> None:
        self._deps = deps

    async def complete(self, client: str, request: ChatRequest) -> GatewayResponse:
        ctx = self._new_context(client, request, stream=False)
        route = await self._route(ctx, request)

        cacheable = self._deps.cache_config.enabled and is_cacheable(request)
        key = cache_key(request) if cacheable else None
        if key is not None:
            hit = await self._deps.cache.get(key)
            if hit is not None:
                return await self._serve_cached(ctx, route, hit)

        async def attempt(entry: TierEntry) -> Completion:
            return await self._deps.providers[entry.provider].complete(request, entry.model)

        entry, completion, passed_over = await self._with_fallback(ctx, route, attempt)
        cache_state = "miss" if cacheable else "bypass"
        return await self._serve_fresh(ctx, route, entry, completion, key, passed_over, cache_state)

    async def stream(self, client: str, request: ChatRequest) -> GatewayStream:
        ctx = self._new_context(client, request, stream=True)
        route = await self._route(ctx, request)

        async def attempt(entry: TierEntry) -> tuple[AsyncGenerator[Chunk, None], list[Chunk]]:
            agen = self._deps.providers[entry.provider].stream(request, entry.model)
            # Fallback is only possible until the first content chunk arrives.
            return agen, await buffer_until_content(agen)

        entry, (agen, buffered), passed_over = await self._with_fallback(ctx, route, attempt)
        events = relay_events(
            agen,
            buffered,
            self._deps.breakers.get(entry.provider),
            len(request.prompt_text()),
            self._stream_finisher(ctx, entry, passed_over),
        )
        headers = _headers(route, entry.provider, entry.model, "bypass", passed_over)
        return GatewayStream(headers=headers, events=events)

    async def _with_fallback[T](
        self,
        ctx: _RequestContext,
        route: RouteDecision,
        attempt: Callable[[TierEntry], Awaitable[T]],
    ) -> tuple[TierEntry, T, int]:
        """Try the tier's providers in order. Returns (entry used, result, providers passed over).

        Retryable failures and open breakers move on to the next provider; a non-retryable
        client error stops immediately.
        """
        passed_over = 0
        attempted = False
        last_kind: str | None = None
        for entry in self._deps.tiers[route.tier]:
            breaker = self._deps.breakers.get(entry.provider)
            if not breaker.allow_request():
                passed_over += 1
                continue
            attempted = True
            try:
                result = await attempt(entry)
            except ProviderError as exc:
                _record_provider_failure(breaker, exc)
                if not exc.retryable:
                    upstream_status = exc.status_code or 400
                    if upstream_status in _UPSTREAM_MISCONFIGURED_STATUSES:
                        logger.warning(
                            "provider %s returned HTTP %s; check its API key / model id in config",
                            entry.provider,
                            upstream_status,
                        )
                        client_error: GatewayError = UpstreamMisconfiguredError()
                    else:
                        client_error = UpstreamClientError(upstream_status)
                    await self._log(
                        ctx,
                        status="error",
                        http_status=client_error.status_code,
                        error_type=exc.kind,
                        fallbacks=passed_over,
                    )
                    raise client_error from None
                last_kind = exc.kind
            except asyncio.CancelledError:
                breaker.record_neutral()  # release a half-open probe slot
                raise
            except Exception as exc:
                logger.error("provider %s raised %s", entry.provider, type(exc).__name__)
                breaker.record_failure()
                last_kind = "provider_exception"
            else:
                breaker.record_success()
                return entry, result, passed_over
            passed_over += 1

        await self._fail_all(ctx, attempted, last_kind, passed_over)

    async def log_rejection(
        self,
        client: str,
        requested_model: str,
        status: str,
        http_status: int,
        error_type: str,
    ) -> None:
        """Record a request the API turned away before routing (e.g. rate limited)."""
        await self._write_log(
            RequestLog(
                id=uuid.uuid4().hex,
                ts=self._deps.clock.now(),
                client=client,
                requested_model=requested_model,
                tier=None,
                complexity_score=None,
                provider=None,
                model=None,
                cache_hit=False,
                fallbacks=0,
                latency_ms=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                cost_usd=0.0,
                status=status,
                http_status=http_status,
                error_type=error_type,
                stream=False,
            )
        )

    def _new_context(self, client: str, request: ChatRequest, *, stream: bool) -> _RequestContext:
        return _RequestContext(
            client=client,
            requested_model=request.model,
            stream=stream,
            t0=self._deps.clock.monotonic(),
        )

    async def _route(self, ctx: _RequestContext, request: ChatRequest) -> RouteDecision:
        try:
            decision = resolve_route(
                request.model, request.prompt_text(), self._deps.routing.strong_threshold
            )
        except UnknownModelError:
            await self._log(ctx, status="bad_request", http_status=400, error_type="unknown_model")
            raise BadRequestError() from None
        ctx.route = decision
        return decision

    async def _serve_cached(
        self, ctx: _RequestContext, route: RouteDecision, hit: dict[str, Any]
    ) -> GatewayResponse:
        provider, model = hit["provider"], hit["model"]
        await self._log(
            ctx,
            status="ok",
            http_status=200,
            provider=provider,
            model=model,
            cache_hit=True,
            prompt_tokens=hit["prompt_tokens"],
            completion_tokens=hit["completion_tokens"],
            cost_usd=0.0,
        )
        return GatewayResponse(
            body=copy.deepcopy(hit["body"]),
            headers=_headers(route, provider, model, "hit", 0),
        )

    async def _serve_fresh(
        self,
        ctx: _RequestContext,
        route: RouteDecision,
        entry: TierEntry,
        completion: Completion,
        key: str | None,
        passed_over: int,
        cache_state: str,
    ) -> GatewayResponse:
        cost = estimate_cost(
            completion.prompt_tokens,
            completion.completion_tokens,
            entry.price_in_per_mtok,
            entry.price_out_per_mtok,
        )
        if key is not None:
            # Store a copy so later mutation of the returned body cannot corrupt the cache.
            entry_value = {
                "body": completion.body,
                "provider": entry.provider,
                "model": entry.model,
                "prompt_tokens": completion.prompt_tokens,
                "completion_tokens": completion.completion_tokens,
            }
            await self._deps.cache.set(
                key, copy.deepcopy(entry_value), self._deps.cache_config.ttl_s
            )
        await self._log(
            ctx,
            status="ok",
            http_status=200,
            provider=entry.provider,
            model=entry.model,
            fallbacks=passed_over,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            cost_usd=cost,
        )
        return GatewayResponse(
            body=completion.body,
            headers=_headers(route, entry.provider, entry.model, cache_state, passed_over),
        )

    def _stream_finisher(
        self, ctx: _RequestContext, entry: TierEntry, passed_over: int
    ) -> FinishCallback:
        async def finish(result: StreamResult) -> None:
            cost = estimate_cost(
                result.prompt_tokens,
                result.completion_tokens,
                entry.price_in_per_mtok,
                entry.price_out_per_mtok,
            )
            await self._log(
                ctx,
                status=result.status,
                http_status=200,
                error_type=result.error_type,
                provider=entry.provider,
                model=entry.model,
                fallbacks=passed_over,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                cost_usd=cost,
            )

        return finish

    async def _fail_all(
        self, ctx: _RequestContext, attempted: bool, last_kind: str | None, fallbacks: int
    ) -> NoReturn:
        if attempted:
            await self._log(
                ctx,
                status="error",
                http_status=502,
                error_type=last_kind or "all_providers_failed",
                fallbacks=fallbacks,
            )
            raise AllProvidersFailedError(all_breakers_open=False)
        await self._log(
            ctx,
            status="error",
            http_status=503,
            error_type="all_breakers_open",
            fallbacks=fallbacks,
        )
        raise AllProvidersFailedError(all_breakers_open=True)

    async def _log(
        self,
        ctx: _RequestContext,
        *,
        status: str,
        http_status: int,
        error_type: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        cache_hit: bool = False,
        fallbacks: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        clock = self._deps.clock
        latency_ms = (clock.monotonic() - ctx.t0) * 1000
        route = ctx.route
        await self._write_log(
            RequestLog(
                id=uuid.uuid4().hex,
                ts=clock.now(),
                client=ctx.client,
                requested_model=ctx.requested_model,
                tier=route.tier if route else None,
                complexity_score=route.score if route else None,
                provider=provider,
                model=model,
                cache_hit=cache_hit,
                fallbacks=fallbacks,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_usd,
                status=status,
                http_status=http_status,
                error_type=error_type,
                stream=ctx.stream,
            )
        )

    async def _write_log(self, record: RequestLog) -> None:
        # A logging failure must never turn a served request into an error.
        try:
            await self._deps.log_store.write(record)
        except Exception as exc:
            logger.warning("request log write failed: %s", type(exc).__name__)


def _record_provider_failure(breaker: CircuitBreaker, exc: ProviderError) -> None:
    if exc.counts_as_failure:
        breaker.record_failure()
    else:
        breaker.record_neutral()


def _headers(
    route: RouteDecision, provider: str, model: str, cache_state: str, fallbacks: int
) -> dict[str, str]:
    headers = {
        "x-routeguard-tier": route.tier,
        "x-routeguard-provider": provider,
        "x-routeguard-model": model,
        "x-routeguard-cache": cache_state,
        "x-routeguard-fallbacks": str(fallbacks),
    }
    if route.score is not None:
        headers["x-routeguard-score"] = f"{route.score:.3f}"
    return headers
