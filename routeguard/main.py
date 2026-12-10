"""FastAPI app factory. Run with: uvicorn routeguard.main:create_app --factory"""

import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from routeguard.api import chat, dashboard, health, stats
from routeguard.api.throttle import RejectionLogThrottle
from routeguard.app_state import AppState
from routeguard.breaker import BreakerRegistry
from routeguard.cache import MemoryCache, RedisCache
from routeguard.clock import Clock, SystemClock
from routeguard.config import AppConfig, Settings, load_config
from routeguard.errors import install_error_handlers
from routeguard.gateway import Gateway, GatewayDeps
from routeguard.providers.registry import build_providers, usable_tiers
from routeguard.ratelimit import MemoryRateLimiter, RedisRateLimiter
from routeguard.storage.log_store import LogStore, MemoryLogStore
from routeguard.storage.postgres import PostgresLogStore

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    config: AppConfig | None = None,
    env: Mapping[str, str] | None = None,
    clock: Clock | None = None,
    log_store: LogStore | None = None,
) -> FastAPI:
    """Build the app. Nothing is constructed until the lifespan starts."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        closers: list[Callable[[], Awaitable[None]]] = []
        try:
            app.state.rg = await _build_state(
                settings, config, env, clock or SystemClock(), log_store, closers
            )
        except BaseException:
            await _run_closers(closers)
            raise
        try:
            yield
        finally:
            await _run_closers(closers)

    app = FastAPI(title="RouteGuard", lifespan=lifespan)
    install_error_handlers(app)
    app.include_router(chat.router)
    app.include_router(stats.router)
    app.include_router(health.router)
    app.include_router(dashboard.router)
    return app


async def _build_state(
    settings: Settings | None,
    config: AppConfig | None,
    env: Mapping[str, str] | None,
    clock: Clock,
    log_store: LogStore | None,
    closers: list[Callable[[], Awaitable[None]]],
) -> AppState:
    settings = settings or Settings.from_env()
    if not settings.gateway_keys:
        raise RuntimeError("no gateway keys configured; set ROUTEGUARD_KEYS=client_name:key")
    _configure_logging(settings.log_level)
    cfg = config or load_config(settings.config_path)

    http = httpx.AsyncClient()
    closers.append(http.aclose)
    providers, skipped = build_providers(cfg, env if env is not None else os.environ, http)
    tiers = usable_tiers(cfg, providers)

    if settings.redis_url:
        from redis.asyncio import from_url

        redis = from_url(settings.redis_url)
        closers.append(redis.aclose)
        limiter: MemoryRateLimiter | RedisRateLimiter = RedisRateLimiter(redis, clock)
        cache: MemoryCache | RedisCache = RedisCache(redis, clock)
    else:
        logger.warning("REDIS_URL not set; rate limits and cache are per-process only")
        limiter = MemoryRateLimiter(clock)
        cache = MemoryCache(clock)

    if log_store is None:
        if settings.database_url:
            log_store = await PostgresLogStore.connect(settings.database_url)
        else:
            logger.warning("DATABASE_URL not set; request logs are kept in memory only")
            log_store = MemoryLogStore()
    closers.append(log_store.close)

    breakers = BreakerRegistry(cfg.breaker.failure_threshold, cfg.breaker.cooldown_s, clock)
    deps = GatewayDeps(
        tiers=tiers,
        providers=providers,
        breakers=breakers,
        cache=cache,
        cache_config=cfg.cache,
        routing=cfg.routing,
        log_store=log_store,
        clock=clock,
    )
    tier_providers = list(dict.fromkeys(e.provider for entries in tiers.values() for e in entries))
    return AppState(
        settings=settings,
        config=cfg,
        gateway=Gateway(deps),
        rate_limiter=limiter,
        breakers=breakers,
        log_store=log_store,
        clock=clock,
        rejection_throttle=RejectionLogThrottle(),
        tier_providers=tier_providers,
        skipped_providers=skipped,
        closers=closers,
    )


async def _run_closers(closers: list[Callable[[], Awaitable[None]]]) -> None:
    for close in reversed(closers):
        try:
            await close()
        except Exception:
            logger.exception("error while shutting down")
    closers.clear()


def _configure_logging(level: str) -> None:
    logging.basicConfig(level=level.upper())
    logging.getLogger("routeguard").setLevel(level.upper())
    # httpx logs every request URL at INFO; keep it quiet.
    logging.getLogger("httpx").setLevel(logging.WARNING)
