"""Per-client fixed-window rate limiting (requests per minute)."""

import logging
import math
from dataclasses import dataclass
from typing import Protocol

from redis.asyncio import Redis
from redis.exceptions import RedisError

from routeguard.clock import Clock

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 60
# Longer than the window so the key is still there for any late reads; Redis TTL never
# decides which window a request falls in (that comes from the injected clock).
KEY_TTL_SECONDS = 120


@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    limit: int
    remaining: int
    retry_after_s: int  # 0 when allowed


class RateLimiter(Protocol):
    async def hit(self, client: str, limit_per_minute: int) -> RateDecision:
        """Count one request for `client` and decide whether it is allowed.

        `client` is a client name, never a raw API key.
        """
        ...


def _window_id(now: float) -> int:
    return int(now // WINDOW_SECONDS)


def _decide(limit: int, count: int, now: float) -> RateDecision:
    # `count` includes the current request, so rejected requests also count toward the window.
    if count <= limit:
        return RateDecision(allowed=True, limit=limit, remaining=limit - count, retry_after_s=0)
    window_end = (_window_id(now) + 1) * WINDOW_SECONDS
    retry_after = max(1, math.ceil(window_end - now))
    return RateDecision(allowed=False, limit=limit, remaining=0, retry_after_s=retry_after)


def _fail_open(limit: int) -> RateDecision:
    return RateDecision(allowed=True, limit=limit, remaining=limit, retry_after_s=0)


class MemoryRateLimiter:
    """In-process limiter. Counters for windows older than the current one are dropped."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._counts: dict[tuple[str, int], int] = {}
        self._window = _window_id(clock.now())

    async def hit(self, client: str, limit_per_minute: int) -> RateDecision:
        now = self._clock.now()
        window = _window_id(now)
        if window > self._window:
            self._prune_before(window)
            self._window = window
        key = (client, window)
        count = self._counts.get(key, 0) + 1
        self._counts[key] = count
        return _decide(limit_per_minute, count, now)

    def _prune_before(self, window: int) -> None:
        self._counts = {key: n for key, n in self._counts.items() if key[1] >= window}


class RedisRateLimiter:
    """Redis-backed limiter shared across gateway processes.

    Fails open: if Redis is unavailable, requests are allowed.
    """

    def __init__(self, redis: Redis, clock: Clock, prefix: str = "rg:rl") -> None:
        self._redis = redis
        self._clock = clock
        self._prefix = prefix

    async def hit(self, client: str, limit_per_minute: int) -> RateDecision:
        now = self._clock.now()
        key = f"{self._prefix}:{client}:{_window_id(now)}"
        try:
            count = await self._incr(key)
        except RedisError:
            logger.warning("rate limiter unavailable, failing open for client=%s", client)
            return _fail_open(limit_per_minute)
        return _decide(limit_per_minute, count, now)

    async def _incr(self, key: str) -> int:
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, KEY_TTL_SECONDS)
            results = await pipe.execute()
        return int(results[0])
