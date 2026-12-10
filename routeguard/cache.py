"""Exact-match response cache for deterministic requests (temperature 0, not streaming)."""

import hashlib
import json
import logging
from typing import Any, Protocol

from redis.asyncio import Redis
from redis.exceptions import RedisError

from routeguard.clock import Clock
from routeguard.schemas import ChatRequest

logger = logging.getLogger(__name__)


def is_cacheable(request: ChatRequest) -> bool:
    # A missing temperature means the provider default, which is not guaranteed to be 0.
    return not request.stream and request.temperature is not None and request.temperature == 0


# Request fields that never change the completion, so they are left out of the key.
CACHE_IGNORED_FIELDS = ("stream", "stream_options", "user")


def cache_key(request: ChatRequest, prefix: str = "rg:cache") -> str:
    # The whole request (including unknown pass-through fields) is keyed, so any parameter that
    # reaches the provider is part of the key. The requested model (e.g. "auto"), not the
    # resolved upstream model, is part of the dump.
    payload = request.model_dump(exclude_none=True)
    for field in CACHE_IGNORED_FIELDS:
        payload.pop(field, None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{prefix}:{digest}"


class ResponseCache(Protocol):
    async def get(self, key: str) -> dict[str, Any] | None: ...

    async def set(self, key: str, value: dict[str, Any], ttl_s: int) -> None: ...


class MemoryCache:
    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._entries: dict[str, tuple[float, dict[str, Any]]] = {}

    async def get(self, key: str) -> dict[str, Any] | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if self._clock.now() >= expires_at:
            del self._entries[key]
            return None
        return value

    async def set(self, key: str, value: dict[str, Any], ttl_s: int) -> None:
        self._entries[key] = (self._clock.now() + ttl_s, value)


class RedisCache:
    def __init__(self, redis: Redis, clock: Clock) -> None:
        self._redis = redis
        self._clock = clock

    async def get(self, key: str) -> dict[str, Any] | None:
        try:
            raw = await self._redis.get(key)
        except RedisError as exc:
            _log_redis_error("get", key, exc)
            return None
        if raw is None:
            return None
        return self._decode(raw)

    async def set(self, key: str, value: dict[str, Any], ttl_s: int) -> None:
        try:
            # expires_at is checked on read so TTLs follow the injected clock; EX only cleans up.
            data = json.dumps({"expires_at": self._clock.now() + ttl_s, "value": value})
            await self._redis.set(key, data, ex=ttl_s)
        except (RedisError, TypeError, ValueError) as exc:
            _log_redis_error("set", key, exc)

    def _decode(self, raw: bytes | str) -> dict[str, Any] | None:
        try:
            entry = json.loads(raw)
            expires_at = float(entry["expires_at"])
            value = entry["value"]
        except (ValueError, TypeError, KeyError):
            logger.warning("cache entry is corrupt; treating as miss")
            return None
        if self._clock.now() >= expires_at or not isinstance(value, dict):
            return None
        return value


def _log_redis_error(op: str, key: str, exc: Exception) -> None:
    # Only a short key prefix and the error type are logged; never values.
    logger.warning("response cache %s failed (%s) for key %s...", op, type(exc).__name__, key[:12])
