"""Postgres-backed request log store (asyncpg)."""

from __future__ import annotations

import logging
from dataclasses import asdict, fields
from datetime import UTC, datetime
from typing import Any

import asyncpg

from routeguard.storage.models import GuardEvent, RequestLog

logger = logging.getLogger(__name__)

_COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(RequestLog))
_GUARD_COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(GuardEvent))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS request_logs (
    id TEXT PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL,
    client TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    tier TEXT,
    complexity_score DOUBLE PRECISION,
    provider TEXT,
    model TEXT,
    cache_hit BOOLEAN NOT NULL,
    fallbacks INTEGER NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_usd DOUBLE PRECISION NOT NULL,
    status TEXT NOT NULL,
    http_status INTEGER NOT NULL,
    error_type TEXT,
    stream BOOLEAN NOT NULL
);
CREATE INDEX IF NOT EXISTS request_logs_ts_idx ON request_logs (ts DESC);
CREATE TABLE IF NOT EXISTS guard_events (
    id TEXT PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL,
    request_id TEXT NOT NULL,
    client TEXT NOT NULL,
    guard TEXT NOT NULL,
    action TEXT NOT NULL,
    count INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS guard_events_ts_idx ON guard_events (ts DESC);
CREATE INDEX IF NOT EXISTS guard_events_request_id_idx ON guard_events (request_id);
"""

_INSERT = (
    f"INSERT INTO request_logs ({', '.join(_COLUMNS)}) "
    f"VALUES ({', '.join(f'${i}' for i in range(1, len(_COLUMNS) + 1))})"
)
_SELECT_RECENT = f"SELECT {', '.join(_COLUMNS)} FROM request_logs ORDER BY ts DESC LIMIT $1"
_GUARD_INSERT = (
    f"INSERT INTO guard_events ({', '.join(_GUARD_COLUMNS)}) "
    f"VALUES ({', '.join(f'${i}' for i in range(1, len(_GUARD_COLUMNS) + 1))})"
)
_SELECT_RECENT_GUARD = (
    f"SELECT {', '.join(_GUARD_COLUMNS)} FROM guard_events ORDER BY ts DESC LIMIT $1"
)


def _to_row(record: RequestLog) -> tuple[Any, ...]:
    data = asdict(record)
    data["ts"] = datetime.fromtimestamp(record.ts, UTC)
    return tuple(data[name] for name in _COLUMNS)


def _from_row(row: asyncpg.Record) -> RequestLog:
    data = dict(row)
    data["ts"] = data["ts"].timestamp()
    return RequestLog(**data)


def _guard_to_row(event: GuardEvent) -> tuple[Any, ...]:
    data = asdict(event)
    data["ts"] = datetime.fromtimestamp(event.ts, UTC)
    return tuple(data[name] for name in _GUARD_COLUMNS)


def _guard_from_row(row: asyncpg.Record) -> GuardEvent:
    data = dict(row)
    data["ts"] = data["ts"].timestamp()
    return GuardEvent(**data)


class PostgresLogStore:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    @classmethod
    async def connect(cls, dsn: str) -> PostgresLogStore:
        pool = await asyncpg.create_pool(dsn=dsn, min_size=1, max_size=5)
        store = cls(pool)
        async with pool.acquire() as conn:
            await conn.execute(_SCHEMA)
        return store

    async def write(self, record: RequestLog) -> None:
        # Logging must never fail a user request, so errors are downgraded to a warning.
        try:
            async with self._pool.acquire() as conn:
                await conn.execute(_INSERT, *_to_row(record))
        except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError) as exc:
            logger.warning("failed to write request log %s: %s", record.id, exc)

    async def recent(self, limit: int) -> list[RequestLog]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(_SELECT_RECENT, limit)
        return [_from_row(row) for row in rows]

    async def count(self) -> int:
        async with self._pool.acquire() as conn:
            return int(await conn.fetchval("SELECT count(*) FROM request_logs"))

    async def write_guard_event(self, event: GuardEvent) -> None:
        # Same policy as write(): a guard bookkeeping failure must not fail the request.
        try:
            async with self._pool.acquire() as conn:
                await conn.execute(_GUARD_INSERT, *_guard_to_row(event))
        except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError) as exc:
            logger.warning("failed to write guard event %s: %s", event.id, exc)

    async def recent_guard_events(self, limit: int) -> list[GuardEvent]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(_SELECT_RECENT_GUARD, limit)
        return [_guard_from_row(row) for row in rows]

    async def close(self) -> None:
        await self._pool.close()
