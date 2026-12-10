"""Postgres-backed request log store (asyncpg)."""

from __future__ import annotations

import logging
from dataclasses import asdict, fields
from datetime import UTC, datetime
from typing import Any

import asyncpg

from routeguard.storage.models import RequestLog

logger = logging.getLogger(__name__)

_COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(RequestLog))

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
"""

_INSERT = (
    f"INSERT INTO request_logs ({', '.join(_COLUMNS)}) "
    f"VALUES ({', '.join(f'${i}' for i in range(1, len(_COLUMNS) + 1))})"
)
_SELECT_RECENT = f"SELECT {', '.join(_COLUMNS)} FROM request_logs ORDER BY ts DESC LIMIT $1"


def _to_row(record: RequestLog) -> tuple[Any, ...]:
    data = asdict(record)
    data["ts"] = datetime.fromtimestamp(record.ts, UTC)
    return tuple(data[name] for name in _COLUMNS)


def _from_row(row: asyncpg.Record) -> RequestLog:
    data = dict(row)
    data["ts"] = data["ts"].timestamp()
    return RequestLog(**data)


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

    async def close(self) -> None:
        await self._pool.close()
