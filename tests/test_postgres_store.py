import os
import time
from dataclasses import fields

import asyncpg
import pytest

from routeguard.storage.models import GuardEvent, RequestLog
from routeguard.storage.postgres import PostgresLogStore

DSN = os.environ.get("TEST_DATABASE_URL")


def _rec(i: int, base_ts: float) -> RequestLog:
    return RequestLog(
        id=f"pg-test-{i}",
        ts=base_ts + i,
        client="client-a",
        requested_model="auto",
        tier="simple" if i % 2 == 0 else None,
        complexity_score=0.25 * i if i % 2 == 0 else None,
        provider="openai" if i else None,
        model="gpt-x",
        cache_hit=bool(i % 2),
        fallbacks=i,
        latency_ms=12.5 + i,
        prompt_tokens=100 + i,
        completion_tokens=20 + i,
        cost_usd=0.000123 * (i + 1),
        status="ok" if i < 2 else "error",
        http_status=200 if i < 2 else 500,
        error_type=None if i < 2 else "upstream",
        stream=bool(i % 2),
    )


@pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")
async def test_postgres_round_trip_newest_first():
    store = await PostgresLogStore.connect(DSN)
    try:
        base_ts = time.time()
        written = [_rec(i, base_ts) for i in range(3)]
        for record in written:
            await store.write(record)

        assert await store.count() == 3
        recent = await store.recent(3)
        assert [r.id for r in recent] == ["pg-test-2", "pg-test-1", "pg-test-0"]
        for got, want in zip(recent, reversed(written), strict=True):
            for f in fields(RequestLog):
                if f.name == "ts":
                    assert abs(got.ts - want.ts) < 0.001
                else:
                    assert getattr(got, f.name) == getattr(want, f.name), f.name
    finally:
        await store.close()
        conn = await asyncpg.connect(DSN)
        try:
            await conn.execute("DROP TABLE IF EXISTS request_logs")
        finally:
            await conn.close()


class _FailingPool:
    def acquire(self):
        raise OSError("database unreachable")


async def test_write_swallows_storage_errors(caplog):
    store = PostgresLogStore(_FailingPool())  # type: ignore[arg-type]
    await store.write(_rec(0, 1_700_000_000.0))  # must not raise
    assert "failed to write request log" in caplog.text


def _guard(i: int, base_ts: float) -> GuardEvent:
    return GuardEvent(
        id=f"pg-guard-{i}",
        ts=base_ts + i,
        request_id=f"pg-test-{i}",
        client="client-a",
        guard=("pii_email", "injection", "output_leak")[i % 3],
        action=("redact", "block", "flag")[i % 3],
        count=i + 1,
    )


@pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")
async def test_postgres_guard_events_round_trip_newest_first():
    store = await PostgresLogStore.connect(DSN)
    try:
        base_ts = time.time()
        written = [_guard(i, base_ts) for i in range(3)]
        for event in written:
            await store.write_guard_event(event)

        recent = await store.recent_guard_events(3)
        assert [e.id for e in recent] == ["pg-guard-2", "pg-guard-1", "pg-guard-0"]
        for got, want in zip(recent, reversed(written), strict=True):
            for f in fields(GuardEvent):
                if f.name == "ts":
                    assert abs(got.ts - want.ts) < 0.001
                else:
                    assert getattr(got, f.name) == getattr(want, f.name), f.name
    finally:
        await store.close()
        conn = await asyncpg.connect(DSN)
        try:
            await conn.execute("DROP TABLE IF EXISTS guard_events")
        finally:
            await conn.close()


async def test_write_guard_event_swallows_storage_errors(caplog):
    store = PostgresLogStore(_FailingPool())  # type: ignore[arg-type]
    await store.write_guard_event(_guard(0, 1_700_000_000.0))  # must not raise
    assert "failed to write guard event" in caplog.text
