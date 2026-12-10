from dataclasses import fields

from routeguard.storage.log_store import MemoryLogStore
from routeguard.storage.models import GuardEvent, RequestLog


def _rec(i: int) -> RequestLog:
    return RequestLog(
        id=f"id{i}",
        ts=1_700_000_000.0 + i,
        client="c",
        requested_model="auto",
        tier=None,
        complexity_score=None,
        provider=None,
        model=None,
        cache_hit=False,
        fallbacks=0,
        latency_ms=1.0,
        prompt_tokens=0,
        completion_tokens=0,
        cost_usd=0.0,
        status="ok",
        http_status=200,
        error_type=None,
        stream=False,
    )


async def test_memory_store_returns_newest_first():
    store = MemoryLogStore()
    for i in range(5):
        await store.write(_rec(i))

    recent = await store.recent(3)
    assert [r.id for r in recent] == ["id4", "id3", "id2"]
    assert len(await store.recent(100)) == 5
    assert await store.recent(0) == []
    await store.close()


async def test_memory_store_respects_max_records():
    store = MemoryLogStore(max_records=2)
    for i in range(4):
        await store.write(_rec(i))

    assert [r.id for r in await store.recent(10)] == ["id3", "id2"]
    # count() is all-time, not just what is still retained in memory
    assert await store.count() == 4


def test_request_log_holds_no_message_text():
    forbidden = ("message", "prompt_text", "content", "completion_text")
    for f in fields(RequestLog):
        for word in forbidden:
            assert word not in f.name, f"RequestLog field {f.name!r} may hold message text"


def _guard(i: int) -> GuardEvent:
    return GuardEvent(
        id=f"g{i}",
        ts=1_700_000_000.0 + i,
        request_id=f"id{i}",
        client="c",
        guard="pii_email",
        action="redact",
        count=i + 1,
    )


async def test_memory_store_guard_events_newest_first():
    store = MemoryLogStore()
    for i in range(5):
        await store.write_guard_event(_guard(i))

    recent = await store.recent_guard_events(3)
    assert [e.id for e in recent] == ["g4", "g3", "g2"]
    assert len(await store.recent_guard_events(100)) == 5
    assert await store.recent_guard_events(0) == []
    await store.close()


async def test_memory_store_guard_events_respect_max_records():
    store = MemoryLogStore(max_records=2)
    for i in range(4):
        await store.write_guard_event(_guard(i))

    assert [e.id for e in await store.recent_guard_events(10)] == ["g3", "g2"]


def test_guard_event_holds_no_matched_text():
    forbidden = ("message", "text", "content", "value", "match")
    for f in fields(GuardEvent):
        for word in forbidden:
            assert word not in f.name, f"GuardEvent field {f.name!r} may hold matched text"
