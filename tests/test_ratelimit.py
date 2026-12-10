from typing import Any

import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from redis.exceptions import ConnectionError as RedisConnectionError

from routeguard.clock import FakeClock
from routeguard.ratelimit import MemoryRateLimiter, RateLimiter, RedisRateLimiter

# Exactly 28_333_333 whole minutes since the epoch: the start of a window.
WINDOW_START = 60 * 28_333_333


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(start=WINDOW_START)


@pytest.fixture(params=["memory", "redis"])
def limiter(request: pytest.FixtureRequest, clock: FakeClock) -> RateLimiter:
    if request.param == "memory":
        return MemoryRateLimiter(clock)
    return RedisRateLimiter(FakeRedis(server=FakeServer()), clock)


class _FailingPipeline:
    async def __aenter__(self) -> "_FailingPipeline":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def incr(self, key: str) -> "_FailingPipeline":
        return self

    def expire(self, key: str, ttl: int) -> "_FailingPipeline":
        return self

    async def execute(self) -> list[Any]:
        raise RedisConnectionError("redis is down")


class _FailingRedis:
    def pipeline(self, transaction: bool = True) -> _FailingPipeline:
        return _FailingPipeline()


async def test_allows_up_to_limit_then_rejects(limiter: RateLimiter) -> None:
    for _ in range(3):
        assert (await limiter.hit("alice", 3)).allowed
    assert not (await limiter.hit("alice", 3)).allowed


async def test_remaining_counts_down(limiter: RateLimiter) -> None:
    remaining = [(await limiter.hit("alice", 3)).remaining for _ in range(3)]
    assert remaining == [2, 1, 0]

    rejected = await limiter.hit("alice", 3)
    assert rejected.remaining == 0


async def test_allowed_decision_has_zero_retry_after(limiter: RateLimiter) -> None:
    decision = await limiter.hit("alice", 3)
    assert decision.allowed
    assert decision.limit == 3
    assert decision.retry_after_s == 0


async def test_retry_after_is_seconds_until_window_end(
    limiter: RateLimiter, clock: FakeClock
) -> None:
    await limiter.hit("alice", 1)

    clock.advance(15)
    rejected = await limiter.hit("alice", 1)
    assert not rejected.allowed
    assert rejected.retry_after_s == 45

    clock.advance(44.5)  # now 59.5s into the window
    rejected = await limiter.hit("alice", 1)
    assert not rejected.allowed
    assert rejected.retry_after_s == 1


async def test_new_window_resets_count(limiter: RateLimiter, clock: FakeClock) -> None:
    assert (await limiter.hit("alice", 1)).allowed
    assert not (await limiter.hit("alice", 1)).allowed

    clock.advance(60)
    decision = await limiter.hit("alice", 1)
    assert decision.allowed
    assert decision.remaining == 0


async def test_clients_are_independent(limiter: RateLimiter) -> None:
    assert (await limiter.hit("alice", 1)).allowed
    assert not (await limiter.hit("alice", 1)).allowed
    assert (await limiter.hit("bob", 1)).allowed


async def test_limit_change_between_calls(limiter: RateLimiter) -> None:
    assert (await limiter.hit("alice", 2)).remaining == 1

    # Lowered limit: the second request is now over the limit.
    lowered = await limiter.hit("alice", 1)
    assert not lowered.allowed
    assert lowered.limit == 1
    assert lowered.remaining == 0

    # Raised limit: the same window count is admitted under the new limit.
    raised = await limiter.hit("alice", 5)
    assert raised.allowed
    assert raised.limit == 5
    assert raised.remaining == 2


async def test_redis_key_uses_prefix_client_and_window(clock: FakeClock) -> None:
    redis = FakeRedis(server=FakeServer())
    limiter = RedisRateLimiter(redis, clock, prefix="test:rl")

    await limiter.hit("alice", 10)

    key = f"test:rl:alice:{WINDOW_START // 60}"
    assert await redis.get(key) == b"1"
    assert 0 < await redis.ttl(key) <= 120


async def test_redis_error_fails_open(clock: FakeClock) -> None:
    limiter = RedisRateLimiter(_FailingRedis(), clock)  # type: ignore[arg-type]

    decision = await limiter.hit("alice", 4)

    assert decision.allowed
    assert decision.limit == 4
    assert decision.remaining == 4
    assert decision.retry_after_s == 0


async def test_memory_prunes_old_windows(clock: FakeClock) -> None:
    limiter = MemoryRateLimiter(clock)
    await limiter.hit("alice", 10)
    await limiter.hit("bob", 10)
    assert len(limiter._counts) == 2

    clock.advance(60)
    await limiter.hit("carol", 10)

    assert set(limiter._counts) == {("carol", WINDOW_START // 60 + 1)}
