import pytest

from routeguard.stats import compute_stats, percentile
from routeguard.storage.models import RequestLog, estimate_cost


def _rec(**overrides) -> RequestLog:
    base = dict(
        id="x",
        ts=1_700_000_000.0,
        client="c",
        requested_model="auto",
        tier=None,
        complexity_score=None,
        provider=None,
        model=None,
        cache_hit=False,
        fallbacks=0,
        latency_ms=100.0,
        prompt_tokens=0,
        completion_tokens=0,
        cost_usd=0.0,
        status="ok",
        http_status=200,
        error_type=None,
        stream=False,
    )
    base.update(overrides)
    return RequestLog(**base)


def test_estimate_cost_per_million_tokens():
    assert estimate_cost(1_000_000, 500_000, 2.5, 10.0) == pytest.approx(7.5)
    assert estimate_cost(0, 0, 2.5, 10.0) == 0.0


def test_percentile_empty_is_none():
    assert percentile([], 50) is None


def test_percentile_single_value():
    assert percentile([7.0], 50) == 7.0
    assert percentile([7.0], 95) == 7.0


def test_percentile_nearest_rank_on_1_to_100():
    values = list(range(1, 101))
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile(values, 100) == 100
    assert percentile(values, 0) == 1


def test_percentile_does_not_require_sorted_input():
    assert percentile([30, 10, 20], 50) == 20


def test_compute_stats_empty():
    assert compute_stats([]) == {
        "window_requests": 0,
        "error_rate": 0.0,
        "client_error_rate": 0.0,
        "status_counts": {},
        "cache_hit_rate": 0.0,
        "fallback_rate": 0.0,
        "latency_ms": {
            "cached": {"p50": None, "p95": None, "count": 0},
            "uncached": {"p50": None, "p95": None, "count": 0},
        },
        "cost": {"total_usd": 0.0, "per_request_usd": 0.0},
        "tokens": {"prompt": 0, "completion": 0},
        "by_provider": {},
        "by_tier": {},
    }


def test_compute_stats_hand_built_window():
    records = [
        # 1. ok, uncached, no fallback
        _rec(
            tier="simple",
            provider="a",
            latency_ms=100.0,
            cost_usd=0.001,
            prompt_tokens=10,
            completion_tokens=5,
        ),
        # 2. ok, uncached, one fallback
        _rec(
            tier="complex",
            provider="b",
            latency_ms=300.0,
            fallbacks=1,
            cost_usd=0.002,
            prompt_tokens=20,
            completion_tokens=10,
        ),
        # 3. ok, non-stream cache hit (no cost, no tokens)
        _rec(provider="a", cache_hit=True, latency_ms=2.0),
        # 4. ok, streaming, never cached: left out of the cache-hit denominator
        _rec(
            provider="a",
            stream=True,
            latency_ms=150.0,
            cost_usd=0.004,
            prompt_tokens=40,
            completion_tokens=20,
        ),
        # 5. error: gateway/upstream failure, counts toward error_rate only
        _rec(
            status="error",
            http_status=500,
            error_type="upstream",
            tier="simple",
            provider="a",
            latency_ms=50.0,
        ),
        # 6. rate limited: client error, counts toward client_error_rate only
        _rec(status="rate_limited", http_status=429, latency_ms=1.0),
        # 7. bad request: client error, counts toward client_error_rate only
        _rec(status="bad_request", http_status=400, error_type="invalid_request", latency_ms=1.0),
        # 8. client closed a stream early: in status_counts and by_tier, in no rate
        _rec(
            status="client_disconnected",
            http_status=200,
            stream=True,
            tier="complex",
            latency_ms=80.0,
        ),
    ]

    stats = compute_stats(records)

    assert stats["window_requests"] == 8
    # 1 error / 8 records; client_disconnected is not an error
    assert stats["error_rate"] == 0.125
    # (1 rate_limited + 1 bad_request) / 8 records
    assert stats["client_error_rate"] == 0.25
    assert stats["status_counts"] == {
        "ok": 4,
        "error": 1,
        "rate_limited": 1,
        "bad_request": 1,
        "client_disconnected": 1,
    }
    # ok non-stream = records 1, 2, 3 (3); hits = record 3 (1); 1 / 3
    assert stats["cache_hit_rate"] == 0.3333
    # ok uncached = records 1, 2, 4 (3); with fallback = record 2 (1); 1 / 3
    assert stats["fallback_rate"] == 0.3333
    assert stats["latency_ms"]["cached"] == {"p50": 2.0, "p95": 2.0, "count": 1}
    # uncached latencies 100, 150, 300 -> nearest-rank p50 150, p95 300
    assert stats["latency_ms"]["uncached"] == {"p50": 150.0, "p95": 300.0, "count": 3}
    # ok only: 0.001 + 0.002 + 0.004 over 4 ok requests
    assert stats["cost"]["total_usd"] == pytest.approx(0.007)
    assert stats["cost"]["per_request_usd"] == pytest.approx(0.00175)
    assert stats["tokens"] == {"prompt": 70, "completion": 35}
    assert stats["by_provider"] == {"a": 2, "b": 1}  # ok, uncached only
    assert stats["by_tier"] == {"simple": 2, "complex": 2}  # all records with a tier


def test_error_rate_ignores_client_side_and_disconnect_statuses():
    records = [
        _rec(status="bad_request", http_status=400),
        _rec(status="rate_limited", http_status=429),
        _rec(status="client_disconnected", stream=True),
        _rec(status="client_disconnected", stream=True),
    ]
    stats = compute_stats(records)
    assert stats["error_rate"] == 0.0
    assert stats["client_error_rate"] == 0.5  # 2 of 4


def test_cache_hit_rate_excludes_streaming_ok_records():
    records = [
        _rec(cache_hit=True),  # ok non-stream hit
        _rec(stream=True),  # ok stream, never cached: not in denominator
    ]
    stats = compute_stats(records)
    assert stats["cache_hit_rate"] == 1.0  # 1 hit / 1 ok non-stream, not 1 / 2


def test_cache_hit_rate_with_only_streams_is_zero():
    stats = compute_stats([_rec(stream=True), _rec(stream=True, latency_ms=20.0)])
    assert stats["cache_hit_rate"] == 0.0


def test_compute_stats_no_ok_requests_avoids_division_by_zero():
    stats = compute_stats([_rec(status="error", http_status=502, error_type="upstream")])
    assert stats["error_rate"] == 1.0
    assert stats["client_error_rate"] == 0.0
    assert stats["cache_hit_rate"] == 0.0
    assert stats["fallback_rate"] == 0.0
    assert stats["cost"] == {"total_usd": 0.0, "per_request_usd": 0.0}
