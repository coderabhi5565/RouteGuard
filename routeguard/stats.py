"""Aggregate statistics over a window of RequestLog records."""

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

from routeguard.storage.models import GuardEvent, RequestLog

# Statuses caused by the caller, not by the gateway or its upstreams.
# "blocked": the request was refused by a guardrail (PII or prompt injection) on a block-mode key.
CLIENT_ERROR_STATUSES = ("bad_request", "rate_limited", "blocked")


def percentile(values: Sequence[float], p: float) -> float | None:
    """Nearest-rank percentile; `p` is in [0, 100]. Returns None for empty input."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(p * len(ordered) / 100)
    index = min(max(rank, 1), len(ordered)) - 1
    return ordered[index]


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _latency_summary(records: Sequence[RequestLog]) -> dict[str, Any]:
    latencies = [r.latency_ms for r in records]
    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)
    return {
        "p50": round(p50, 1) if p50 is not None else None,
        "p95": round(p95, 1) if p95 is not None else None,
        "count": len(latencies),
    }


def compute_stats(records: Sequence[RequestLog]) -> dict[str, Any]:
    """Summarise a window of request logs.

    Rates (numerator / denominator):
    - error_rate: records with status "error" / all records. Gateway and upstream failures only.
    - client_error_rate: records with status "bad_request", "rate_limited" or "blocked" /
      all records.
    - cache_hit_rate: ok, non-stream records with cache_hit / ok, non-stream records.
      Streaming responses are never cached, so they are left out of the denominator.
    - fallback_rate: ok, uncached records with fallbacks > 0 / ok, uncached records.

    "client_disconnected" records count in status_counts only, not in any rate.

    Latency, cost, token and by_provider figures cover status "ok" only. "client_disconnected"
    is left out for simplicity, even though the upstream call may have completed.
    """
    ok = [r for r in records if r.status == "ok"]
    cached = [r for r in ok if r.cache_hit]
    uncached = [r for r in ok if not r.cache_hit]
    fallback_hits = [r for r in uncached if r.fallbacks > 0]
    ok_non_stream = [r for r in ok if not r.stream]
    ok_non_stream_hits = [r for r in ok_non_stream if r.cache_hit]
    total_cost = sum(r.cost_usd for r in ok)

    return {
        "window_requests": len(records),
        "error_rate": _ratio(sum(1 for r in records if r.status == "error"), len(records)),
        "client_error_rate": _ratio(
            sum(1 for r in records if r.status in CLIENT_ERROR_STATUSES), len(records)
        ),
        "status_counts": dict(Counter(r.status for r in records)),
        "cache_hit_rate": _ratio(len(ok_non_stream_hits), len(ok_non_stream)),
        "fallback_rate": _ratio(len(fallback_hits), len(uncached)),
        "latency_ms": {
            "cached": _latency_summary(cached),
            "uncached": _latency_summary(uncached),
        },
        "cost": {
            "total_usd": round(total_cost, 8),
            "per_request_usd": round(total_cost / len(ok), 8) if ok else 0.0,
        },
        "tokens": {
            "prompt": sum(r.prompt_tokens for r in ok),
            "completion": sum(r.completion_tokens for r in ok),
        },
        "by_provider": dict(Counter(r.provider for r in uncached if r.provider is not None)),
        "by_tier": dict(Counter(r.tier for r in records if r.tier is not None)),
    }


def compute_guard_stats(events: Sequence[GuardEvent]) -> dict[str, Any]:
    """Count guard decisions by guard and action. Counts events, not matches."""
    by_guard: dict[str, Counter[str]] = {}
    for event in events:
        by_guard.setdefault(event.guard, Counter())[event.action] += 1
    return {
        "total": len(events),
        "by_guard": {guard: dict(actions) for guard, actions in by_guard.items()},
    }
