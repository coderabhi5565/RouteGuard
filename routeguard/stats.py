"""Aggregate statistics over a window of RequestLog records."""

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

from routeguard.storage.models import RequestLog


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
    """Summarise a window of request logs. Cost and token totals cover ok requests only."""
    ok = [r for r in records if r.status == "ok"]
    cached = [r for r in ok if r.cache_hit]
    uncached = [r for r in ok if not r.cache_hit]
    fallback_hits = [r for r in uncached if r.fallbacks > 0]
    total_cost = sum(r.cost_usd for r in ok)

    return {
        "window_requests": len(records),
        "error_rate": _ratio(sum(1 for r in records if r.status != "ok"), len(records)),
        "status_counts": dict(Counter(r.status for r in records)),
        "cache_hit_rate": _ratio(len(cached), len(ok)),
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
