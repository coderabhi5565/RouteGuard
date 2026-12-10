"""Per-request log record and cost helper."""

from dataclasses import dataclass


@dataclass
class RequestLog:
    """One row per gateway request.

    Must never hold prompt or completion text. Only metadata (model, tokens, latency,
    status, cost) may be recorded; message content stays out of logs by design.
    """

    id: str
    ts: float
    client: str
    requested_model: str
    tier: str | None
    complexity_score: float | None
    provider: str | None
    model: str | None
    cache_hit: bool
    fallbacks: int
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    status: str  # "ok" | "error" | "rate_limited" | "bad_request"
    http_status: int
    error_type: str | None
    stream: bool


def estimate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    price_in_per_mtok: float,
    price_out_per_mtok: float,
) -> float:
    """Return USD cost given per-million-token prices."""
    return (prompt_tokens * price_in_per_mtok + completion_tokens * price_out_per_mtok) / 1_000_000
