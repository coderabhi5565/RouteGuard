"""Maps the client's requested model name to a provider tier."""

from dataclasses import dataclass

from routeguard.config import Tier
from routeguard.scorer import score_complexity, tier_for_score

ROUTABLE_MODELS = ("auto", "cheap", "strong")

_FORCED_TIERS: dict[str, Tier] = {"cheap": "cheap", "strong": "strong"}


class UnknownModelError(ValueError):
    """Raised when the requested model is not a routable name."""


@dataclass(frozen=True)
class RouteDecision:
    tier: Tier
    # None when the client forced the tier and no scoring happened.
    score: float | None


def resolve_route(requested_model: str, prompt_text: str, strong_threshold: float) -> RouteDecision:
    """Pick a tier for a request. "cheap" and "strong" force it; "auto" scores the prompt."""
    name = requested_model.strip().lower()
    if name in _FORCED_TIERS:
        return RouteDecision(tier=_FORCED_TIERS[name], score=None)
    if name == "auto":
        score = score_complexity(prompt_text)
        return RouteDecision(tier=tier_for_score(score, strong_threshold), score=score)
    allowed = ", ".join(ROUTABLE_MODELS)
    raise UnknownModelError(f"unknown model {requested_model!r}; allowed values: {allowed}")
