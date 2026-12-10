"""GET /health: public liveness plus per-provider breaker state. Always HTTP 200."""

from typing import Any

from fastapi import APIRouter, Request

from routeguard.app_state import AppState
from routeguard.breaker import BreakerState

router = APIRouter()


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    state: AppState = request.app.state.rg
    providers = {name: state.breakers.get(name).snapshot() for name in state.tier_providers}
    return {
        "status": "degraded" if _any_tier_down(state) else "ok",
        "providers": providers,
        "skipped_providers": state.skipped_providers,
    }


def _any_tier_down(state: AppState) -> bool:
    """True when some tier has usable providers and every one of them is open."""
    for entries in state.config.tiers.values():
        usable = [e.provider for e in entries if e.provider in state.tier_providers]
        if usable and all(state.breakers.get(name).state is BreakerState.OPEN for name in usable):
            return True
    return False
