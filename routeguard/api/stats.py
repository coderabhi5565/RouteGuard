"""GET /stats: aggregate view over the most recent logged requests (authenticated)."""

from typing import Any

from fastapi import APIRouter, Depends, Request

from routeguard.app_state import AppState
from routeguard.auth import require_client
from routeguard.stats import compute_guard_stats, compute_stats

router = APIRouter()


@router.get("/stats")
async def get_stats(request: Request, _client: str = Depends(require_client)) -> dict[str, Any]:
    state: AppState = request.app.state.rg
    records = await state.log_store.recent(state.config.stats.window)
    body = compute_stats(records)
    body["total_requests"] = await state.log_store.count()
    body["window_size"] = state.config.stats.window
    guard_events = await state.log_store.recent_guard_events(state.config.stats.window)
    body["guards"] = compute_guard_stats(guard_events)
    return body
