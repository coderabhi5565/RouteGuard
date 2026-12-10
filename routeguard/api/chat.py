"""OpenAI-compatible chat completions and model listing."""

from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError

from routeguard.app_state import AppState
from routeguard.auth import require_client
from routeguard.errors import ApiError, openai_error
from routeguard.router import ROUTABLE_MODELS
from routeguard.schemas import ChatRequest

router = APIRouter()

_MAX_MODEL_LOG_CHARS = 100


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(request: Request, client: str = Depends(require_client)) -> Response:
    state: AppState = request.app.state.rg
    limit = state.config.rpm_for(client)
    decision = await state.rate_limiter.hit(client, limit)
    rate_headers = {
        "X-RateLimit-Limit": str(decision.limit),
        "X-RateLimit-Remaining": str(decision.remaining),
    }
    if not decision.allowed:
        # One row per client per window at most, so a client over its limit can't flood the log.
        if state.rejection_throttle.should_log(client, state.clock.now()):
            await state.gateway.log_rejection(
                client, "unknown", "rate_limited", 429, "rate_limited"
            )
        return openai_error(
            429,
            "rate limit exceeded; retry after the time in Retry-After",
            "rate_limit_error",
            "rate_limited",
            headers={**rate_headers, "Retry-After": str(decision.retry_after_s)},
        )

    req = await _parse_request(request, state, client)

    if req.stream:
        result = await state.gateway.stream(client, req)
        headers = {
            **result.headers,
            **rate_headers,
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
        return StreamingResponse(result.events, media_type="text/event-stream", headers=headers)

    resp = await state.gateway.complete(client, req)
    return JSONResponse(resp.body, headers={**resp.headers, **rate_headers})


@router.get("/v1/models")
async def list_models(_client: str = Depends(require_client)) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"id": name, "object": "model", "created": 0, "owned_by": "routeguard"}
            for name in ROUTABLE_MODELS
        ],
    }


async def _parse_request(request: Request, state: AppState, client: str) -> ChatRequest:
    """Parse the body by hand so every failure is an OpenAI 400 that never echoes input."""
    try:
        raw = await request.json()
    except ValueError:
        await _log_bad_request(state, client, "unknown")
        raise ApiError(
            400, "request body is not valid JSON", "invalid_request_error", "invalid_request"
        ) from None

    model = raw.get("model") if isinstance(raw, dict) else None
    requested = model[:_MAX_MODEL_LOG_CHARS] if isinstance(model, str) else "unknown"
    try:
        return ChatRequest.model_validate(raw)
    except ValidationError as exc:
        await _log_bad_request(state, client, requested)
        fields = sorted({_field_path(err["loc"]) for err in exc.errors()})
        raise ApiError(
            400,
            "invalid field(s): " + ", ".join(fields),
            "invalid_request_error",
            "invalid_request",
        ) from None


async def _log_bad_request(state: AppState, client: str, requested: str) -> None:
    # Not throttled: it runs after the rate limit, so at most rpm rows per client per window.
    await state.gateway.log_rejection(client, requested, "bad_request", 400, "invalid_request")


def _field_path(loc: tuple[int | str, ...]) -> str:
    return ".".join(str(part) for part in loc) or "body"
