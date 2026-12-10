"""OpenAI-compatible chat completions and model listing."""

import logging
import uuid
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError

from routeguard.app_state import AppState
from routeguard.auth import require_client
from routeguard.errors import ApiError, gateway_error_response, openai_error
from routeguard.gateway import GatewayError
from routeguard.guards.input_guard import InputGuardResult, apply_input_guards
from routeguard.guards.output_guard import StreamLeakGuard, block_completion, count_leaks
from routeguard.guards.types import GuardDecision
from routeguard.router import ROUTABLE_MODELS
from routeguard.schemas import ChatRequest
from routeguard.storage.models import GuardEvent

logger = logging.getLogger(__name__)

router = APIRouter()

_MAX_MODEL_LOG_CHARS = 100
_PII_BLOCK = (
    "pii_blocked",
    "request contains personal data (email, phone or card number) and this key is set to block it",
)
_INJECTION_BLOCK = ("prompt_injection", "request was blocked by the prompt-injection guard")


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(request: Request, client: str = Depends(require_client)) -> Response:
    state: AppState = request.app.state.rg
    request_id = uuid.uuid4().hex
    id_headers = {"x-request-id": request_id}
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
                client, "unknown", "rate_limited", 429, "rate_limited", request_id=request_id
            )
        return openai_error(
            429,
            "rate limit exceeded; retry after the time in Retry-After",
            "rate_limit_error",
            "rate_limited",
            headers={**rate_headers, **id_headers, "Retry-After": str(decision.retry_after_s)},
        )

    headers = {**rate_headers, **id_headers}
    try:
        req = await _parse_request(request, state, client, request_id)
        guarded = await _guard_request(state, client, req, request_id)
        if guarded.blocked_by is not None:
            guard = guarded.blocked_by.guard
            await state.gateway.log_rejection(
                client,
                req.model[:_MAX_MODEL_LOG_CHARS],
                "blocked",
                400,
                guard,
                request_id=request_id,
            )
            code, message = _PII_BLOCK if guard.startswith("pii_") else _INJECTION_BLOCK
            return openai_error(400, message, "invalid_request_error", code, headers=headers)

        # Only the redacted request goes to the gateway, so the cache key never holds raw PII.
        leak_guard = StreamLeakGuard(guarded.protected) if guarded.protected else None
        if req.stream:
            result = await state.gateway.stream(
                client,
                guarded.request,
                request_id=request_id,
                output_check=leak_guard.check if leak_guard else None,
            )
            events = result.events
            if leak_guard is not None:
                events = _report_stream_leak(state, client, request_id, events, leak_guard)
            return StreamingResponse(
                events,
                media_type="text/event-stream",
                headers={
                    **result.headers,
                    **headers,
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        resp = await state.gateway.complete(client, guarded.request, request_id=request_id)
        body = resp.body
        if guarded.protected:
            leaks = _count_response_leaks(body, guarded.protected)
            if leaks:
                body = block_completion(body)
                await _write_guard_events(
                    state, client, request_id, [GuardDecision("output_leak", "block", leaks)]
                )
        return JSONResponse(body, headers={**resp.headers, **headers})
    except GatewayError as exc:
        return gateway_error_response(exc, headers)
    except ApiError as exc:
        return openai_error(
            exc.status, exc.message, exc.type_, exc.code, {**headers, **(exc.headers or {})}
        )


@router.get("/v1/models")
async def list_models(_client: str = Depends(require_client)) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"id": name, "object": "model", "created": 0, "owned_by": "routeguard"}
            for name in ROUTABLE_MODELS
        ],
    }


async def _guard_request(
    state: AppState, client: str, req: ChatRequest, request_id: str
) -> InputGuardResult:
    """Run the input guards (when enabled) and record one GuardEvent per decision."""
    if not state.config.guardrails.enabled:
        return InputGuardResult(request=req, decisions=[], blocked_by=None, protected={})
    result = apply_input_guards(
        req, state.config.pii_action_for(client), state.config.injection_action_for(client)
    )
    await _write_guard_events(state, client, request_id, result.decisions)
    return result


async def _write_guard_events(
    state: AppState, client: str, request_id: str, decisions: list[GuardDecision]
) -> None:
    # A guard bookkeeping failure must never fail the request, so only the exception type is logged.
    for decision in decisions:
        try:
            await state.log_store.write_guard_event(
                GuardEvent(
                    id=uuid.uuid4().hex,
                    ts=state.clock.now(),
                    request_id=request_id,
                    client=client,
                    guard=decision.guard,
                    action=decision.action,
                    count=decision.count,
                )
            )
        except Exception as exc:
            logger.warning("guard event write failed: %s", type(exc).__name__)


async def _report_stream_leak(
    state: AppState,
    client: str,
    request_id: str,
    events: AsyncGenerator[bytes, None],
    leak_guard: StreamLeakGuard,
) -> AsyncGenerator[bytes, None]:
    """Pass SSE events through; after the stream ends, record an output_leak event if it fired."""
    try:
        async for event in events:
            yield event
    finally:
        await events.aclose()
        if leak_guard.leaked_count:
            await _write_guard_events(
                state,
                client,
                request_id,
                [GuardDecision("output_leak", "block", leak_guard.leaked_count)],
            )


def _count_response_leaks(body: dict[str, Any], protected: dict[str, set[str]]) -> int:
    choices = body.get("choices")
    if not isinstance(choices, list):
        return 0
    total = 0
    for choice in choices:
        message = choice.get("message") if isinstance(choice, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            total += count_leaks(content, protected)
    return total


async def _parse_request(
    request: Request, state: AppState, client: str, request_id: str
) -> ChatRequest:
    """Parse the body by hand so every failure is an OpenAI 400 that never echoes input."""
    try:
        raw = await request.json()
    except ValueError:
        await _log_bad_request(state, client, "unknown", request_id)
        raise ApiError(
            400, "request body is not valid JSON", "invalid_request_error", "invalid_request"
        ) from None

    model = raw.get("model") if isinstance(raw, dict) else None
    requested = model[:_MAX_MODEL_LOG_CHARS] if isinstance(model, str) else "unknown"
    try:
        return ChatRequest.model_validate(raw)
    except ValidationError as exc:
        await _log_bad_request(state, client, requested, request_id)
        fields = sorted({_field_path(err["loc"]) for err in exc.errors()})
        raise ApiError(
            400,
            "invalid field(s): " + ", ".join(fields),
            "invalid_request_error",
            "invalid_request",
        ) from None


async def _log_bad_request(state: AppState, client: str, requested: str, request_id: str) -> None:
    # Not throttled: it runs after the rate limit, so at most rpm rows per client per window.
    await state.gateway.log_rejection(
        client, requested, "bad_request", 400, "invalid_request", request_id=request_id
    )


def _field_path(loc: tuple[int | str, ...]) -> str:
    return ".".join(str(part) for part in loc) or "body"
