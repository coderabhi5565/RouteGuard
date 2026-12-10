"""Streaming half of the gateway: wait for first content, commit, then relay SSE events."""

import copy
import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from routeguard.breaker import CircuitBreaker
from routeguard.guards.output_guard import StreamOutputFilter
from routeguard.providers.base import InvalidResponse
from routeguard.validation import chunk_text, chunk_usage

logger = logging.getLogger(__name__)

Chunk = dict[str, Any]

DONE_EVENT = b"data: [DONE]\n\n"
INTERRUPTED_EVENT = (
    b'data: {"error": {"message": "upstream stream interrupted", "type": "upstream_error"}}\n\n'
)


@dataclass(frozen=True)
class StreamResult:
    """What the gateway needs to write the one log record for a finished stream."""

    status: str  # "ok" | "client_disconnected" | "error"
    error_type: str | None
    prompt_tokens: int
    completion_tokens: int


FinishCallback = Callable[[StreamResult], Awaitable[None]]


def has_content(chunk: Chunk) -> bool:
    """True when the chunk carries text or tool-call deltas (safe to commit to)."""
    if chunk_text(chunk):
        return True
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return False
    delta = choices[0].get("delta")
    calls = delta.get("tool_calls") if isinstance(delta, dict) else None
    return isinstance(calls, list) and len(calls) > 0


async def buffer_until_content(agen: AsyncGenerator[Chunk, None]) -> list[Chunk]:
    """Pull chunks until one has content. Raises InvalidResponse if the stream ends first.

    On any error the provider generator is closed before the error propagates.
    """
    buffer: list[Chunk] = []
    try:
        while True:
            try:
                chunk = await anext(agen)
            except StopAsyncIteration:
                raise InvalidResponse("stream ended before any content") from None
            buffer.append(chunk)
            if has_content(chunk):
                return buffer
    except BaseException:
        await agen.aclose()
        raise


async def _chunks(buffered: list[Chunk], agen: AsyncGenerator[Chunk, None]) -> AsyncIterator[Chunk]:
    for chunk in buffered:
        yield chunk
    async for chunk in agen:
        yield chunk


async def relay_events(
    agen: AsyncGenerator[Chunk, None],
    buffered: list[Chunk],
    breaker: CircuitBreaker,
    prompt_chars: int,
    finish: FinishCallback,
    output_filter: StreamOutputFilter | None = None,
) -> AsyncGenerator[bytes, None]:
    """Yield SSE bytes for the buffered and remaining chunks, then [DONE].

    If `output_filter` reports a leak, the chunk is withheld, a final content_filter chunk is
    sent instead, the upstream is closed, and the log gets error_type "output_blocked". Text the
    filter holds back is sent before the finish chunk or before [DONE].

    Calls `finish` exactly once, from finally, so disconnects and errors are logged too.
    """
    chunks = _chunks(buffered, agen)
    usage: tuple[int, int] | None = None
    text_chars = 0
    status, error_type = "client_disconnected", None
    leaked = False
    last_chunk: Chunk | None = None
    try:
        try:
            async for chunk in chunks:
                last_chunk = chunk
                usage = chunk_usage(chunk) or usage
                text_chars += len(chunk_text(chunk))
                if output_filter is None:
                    yield _sse_data(chunk)
                    continue
                out, leaked = _filter_chunk(chunk, output_filter)
                if leaked:
                    error_type = "output_blocked"
                    yield _sse_data(_filtered_chunk(chunk))
                    break
                for item in out:
                    yield _sse_data(item)
        except Exception:
            # Headers are already sent, so the only option is an error event and no [DONE].
            breaker.record_failure()
            logger.warning("upstream stream failed after the response was committed")
            status, error_type = "error", "stream_interrupted"
            yield INTERRUPTED_EVENT
            return
        if output_filter is not None and not leaked and last_chunk is not None:
            # No finish chunk carried the held text out, so send it before [DONE].
            held = output_filter.flush()
            if held:
                yield _sse_data(_content_chunk(last_chunk, held))
        # Every chunk is delivered at this point; a disconnect during [DONE] is still a success.
        status = "ok"
        yield DONE_EVENT
    finally:
        try:
            await chunks.aclose()
            await agen.aclose()
        finally:
            # Logging must happen even if closing the provider generator raises.
            if usage is not None:
                prompt_tokens, completion_tokens = usage
            else:
                prompt_tokens = max(1, prompt_chars // 4)
                completion_tokens = max(1, text_chars // 4)
            await finish(StreamResult(status, error_type, prompt_tokens, completion_tokens))


def _sse_data(chunk: Chunk) -> bytes:
    return b"data: " + json.dumps(chunk).encode() + b"\n\n"


def _filter_chunk(chunk: Chunk, output_filter: StreamOutputFilter) -> tuple[list[Chunk], bool]:
    """Chunks to send in place of `chunk`, and whether the filter reported a leak.

    Chunks without text pass through unchanged, except that held text is sent just before a
    chunk with a finish_reason. Upstream chunk dicts are never mutated.
    """
    if chunk_text(chunk):
        safe, leaked = output_filter.feed(chunk_text(chunk))
        if leaked:
            return [], True
        chunk = _with_content(chunk, safe)
        if chunk is None:
            return [], False
    if _finish_reason(chunk) is None:
        return [chunk], False

    out: list[Chunk] = []
    if chunk_text(chunk):
        # Text on the finish chunk itself is sent before the held text, then the finish alone.
        out.append(_without_finish(chunk))
        chunk = _without_content(chunk)
    held = output_filter.flush()
    if held:
        out.append(_content_chunk(chunk, held))
    out.append(chunk)
    return out, False


def _with_content(chunk: Chunk, content: str) -> Chunk | None:
    """Copy of `chunk` with delta content replaced by `content`, or removed when it is empty.

    Returns None when nothing is left to send: no content, no finish_reason, no usage, no delta.
    """
    out = copy.deepcopy(chunk)
    delta = out["choices"][0]["delta"]
    if content:
        delta["content"] = content
    else:
        delta.pop("content", None)
    if content or delta or _finish_reason(out) is not None or "usage" in out:
        return out
    return None


def _without_finish(chunk: Chunk) -> Chunk:
    out = copy.deepcopy(chunk)
    out["choices"][0]["finish_reason"] = None
    return out


def _without_content(chunk: Chunk) -> Chunk:
    out = copy.deepcopy(chunk)
    out["choices"][0]["delta"].pop("content", None)
    return out


def _finish_reason(chunk: Chunk) -> str | None:
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    return choices[0].get("finish_reason")


def _content_chunk(chunk: Chunk, text: str) -> Chunk:
    """A content-only chunk with the same id, object, created and model as `chunk`."""
    meta = {key: chunk[key] for key in ("id", "object", "created", "model") if key in chunk}
    return {**meta, "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}


def _filtered_chunk(chunk: Chunk) -> Chunk:
    """Replaces a withheld chunk: same id, object, created and model, empty delta."""
    meta = {key: chunk[key] for key in ("id", "object", "created", "model") if key in chunk}
    return {**meta, "choices": [{"index": 0, "delta": {}, "finish_reason": "content_filter"}]}
