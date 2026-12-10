"""Checks upstream OpenAI-format responses before the gateway uses them.

Error messages here never include the body: it may contain prompt or response text.
"""

from typing import Any

from routeguard.providers.base import Completion, InvalidResponse


def parse_completion(body: object) -> Completion:
    """Validate a non-streaming chat completion and extract its text and token counts."""
    if not isinstance(body, dict):
        raise InvalidResponse("response is not a JSON object")
    message = _first_message(body)
    usage = body.get("usage")
    return Completion(
        content=_message_text(message),
        prompt_tokens=_int_field(usage, "prompt_tokens") or 0,
        completion_tokens=_int_field(usage, "completion_tokens") or 0,
        body=body,
    )


def chunk_text(chunk: dict) -> str:
    """Delta text of a streaming chunk, or "" when the chunk carries none."""
    choices = _get(chunk, "choices")
    if not isinstance(choices, list) or not choices:
        return ""
    text = _get(_get(choices[0], "delta"), "content")
    return text if isinstance(text, str) else ""


def chunk_usage(chunk: dict) -> tuple[int, int] | None:
    """(prompt_tokens, completion_tokens) if the chunk reports usage with int counts."""
    usage = _get(chunk, "usage")
    if not isinstance(usage, dict):
        return None
    prompt = _int_field(usage, "prompt_tokens")
    completion = _int_field(usage, "completion_tokens")
    if prompt is None or completion is None:
        return None
    return prompt, completion


def _first_message(body: dict[str, Any]) -> dict[str, Any]:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise InvalidResponse("response has no choices")
    message = _get(choices[0], "message")
    if not isinstance(message, dict):
        raise InvalidResponse("response choice has no message")
    return message


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content
    # A tool-call turn may legitimately have no text content.
    if _has_tool_calls(message):
        return ""
    raise InvalidResponse("response has empty content")


def _has_tool_calls(message: dict[str, Any]) -> bool:
    calls = message.get("tool_calls")
    return isinstance(calls, list) and len(calls) > 0


def _get(obj: object, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else None


def _int_field(obj: object, key: str) -> int | None:
    value = _get(obj, key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None
