from typing import Any

import pytest

from routeguard.providers.base import Completion, InvalidResponse
from routeguard.validation import chunk_text, chunk_usage, parse_completion


def _body(content: Any = "hello", **message_extra: Any) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content, **message_extra}
    return {"choices": [{"index": 0, "message": message}]}


def test_valid_body_returns_completion() -> None:
    body = _body("hi there")
    result = parse_completion(body)
    assert isinstance(result, Completion)
    assert result.content == "hi there"
    assert result.body is body


def test_tokens_parsed_from_usage() -> None:
    body = _body()
    body["usage"] = {"prompt_tokens": 12, "completion_tokens": 7}
    result = parse_completion(body)
    assert (result.prompt_tokens, result.completion_tokens) == (12, 7)


def test_missing_usage_gives_zero_tokens() -> None:
    result = parse_completion(_body())
    assert (result.prompt_tokens, result.completion_tokens) == (0, 0)


def test_non_int_usage_gives_zero_tokens() -> None:
    body = _body()
    body["usage"] = {"prompt_tokens": "12", "completion_tokens": True}
    result = parse_completion(body)
    assert (result.prompt_tokens, result.completion_tokens) == (0, 0)


@pytest.mark.parametrize(
    "body",
    [
        "not a dict",
        None,
        ["list"],
        {},
        {"choices": None},
        {"choices": "x"},
        {"choices": []},
        {"choices": ["not a dict"]},
        {"choices": [{"message": "nope"}]},
        {"choices": [{}]},
    ],
)
def test_malformed_structure_raises(body: object) -> None:
    with pytest.raises(InvalidResponse):
        parse_completion(body)


@pytest.mark.parametrize("content", ["", "   \n\t", None, 42, ["parts"]])
def test_empty_or_non_str_content_raises(content: object) -> None:
    with pytest.raises(InvalidResponse):
        parse_completion(_body(content))


def test_tool_calls_with_null_content_is_valid() -> None:
    body = _body(None, tool_calls=[{"id": "c1", "type": "function", "function": {}}])
    result = parse_completion(body)
    assert result.content == ""


def test_tool_calls_with_empty_content_is_valid() -> None:
    body = _body("", tool_calls=[{"id": "c1"}])
    assert parse_completion(body).content == ""


def test_empty_tool_calls_list_does_not_count() -> None:
    with pytest.raises(InvalidResponse):
        parse_completion(_body(None, tool_calls=[]))


def test_error_message_omits_body_text() -> None:
    secret = "SECRET-PROMPT-TEXT"
    with pytest.raises(InvalidResponse) as info:
        parse_completion({"choices": [{"message": {"content": "  "}}], "echo": secret})
    assert secret not in str(info.value)


def test_chunk_text_returns_delta_content() -> None:
    chunk = {"choices": [{"delta": {"content": "Hel"}}]}
    assert chunk_text(chunk) == "Hel"


@pytest.mark.parametrize(
    "chunk",
    [
        {},
        {"choices": []},
        {"choices": None},
        {"choices": ["x"]},
        {"choices": [{"delta": {}}]},
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": None}}]},
        {"choices": [{"delta": "nope"}]},
    ],
)
def test_chunk_text_empty_when_no_content(chunk: dict[str, Any]) -> None:
    assert chunk_text(chunk) == ""


def test_chunk_usage_with_ints() -> None:
    chunk = {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 9}}
    assert chunk_usage(chunk) == (5, 9)


@pytest.mark.parametrize(
    "chunk",
    [
        {"choices": [{"delta": {"content": "x"}}]},
        {"usage": None},
        {"usage": {"prompt_tokens": 5}},
        {"usage": {"prompt_tokens": "5", "completion_tokens": 9}},
    ],
)
def test_chunk_usage_none_without_int_counts(chunk: dict[str, Any]) -> None:
    assert chunk_usage(chunk) is None
