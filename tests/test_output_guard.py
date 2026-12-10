"""Output guard: leak counting against redacted values, blocked completions, stream checks."""

import copy

from routeguard.guards.output_guard import (
    BLOCKED_TEXT,
    StreamLeakGuard,
    block_completion,
    count_leaks,
)

PROTECTED = {
    "phone": {"9876543210"},
    "email": {"alice.smith@example.com"},
    "card": {"4111111111111111"},
}


def test_count_leaks_finds_protected_phone_with_other_separators() -> None:
    for text in ("Call 98765-43210", "Call 98765 43210", "Call +91 98765 43210", "Call 9876543210"):
        assert count_leaks(text, PROTECTED) == 1, text


def test_count_leaks_finds_protected_email_in_uppercase() -> None:
    assert count_leaks("Write to ALICE.SMITH@EXAMPLE.COM", PROTECTED) == 1


def test_count_leaks_finds_protected_card_without_spaces() -> None:
    assert count_leaks("Card: 4111111111111111", PROTECTED) == 1
    assert count_leaks("Card: 4111 1111 1111 1111", PROTECTED) == 1


def test_count_leaks_ignores_unprotected_pii_and_plain_text() -> None:
    assert count_leaks("Call 9123456789 or mail bob@example.org", PROTECTED) == 0
    assert count_leaks("Nothing sensitive here.", PROTECTED) == 0
    assert count_leaks("Call 98765 43210", {}) == 0


def test_block_completion_replaces_choices_and_does_not_mutate_input() -> None:
    body = {
        "id": "x",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Call 9876543210",
                    "tool_calls": [{"id": "t1"}],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    original = copy.deepcopy(body)

    blocked = block_completion(body)

    choice = blocked["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": BLOCKED_TEXT}
    assert choice["finish_reason"] == "content_filter"
    assert blocked["id"] == "x"
    assert body == original


def test_stream_leak_guard_detects_phone_split_across_deltas() -> None:
    guard = StreamLeakGuard(PROTECTED)

    assert guard.check("Call ") is False
    assert guard.check("98765") is False
    assert guard.check(" 43210") is True
    assert guard.leaked_count == 1
