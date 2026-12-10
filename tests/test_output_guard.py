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


def _run(guard: StreamLeakGuard, deltas: list[str]) -> tuple[list[str], bool]:
    """Feed deltas, then flush if no leak. Returns (released pieces, leaked)."""
    released: list[str] = []
    for delta in deltas:
        safe, leaked = guard.feed(delta)
        released.append(safe)
        if leaked:
            return released, True
    released.append(guard.flush())
    return released, False


def test_stream_leak_guard_holds_back_phone_digits_until_leak() -> None:
    guard = StreamLeakGuard(PROTECTED)

    assert guard.feed("call 98765") == ("call ", False)
    assert guard.feed(" 43210") == ("", True)
    assert guard.leaked_count == 1
    assert guard.feed("more text") == ("", True)  # stays stopped once leaked


def test_stream_leak_guard_never_releases_protected_digits() -> None:
    guard = StreamLeakGuard(PROTECTED)

    released, leaked = _run(guard, ["Call ", "98765", " 43210", " now"])

    assert leaked
    assert "98765" not in "".join(released)
    assert "9876" not in "".join(released)


def test_stream_leak_guard_releases_unrelated_digits_after_non_digit_text() -> None:
    guard = StreamLeakGuard(PROTECTED)

    assert guard.feed("room 301 ") == ("room ", False)
    assert guard.feed("is free") == ("301 is ", False)  # "free" may be an email prefix
    assert guard.feed(". ") == ("free. ", False)
    assert guard.flush() == ""


def test_stream_leak_guard_flush_returns_held_safe_text() -> None:
    guard = StreamLeakGuard(PROTECTED)

    assert guard.feed("call 98765") == ("call ", False)
    assert guard.flush() == "98765"
    assert guard.flush() == ""


def test_stream_leak_guard_holds_back_at_most_80_characters() -> None:
    guard = StreamLeakGuard(PROTECTED)
    text = "1 " * 100

    safe, leaked = guard.feed(text)

    assert not leaked
    assert len(text) - len(safe) <= 80
    assert safe == text[: len(safe)]


def test_stream_leak_guard_never_releases_split_email() -> None:
    protected = {"email": {"a.b@x.com"}}
    guard = StreamLeakGuard(protected)

    released, leaked = _run(guard, ["mail a.b", "@x.com"])

    assert leaked
    assert "a.b" not in "".join(released)
    assert guard.leaked_count == 1


def test_stream_leak_guard_holds_email_prefix_with_at_sign() -> None:
    guard = StreamLeakGuard(PROTECTED)

    safe, leaked = guard.feed("mail alice.smith@example.co")

    assert not leaked
    assert "alice" not in safe
    assert safe == "mail "


def test_stream_leak_guard_passes_ordinary_text_through() -> None:
    guard = StreamLeakGuard(PROTECTED)
    text = "The quick brown fox, 3 times. Done!"

    released, leaked = _run(guard, list(text))

    assert not leaked
    assert "".join(released) == text
