import pytest

from routeguard.guards.pii import find_pii, normalize, redact
from routeguard.guards.types import PiiMatch


def _only(text: str) -> PiiMatch:
    matches = find_pii(text)
    assert len(matches) == 1, matches
    return matches[0]


@pytest.mark.parametrize(
    "number",
    [
        "9876543210",
        "+91 98765 43210",
        "+91-98765-43210",
        "+91-9876543210",
        "098765 43210",
        "91 9876543210",
        "98765-43210",
        "(+91) 98765 43210",
        "919876543210",
        "011-23456789",
        "080 2345 6789",
        "0484-2345678",
        "+1 (415) 555-2671",
        "+44 20 7946 0958",
        "98-7654-3210",
        "9876-543-210",
        "98765.43210",
    ],
)
def test_phone_formats_detected_with_exact_span(number: str) -> None:
    text = f"Call {number} now."
    match = _only(text)
    assert match.kind == "phone"
    assert text[match.start : match.end] == number
    assert match.value == number


@pytest.mark.parametrize(
    "address",
    [
        "jane.doe@example.com",
        "first.last+tag@sub.example.co.in",
        "USER@Example.COM",
        "ops_team-1@mail.example.org",
    ],
)
def test_email_detected_with_exact_span(address: str) -> None:
    text = f"Write to {address} today"
    match = _only(text)
    assert match.kind == "email"
    assert text[match.start : match.end] == address


def test_email_at_sentence_end_excludes_trailing_period() -> None:
    text = "Reply to ops@example.org."
    match = _only(text)
    assert match.kind == "email"
    assert text[match.start : match.end] == "ops@example.org"


@pytest.mark.parametrize(
    "card",
    [
        "4111111111111111",
        "4111 1111 1111 1111",
        "4111-1111-1111-1111",
        "5555 5555 5555 4444",
        "5555-5555-5555-4444",
        "3782 822463 10005",
        "4111.1111.1111.1111",
        "4111  1111 1111 1111",
    ],
)
def test_valid_card_detected(card: str) -> None:
    text = f"Card {card} on file"
    match = _only(text)
    assert match.kind == "card"
    assert text[match.start : match.end] == card


def test_card_with_dot_separators_failing_luhn_not_detected() -> None:
    assert find_pii("Card 4111.1111.1111.1112 on file") == []


def test_devanagari_digits_detected_with_original_offsets() -> None:
    text = "मेरा नंबर ९८७६५४३२१० है"
    match = _only(text)
    assert match.kind == "phone"
    assert text[match.start : match.end] == "९८७६५४३२१०"
    assert match.value == "९८७६५४३२१०"


def test_devanagari_digits_redacted_in_place() -> None:
    text = "मेरा नंबर ९८७६५४३२१० है"
    assert redact(text, find_pii(text)) == "मेरा नंबर [PHONE_1] है"


def test_devanagari_and_ascii_same_phone_share_placeholder() -> None:
    counters: dict[str, int] = {}
    assigned: dict[str, str] = {}
    first = "९८७६५४३२१०"
    second = "9876543210"
    assert redact(first, find_pii(first), counters, assigned) == "[PHONE_1]"
    assert redact(second, find_pii(second), counters, assigned) == "[PHONE_1]"
    assert normalize("phone", first) == "9876543210"


def test_card_failing_luhn_not_detected() -> None:
    assert find_pii("Card 4111 1111 1111 1112 on file") == []
    assert find_pii("Ref 4111111111111112") == []


@pytest.mark.parametrize(
    "text",
    [
        "Year 2024 was good",
        "Only 12345 items",
        "Price Rs 45,000 total",
        "Cost $1,299.99 each",
        "Starts at 10:30 sharp",
        "Date 12-05-2024 noted",
        "Date 2024-05-12 noted",
        "Release v1.2.3 out",
        "Server 192.168.1.1 is up",
        "PIN 560001 for delivery",
        "Id 1234567890 issued",
        "Order #4829-1023 shipped",
        "Call me tomorrow",
        "Meeting at 10:30 on 12-05-2024, room 301",
        "Pay Rs 45,000 by 5th",
        "version 1.2.3.4",
        "IP 10.0.0.12",
        "₹1,49,999",
        "OTP is 482913",
        "score 98.76 out of 100",
        "dated 12.05.2024",
        "Total 1234.5678 kg",
    ],
)
def test_non_pii_text_is_not_flagged(text: str) -> None:
    assert find_pii(text) == []


def test_redact_numbers_placeholders_per_kind_in_order() -> None:
    text = "a@x.com 9876543210 b@x.com 4111 1111 1111 1111"
    assert redact(text, find_pii(text)) == "[EMAIL_1] [PHONE_1] [EMAIL_2] [CARD_1]"


def test_redact_without_matches_returns_text_unchanged() -> None:
    text = "Nothing to see, 2024 is a year"
    assert redact(text, find_pii(text)) == text


def test_redact_same_value_same_placeholder_within_call() -> None:
    text = "a@x.com and a@x.com again"
    assert redact(text, find_pii(text)) == "[EMAIL_1] and [EMAIL_1] again"


def test_redact_shared_counters_and_assigned_across_calls() -> None:
    counters: dict[str, int] = {}
    assigned: dict[str, str] = {}
    first = "Mail a@x.com"
    second = "Mail b@x.com and a@x.com"
    assert redact(first, find_pii(first), counters, assigned) == "Mail [EMAIL_1]"
    assert redact(second, find_pii(second), counters, assigned) == ("Mail [EMAIL_2] and [EMAIL_1]")
    assert counters == {"email": 2}


def test_redact_different_values_get_different_numbers() -> None:
    counters: dict[str, int] = {}
    assigned: dict[str, str] = {}
    first = "9876543210"
    second = "9123456789"
    assert redact(first, find_pii(first), counters, assigned) == "[PHONE_1]"
    assert redact(second, find_pii(second), counters, assigned) == "[PHONE_2]"


def test_redact_same_phone_in_different_formats_same_placeholder() -> None:
    counters: dict[str, int] = {}
    assigned: dict[str, str] = {}
    first = "+91 98765 43210"
    second = "call 9876543210"
    assert redact(first, find_pii(first), counters, assigned) == "[PHONE_1]"
    assert redact(second, find_pii(second), counters, assigned) == "call [PHONE_1]"
    assert counters == {"phone": 1}


def test_redact_counters_without_assigned_still_numbers_per_call() -> None:
    counters: dict[str, int] = {}
    text = "a@x.com"
    assert redact(text, find_pii(text), counters) == "[EMAIL_1]"
    assert redact(text, find_pii(text), counters) == "[EMAIL_2]"


@pytest.mark.parametrize(
    ("kind", "value", "expected"),
    [
        ("phone", "+91 98765 43210", "9876543210"),
        ("phone", "098765-43210", "9876543210"),
        ("phone", "9876543210", "9876543210"),
        ("email", "  Jane.Doe@Example.COM ", "jane.doe@example.com"),
        ("card", "4111-1111 1111 1111", "4111111111111111"),
        ("card", "3782 822463 10005", "378282246310005"),
    ],
)
def test_normalize(kind: str, value: str, expected: str) -> None:
    assert normalize(kind, value) == expected  # type: ignore[arg-type]


def test_email_case_folding_matches_normalized_value() -> None:
    assert normalize("email", "A.B@X.IO") == normalize("email", "a.b@x.io")


def test_find_pii_mixed_text_is_sorted_and_non_overlapping() -> None:
    text = (
        "Mail jane@example.com, card 4111 1111 1111 1111, "
        "phone +91 98765 43210, intl +44 20 7946 0958."
    )
    matches = find_pii(text)
    assert [m.kind for m in matches] == ["email", "card", "phone", "phone"]
    for earlier, later in zip(matches, matches[1:], strict=False):
        assert earlier.end <= later.start
    assert [text[m.start : m.end] for m in matches] == [
        "jane@example.com",
        "4111 1111 1111 1111",
        "+91 98765 43210",
        "+44 20 7946 0958",
    ]


def test_email_wins_over_phone_when_overlapping() -> None:
    match = _only("9876543210@example.com")
    assert match.kind == "email"


def test_sixteen_digit_card_is_not_also_a_phone() -> None:
    match = _only("4111111111111111")
    assert match.kind == "card"
