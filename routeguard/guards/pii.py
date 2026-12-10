"""PII detection and redaction for prompt text.

Pure functions: no I/O and no logging. Matched values only leave this module
inside PiiMatch objects or as redacted placeholders.
"""

import re
import unicodedata
from collections.abc import Sequence
from typing import NamedTuple

from routeguard.guards.types import PiiKind, PiiMatch

# Email: local@domain.tld with a 2+ letter TLD; the lookbehind starts the match at the local part.
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*"
    r"\.[A-Za-z]{2,}(?![A-Za-z0-9-])"
)
# Card candidate: 13-19 digits, grouped by at most one "-" or "." or one or two spaces
# (Luhn checked later).
_CARD_RE = re.compile(r"(?<!\d)\d(?:(?:[.-]| {1,2})?\d){12,18}(?!\d)")
# Indian mobile: 10 digits starting 6-9, with an optional +91 / 91 / 0 / (+91) prefix. Groups may be
# irregular, separated by at most one "-", "." or " ".
_INDIAN_MOBILE_RE = re.compile(
    r"(?<!\d)(?:(?:\(\+91\)|\+91|91|0)[ .-]?)?[6-9](?:[ .-]?\d){9}(?!\d)"
)
# Indian landline: 0 + 2-4 digit STD code + subscriber number, 11 digits in total.
_INDIAN_LANDLINE_RE = re.compile(
    r"(?<!\d)0(?:\d{2}[ .-]?\d{4}|\d{3}[ .-]?\d{3}|\d{4}[ .-]?\d{2})[ .-]?\d{4}(?!\d)"
)
# International: "+" then a country code and digit groups; digit count is checked after matching.
_INTERNATIONAL_RE = re.compile(r"\+\d{1,3}(?:[ .-]?\(\d{1,4}\)|[ .-]?\d)+")
# Digit-only helper used by normalize and the Luhn check.
_NON_DIGIT_RE = re.compile(r"[^0-9]")

_DIGITS = "0123456789"
_INTL_MIN_DIGITS = 7  # 1-3 digit country code plus 6-12 more digits
_INTL_MAX_DIGITS = 15
_LABELS: dict[str, str] = {"email": "EMAIL", "phone": "PHONE", "card": "CARD"}


class _Candidate(NamedTuple):
    start: int
    end: int
    kind: PiiKind
    priority: int  # lower wins when two candidates start and end at the same offsets


def _fold_digits(text: str) -> str:
    """Map Unicode decimal digits (category Nd) to ASCII 0-9.

    The mapping is one character to one character, so offsets into the folded text are
    offsets into the original text.
    """
    if text.isascii():
        return text
    table: dict[int, str] = {}
    for char in set(text):
        if unicodedata.category(char) == "Nd":
            value = unicodedata.digit(char, None)
            if value is not None:
                table[ord(char)] = _DIGITS[value]
    return text.translate(table)


def _digits_only(value: str) -> str:
    return _NON_DIGIT_RE.sub("", value)


def _luhn_valid(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        digit = int(char)
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _trim_international(raw: str) -> str:
    """Cut a matched international number after its 15th digit; '' if it has under 7 digits."""
    count = 0
    cut = len(raw)
    for index, char in enumerate(raw):
        if char in _DIGITS:
            count += 1
            if count == _INTL_MAX_DIGITS:
                cut = index + 1
                break
    if count < _INTL_MIN_DIGITS:
        return ""
    return raw[:cut]


def _candidates(text: str) -> list[_Candidate]:
    """Candidates over folded (ASCII-digit) text; offsets match the original text."""
    found: list[_Candidate] = []
    for match in _CARD_RE.finditer(text):
        if _luhn_valid(_digits_only(match.group())):
            found.append(_Candidate(match.start(), match.end(), "card", 0))
    for match in _EMAIL_RE.finditer(text):
        found.append(_Candidate(match.start(), match.end(), "email", 1))
    for pattern in (_INDIAN_MOBILE_RE, _INDIAN_LANDLINE_RE):
        for match in pattern.finditer(text):
            found.append(_Candidate(match.start(), match.end(), "phone", 2))
    for match in _INTERNATIONAL_RE.finditer(text):
        trimmed = _trim_international(match.group())
        if trimmed:
            found.append(_Candidate(match.start(), match.start() + len(trimmed), "phone", 3))
    return found


def find_pii(text: str) -> list[PiiMatch]:
    """Return PII matches sorted by start offset, with no overlaps.

    When candidates overlap, the earlier-starting one wins; on a tie the longer one wins,
    and then card beats email beats phone.
    """
    candidates = sorted(
        _candidates(_fold_digits(text)),
        key=lambda c: (c.start, -(c.end - c.start), c.priority),
    )
    matches: list[PiiMatch] = []
    last_end = -1
    for candidate in candidates:
        if candidate.start < last_end:
            continue
        matches.append(
            PiiMatch(
                kind=candidate.kind,
                start=candidate.start,
                end=candidate.end,
                value=text[candidate.start : candidate.end],
            )
        )
        last_end = candidate.end
    return matches


def normalize(kind: PiiKind, value: str) -> str:
    """Canonical form of a matched value, used to compare values across a request."""
    folded = _fold_digits(value)
    if kind == "email":
        return folded.strip().lower()
    digits = _digits_only(folded)
    if kind == "phone":
        if (len(digits) == 12 and digits.startswith("91")) or (
            len(digits) == 11 and digits.startswith("0")
        ):
            return digits[-10:]
        return digits
    return digits


def redact(
    text: str,
    matches: Sequence[PiiMatch],
    counters: dict[str, int] | None = None,
    assigned: dict[str, str] | None = None,
) -> str:
    """Replace each match with a placeholder such as [EMAIL_1], [PHONE_1] or [CARD_1].

    counters maps kind -> last number used; assigned maps normalized value -> placeholder.
    Both are mutated in place so numbering stays consistent across messages of one request.
    """
    if counters is None:
        counters = {}
    if assigned is None:
        assigned = {}
    pieces: list[str] = []
    position = 0
    for match in sorted(matches, key=lambda m: m.start):
        if match.start < position:
            continue
        label = _LABELS[match.kind]
        key = normalize(match.kind, match.value)
        placeholder = assigned.get(key)
        if placeholder is None or not placeholder.startswith(f"[{label}_"):
            number = counters.get(match.kind, 0) + 1
            counters[match.kind] = number
            placeholder = f"[{label}_{number}]"
            assigned[key] = placeholder
        pieces.append(text[position : match.start])
        pieces.append(placeholder)
        position = match.end
    pieces.append(text[position:])
    return "".join(pieces)
