"""Shared guardrail types. Matched text never leaves the guard modules except for redaction."""

from dataclasses import dataclass
from typing import Literal

PiiKind = Literal["email", "phone", "card"]
GuardType = Literal["pii_email", "pii_phone", "pii_card", "injection", "output_leak"]
GuardAction = Literal["redact", "block", "flag"]


@dataclass(frozen=True)
class PiiMatch:
    kind: PiiKind
    start: int  # character offsets into the scanned text
    end: int
    value: str  # the matched text; kept in memory only, never logged


@dataclass(frozen=True)
class GuardDecision:
    """What a guard decided. Safe to log: it has no matched text."""

    guard: GuardType
    action: GuardAction
    count: int = 1
