"""Input guards: prompt-injection detection and PII redaction or blocking, run before a prompt
leaves the gateway.

Matched text stays in this module (and pii.py). Decisions, logs and errors carry only guard
types, actions and counts.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Any

from routeguard.config import InjectionAction, PiiAction
from routeguard.guards.injection import detect_injection
from routeguard.guards.pii import find_pii, normalize, redact
from routeguard.guards.types import GuardDecision, PiiKind
from routeguard.schemas import ChatMessage, ChatRequest

# Injection is checked on what the user or a tool supplied, not on operator-written system text.
_INJECTION_ROLES = frozenset({"user", "tool"})
_PII_KINDS: tuple[PiiKind, ...] = ("email", "phone", "card")


@dataclass
class InputGuardResult:
    request: ChatRequest  # redacted deep copy, or the original object if nothing changed
    decisions: list[GuardDecision]
    blocked_by: GuardDecision | None  # first blocking decision, if any
    # PiiKind -> normalized original values. Memory only: used to check the response, never logged.
    protected: dict[str, set[str]]


def apply_input_guards(
    request: ChatRequest, pii_action: PiiAction, injection_action: InjectionAction
) -> InputGuardResult:
    decisions: list[GuardDecision] = []
    blocked_by: GuardDecision | None = None

    # Injection runs on the original text, before any redaction.
    injection_hits = sum(
        len(detect_injection(text))
        for message in request.messages
        if message.role in _INJECTION_ROLES
        for text in _message_texts(message)
    )
    if injection_hits:
        injection = GuardDecision("injection", injection_action, injection_hits)
        decisions.append(injection)
        if injection_action == "block":
            blocked_by = injection

    counts: Counter[PiiKind] = Counter()
    protected: dict[str, set[str]] = {}
    for message in request.messages:
        for text in _message_texts(message):
            for match in find_pii(text):
                counts[match.kind] += 1
                protected.setdefault(match.kind, set()).add(normalize(match.kind, match.value))

    for kind in _PII_KINDS:
        if not counts[kind]:
            continue
        decision = GuardDecision(f"pii_{kind}", pii_action, counts[kind])
        decisions.append(decision)
        if pii_action == "block" and blocked_by is None:
            blocked_by = decision

    result_request = request
    if counts and pii_action == "redact":
        result_request = _redact_request(request)
    return InputGuardResult(
        request=result_request,
        decisions=decisions,
        blocked_by=blocked_by,
        protected=protected,
    )


def _redact_request(request: ChatRequest) -> ChatRequest:
    redacted = request.model_copy(deep=True)
    # One counter and one value map for the whole request, so a value keeps its placeholder.
    counters: dict[str, int] = {}
    assigned: dict[str, str] = {}
    for message in redacted.messages:
        message.content = _redact_content(message.content, counters, assigned)
    return redacted


def _redact_content(
    content: str | list[dict[str, Any]] | None,
    counters: dict[str, int],
    assigned: dict[str, str],
) -> str | list[dict[str, Any]] | None:
    if isinstance(content, str):
        return _redact_text(content, counters, assigned)
    if isinstance(content, list):
        for part in content:
            if _is_text_part(part):
                part["text"] = _redact_text(part["text"], counters, assigned)
    return content


def _redact_text(text: str, counters: dict[str, int], assigned: dict[str, str]) -> str:
    matches = find_pii(text)
    return redact(text, matches, counters, assigned) if matches else text


def _message_texts(message: ChatMessage) -> list[str]:
    content = message.content
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [part["text"] for part in content if _is_text_part(part)]
    return []


def _is_text_part(part: Any) -> bool:
    return (
        isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
    )
