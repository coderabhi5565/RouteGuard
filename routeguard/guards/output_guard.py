"""Output guard: stop a response that repeats personal data which was redacted from the prompt.

Only normalized values are compared, so the model writing a protected number with other
separators, or an email in other case, still counts as a leak.
"""

import copy
import re
from collections.abc import Mapping
from typing import Any, Protocol

from routeguard.guards.pii import find_pii, normalize

BLOCKED_TEXT = (
    "[RouteGuard blocked this response because it contained personal data "
    "that was redacted from the prompt.]"
)


def count_leaks(text: str, protected: Mapping[str, set[str]]) -> int:
    """Number of PII matches in `text` whose normalized value was redacted from the prompt."""
    if not text or not protected:
        return 0
    return sum(
        1
        for match in find_pii(text)
        if normalize(match.kind, match.value) in protected.get(match.kind, ())
    )


def block_completion(body: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of an OpenAI chat completion with every choice replaced by BLOCKED_TEXT."""
    blocked = copy.deepcopy(body)
    choices = blocked.get("choices")
    for choice in choices if isinstance(choices, list) else []:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            message = {"role": "assistant"}
            choice["message"] = message
        message["content"] = BLOCKED_TEXT
        message.pop("tool_calls", None)
        choice["finish_reason"] = "content_filter"
    return blocked


class StreamOutputFilter(Protocol):
    """Filters streamed text before it is sent to the client."""

    def feed(self, delta: str) -> tuple[str, bool]:
        """Return (text that is safe to send now, leaked?). Once leaked, nothing more is safe."""
        ...

    def flush(self) -> str:
        """Return the held text at a normal end of stream. It was already checked as not leaking."""
        ...


_HOLD_LIMIT = 80  # most text held back at once; older held text is released
_RECENT_LIMIT = 256  # released text kept for matches that straddle a release
_PHONE_TAIL_RE = re.compile(r"[+(]?\d[\d\s().-]*$")  # a possibly unfinished phone or card
_EMAIL_TAIL_RE = re.compile(r"[\w.%+@-]+$")  # a possibly unfinished email token
_EMAIL_TOKEN_MAX = 64


class StreamLeakGuard:
    """Streaming output filter. A protected value is held back until it can no longer grow.

    Text that could be the start of a protected value (a trailing run of digits, separators
    or email characters) stays in `_pending` and is released only once a later delta shows it
    is safe. A value that completes across deltas is reported as a leak.
    """

    def __init__(self, protected: Mapping[str, set[str]]) -> None:
        self._protected = protected
        self._has_email = bool(protected.get("email"))
        self._recent = ""  # tail of text already released
        self._pending = ""  # held back: not yet sent, not yet known to be safe
        self.leaked_count = 0  # set when feed() detects a leak

    def feed(self, delta: str) -> tuple[str, bool]:
        if self.leaked_count:
            return "", True
        self._pending += delta
        leaks = count_leaks(self._recent + self._pending, self._protected)
        if leaks:
            self.leaked_count = leaks
            self._pending = ""
            return "", True
        cut = len(self._pending) - self._hold_length()
        safe, self._pending = self._pending[:cut], self._pending[cut:]
        self._remember(safe)
        return safe, False

    def flush(self) -> str:
        rest, self._pending = self._pending, ""
        self._remember(rest)
        return rest

    def _remember(self, sent: str) -> None:
        self._recent = (self._recent + sent)[-_RECENT_LIMIT:]

    def _hold_length(self) -> int:
        """How many trailing characters of the pending text could still start a protected value."""
        window = self._pending[-_HOLD_LIMIT:]
        hold = 0
        phone = _PHONE_TAIL_RE.search(window)
        if phone:
            hold = len(window) - phone.start()
        email = _EMAIL_TAIL_RE.search(window)
        if email:
            token = email.group()
            if "@" in token or (self._has_email and len(token) <= _EMAIL_TOKEN_MAX):
                hold = max(hold, len(token))
        return hold
