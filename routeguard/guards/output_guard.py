"""Output guard: stop a response that repeats personal data which was redacted from the prompt.

Only normalized values are compared, so the model writing a protected number with other
separators, or an email in other case, still counts as a leak.
"""

import copy
from collections.abc import Mapping
from typing import Any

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


class StreamLeakGuard:
    """Watches streamed text. A PII value split across deltas is caught once it completes."""

    def __init__(self, protected: Mapping[str, set[str]]) -> None:
        self._protected = protected
        self._text = ""
        self.leaked_count = 0  # set when check() fires

    def check(self, delta_text: str) -> bool:
        self._text += delta_text
        leaks = count_leaks(self._text, self._protected)
        if leaks:
            self.leaked_count = leaks
            return True
        return False
