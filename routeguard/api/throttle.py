"""Limits how many rate_limited rows are written to the request log."""

from routeguard.ratelimit import WINDOW_SECONDS


class RejectionLogThrottle:
    """Allow at most one logged rejection per client per rate-limit window.

    Keeps only the last logged window id per client. Pure and in-memory; per-process,
    which is fine for a single-VM gateway. The memory use is bounded by the number of clients.
    """

    def __init__(self) -> None:
        self._last_window: dict[str, int] = {}

    def should_log(self, client: str, now: float) -> bool:
        window = int(now // WINDOW_SECONDS)
        if self._last_window.get(client) == window:
            return False
        self._last_window[client] = window
        return True
