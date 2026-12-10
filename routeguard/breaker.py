"""In-process circuit breaker, one per upstream provider.

State is per-process; each worker keeps its own breaker. Methods contain no awaits,
so they are atomic under asyncio and need no locks.
"""

from enum import StrEnum

from routeguard.clock import Clock


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(self, failure_threshold: int, cooldown_s: float, clock: Clock) -> None:
        self._failure_threshold = failure_threshold
        self._cooldown_s = cooldown_s
        self._clock = clock
        # Raw state. OPEN stays stored after the cooldown ends; "half-open" is derived
        # from the clock in `state` so that merely reading it never grants a probe.
        self._raw_state = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False

    @property
    def state(self) -> BreakerState:
        if self._raw_state is BreakerState.OPEN and self._cooldown_elapsed():
            return BreakerState.HALF_OPEN
        return self._raw_state

    def allow_request(self) -> bool:
        state = self.state
        if state is BreakerState.CLOSED:
            return True
        if state is BreakerState.OPEN:
            return False
        if self._probe_in_flight:
            return False
        self._probe_in_flight = True
        return True

    def record_success(self) -> None:
        if self._raw_state is BreakerState.OPEN and not self._probe_in_flight:
            # A straggler that started before the breaker opened. Closing on it would skip
            # the cooldown, so only the half-open probe may close an open breaker.
            return
        self._raw_state = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._probe_in_flight = False

    def record_failure(self) -> None:
        state = self.state
        if state is BreakerState.CLOSED:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._failure_threshold:
                self._open()
        elif state is BreakerState.HALF_OPEN:
            # Failed probe: reopen and restart the cooldown.
            self._open()

    def record_neutral(self) -> None:
        # Result says nothing about provider health: only release the probe slot.
        self._probe_in_flight = False

    def snapshot(self) -> dict[str, object]:
        state = self.state
        remaining = 0.0
        if state is BreakerState.OPEN:
            remaining = max(0.0, self._opened_at + self._cooldown_s - self._clock.monotonic())
        return {
            "state": state.value,
            "consecutive_failures": self._consecutive_failures,
            "cooldown_remaining_s": round(remaining, 1),
        }

    def _open(self) -> None:
        self._raw_state = BreakerState.OPEN
        self._opened_at = self._clock.monotonic()
        self._probe_in_flight = False

    def _cooldown_elapsed(self) -> bool:
        return self._clock.monotonic() - self._opened_at >= self._cooldown_s


class BreakerRegistry:
    def __init__(self, failure_threshold: int, cooldown_s: float, clock: Clock) -> None:
        self._failure_threshold = failure_threshold
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, name: str) -> CircuitBreaker:
        breaker = self._breakers.get(name)
        if breaker is None:
            breaker = CircuitBreaker(self._failure_threshold, self._cooldown_s, self._clock)
            self._breakers[name] = breaker
        return breaker

    def snapshot_all(self) -> dict[str, dict[str, object]]:
        return {name: breaker.snapshot() for name, breaker in self._breakers.items()}
