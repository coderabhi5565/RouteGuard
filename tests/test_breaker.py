from routeguard.breaker import BreakerRegistry, BreakerState, CircuitBreaker
from routeguard.clock import FakeClock

THRESHOLD = 3
COOLDOWN = 30.0


def make_breaker() -> tuple[CircuitBreaker, FakeClock]:
    clock = FakeClock()
    return CircuitBreaker(THRESHOLD, COOLDOWN, clock), clock


def open_breaker(breaker: CircuitBreaker) -> None:
    for _ in range(THRESHOLD):
        breaker.record_failure()


def test_stays_closed_below_threshold() -> None:
    breaker, _ = make_breaker()
    for _ in range(THRESHOLD - 1):
        breaker.record_failure()
    assert breaker.state is BreakerState.CLOSED
    assert breaker.allow_request() is True


def test_opens_at_threshold() -> None:
    breaker, _ = make_breaker()
    open_breaker(breaker)
    assert breaker.state is BreakerState.OPEN


def test_success_resets_consecutive_failures() -> None:
    breaker, _ = make_breaker()
    breaker.record_failure()
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.state is BreakerState.CLOSED
    assert breaker.snapshot()["consecutive_failures"] == 2


def test_open_rejects_requests() -> None:
    breaker, _ = make_breaker()
    open_breaker(breaker)
    assert breaker.allow_request() is False


def test_after_cooldown_state_reads_half_open() -> None:
    breaker, clock = make_breaker()
    open_breaker(breaker)
    clock.advance(COOLDOWN)
    assert breaker.state is BreakerState.HALF_OPEN


def test_reading_state_does_not_grant_probe() -> None:
    breaker, clock = make_breaker()
    open_breaker(breaker)
    clock.advance(COOLDOWN)
    _ = breaker.state
    _ = breaker.state
    assert breaker.allow_request() is True


def test_only_one_probe_allowed_in_half_open() -> None:
    breaker, clock = make_breaker()
    open_breaker(breaker)
    clock.advance(COOLDOWN)
    assert breaker.allow_request() is True
    assert breaker.allow_request() is False


def test_probe_success_closes() -> None:
    breaker, clock = make_breaker()
    open_breaker(breaker)
    clock.advance(COOLDOWN)
    assert breaker.allow_request() is True
    breaker.record_success()
    assert breaker.state is BreakerState.CLOSED
    assert breaker.allow_request() is True
    assert breaker.snapshot()["consecutive_failures"] == 0


def test_straggler_success_does_not_close_open_breaker() -> None:
    breaker, clock = make_breaker()
    open_breaker(breaker)
    clock.advance(10.0)
    before = breaker.snapshot()

    breaker.record_success()

    assert breaker.state is BreakerState.OPEN
    assert breaker.snapshot() == before
    assert breaker.allow_request() is False


def test_straggler_success_after_cooldown_leaves_probe_slot_free() -> None:
    breaker, clock = make_breaker()
    open_breaker(breaker)
    clock.advance(COOLDOWN)

    breaker.record_success()

    assert breaker.state is BreakerState.HALF_OPEN
    assert breaker.allow_request() is True


def test_probe_success_after_cooldown_closes() -> None:
    breaker, clock = make_breaker()
    open_breaker(breaker)
    clock.advance(COOLDOWN)
    assert breaker.allow_request() is True
    breaker.record_success()
    assert breaker.state is BreakerState.CLOSED


def test_probe_failure_reopens_with_restarted_cooldown() -> None:
    breaker, clock = make_breaker()
    open_breaker(breaker)
    clock.advance(COOLDOWN)
    assert breaker.allow_request() is True
    breaker.record_failure()

    assert breaker.state is BreakerState.OPEN
    clock.advance(COOLDOWN - 1)
    assert breaker.allow_request() is False
    clock.advance(1)
    assert breaker.allow_request() is True


def test_record_neutral_releases_probe() -> None:
    breaker, clock = make_breaker()
    open_breaker(breaker)
    clock.advance(COOLDOWN)
    assert breaker.allow_request() is True
    breaker.record_neutral()

    assert breaker.state is BreakerState.HALF_OPEN
    assert breaker.allow_request() is True


def test_record_neutral_does_not_change_failure_count() -> None:
    breaker, _ = make_breaker()
    breaker.record_failure()
    breaker.record_neutral()
    assert breaker.snapshot()["consecutive_failures"] == 1


def test_snapshot_closed() -> None:
    breaker, _ = make_breaker()
    breaker.record_failure()
    assert breaker.snapshot() == {
        "state": "closed",
        "consecutive_failures": 1,
        "cooldown_remaining_s": 0.0,
    }


def test_snapshot_open_reports_cooldown_remaining() -> None:
    breaker, clock = make_breaker()
    open_breaker(breaker)
    clock.advance(10.0)
    assert breaker.snapshot() == {
        "state": "open",
        "consecutive_failures": THRESHOLD,
        "cooldown_remaining_s": 20.0,
    }


def test_snapshot_half_open_has_zero_remaining() -> None:
    breaker, clock = make_breaker()
    open_breaker(breaker)
    clock.advance(COOLDOWN + 5)
    snap = breaker.snapshot()
    assert snap["state"] == "half_open"
    assert snap["cooldown_remaining_s"] == 0.0


def test_registry_returns_same_instance_per_name() -> None:
    registry = BreakerRegistry(THRESHOLD, COOLDOWN, FakeClock())
    assert registry.get("openai") is registry.get("openai")
    assert registry.get("openai") is not registry.get("anthropic")


def test_registry_snapshot_all() -> None:
    registry = BreakerRegistry(THRESHOLD, COOLDOWN, FakeClock())
    registry.get("openai").record_failure()
    registry.get("anthropic")
    assert registry.snapshot_all() == {
        "openai": {"state": "closed", "consecutive_failures": 1, "cooldown_remaining_s": 0.0},
        "anthropic": {"state": "closed", "consecutive_failures": 0, "cooldown_remaining_s": 0.0},
    }
