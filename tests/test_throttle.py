from routeguard.api.throttle import RejectionLogThrottle


def test_first_rejection_in_a_window_is_logged_and_repeats_are_not():
    throttle = RejectionLogThrottle()
    assert throttle.should_log("alice", 120.0) is True
    assert throttle.should_log("alice", 130.0) is False
    assert throttle.should_log("alice", 179.9) is False


def test_new_window_is_logged_again():
    throttle = RejectionLogThrottle()
    assert throttle.should_log("alice", 120.0) is True
    assert throttle.should_log("alice", 180.0) is True
    assert throttle.should_log("alice", 200.0) is False


def test_clients_are_throttled_independently():
    throttle = RejectionLogThrottle()
    assert throttle.should_log("alice", 120.0) is True
    assert throttle.should_log("bob", 120.0) is True
    assert throttle.should_log("alice", 121.0) is False
    assert throttle.should_log("bob", 121.0) is False
