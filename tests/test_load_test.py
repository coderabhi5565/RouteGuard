"""Unit tests for scripts/load_test.py. No server is started here."""

from pathlib import Path

import pytest

from routeguard.config import load_config
from routeguard.guards.injection import detect_injection
from routeguard.guards.pii import find_pii
from scripts.load_test import (
    NOTE,
    USER_PROMPT,
    _is_stream,
    _mask_url,
    _reproduce_line,
    format_report,
    percentile,
    summarize,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "scripts" / "loadtest_config.yaml"


def test_percentile_nearest_rank_on_ten_values() -> None:
    values = list(range(1, 11))  # 1..10
    assert percentile(values, 50) == 5  # rank ceil(5.0) = 5
    assert percentile(values, 90) == 9  # rank ceil(9.0) = 9
    assert percentile(values, 95) == 10  # rank ceil(9.5) = 10
    assert percentile(values, 10) == 1  # rank ceil(1.0) = 1
    assert percentile(values, 100) == 10


def test_percentile_nearest_rank_on_one_hundred_values() -> None:
    values = list(range(1, 101))
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile(values, 99) == 99
    assert percentile(values, 1) == 1


def test_percentile_sorts_unordered_input() -> None:
    assert percentile([30.0, 10.0, 20.0], 50) == 20.0


def test_percentile_single_value() -> None:
    assert percentile([7.5], 99) == 7.5


def test_percentile_rejects_empty_and_bad_pct() -> None:
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 0)
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_summarize_hand_computed() -> None:
    # 4 successes (10, 20, 30, 40 ms) and 1 error over 2.0 s.
    summary = summarize([10.0, 20.0, 30.0, 40.0], errors=1, duration_s=2.0)
    assert summary["requests"] == 5
    assert summary["successes"] == 4
    assert summary["errors"] == 1
    assert summary["error_rate"] == pytest.approx(0.2)
    assert summary["duration_s"] == 2.0
    assert summary["throughput_rps"] == pytest.approx(2.5)  # 5 requests / 2.0 s
    assert summary["latency_ms"] == {
        "p50": 20.0,  # rank ceil(2.0) = 2
        "p95": 40.0,  # rank ceil(3.8) = 4
        "p99": 40.0,  # rank ceil(3.96) = 4
        "max": 40.0,
    }


def test_summarize_all_errors_has_no_latency() -> None:
    summary = summarize([], errors=3, duration_s=1.5)
    assert summary["requests"] == 3
    assert summary["error_rate"] == 1.0
    assert summary["throughput_rps"] == pytest.approx(2.0)
    assert summary["latency_ms"] == {"p50": None, "p95": None, "p99": None, "max": None}


def test_summarize_zero_duration_and_no_requests() -> None:
    summary = summarize([], errors=0, duration_s=0.0)
    assert summary["requests"] == 0
    assert summary["error_rate"] == 0.0
    assert summary["throughput_rps"] == 0.0


def test_load_config_is_zero_latency_and_cache_disabled() -> None:
    cfg = load_config(CONFIG_PATH)
    provider = cfg.providers["mock_zero"]
    assert provider.type == "mock"
    assert provider.latency_ms == 0
    assert provider.failure_rate == 0.0
    assert cfg.cache.enabled is False
    assert cfg.guardrails.enabled is True
    assert cfg.rate_limit.requests_per_minute >= 100_000_000
    # Both tiers use the zero-latency provider.
    assert {e.provider for e in cfg.tiers["cheap"]} == {"mock_zero"}
    assert {e.provider for e in cfg.tiers["strong"]} == {"mock_zero"}


def test_user_prompt_is_realistic_length_and_clean() -> None:
    assert 150 <= len(USER_PROMPT) <= 250
    assert find_pii(USER_PROMPT) == []
    assert detect_injection(USER_PROMPT) == []


def test_stream_ratio_spreads_requests_evenly() -> None:
    assert sum(_is_stream(i, 0.0) for i in range(1000)) == 0
    assert sum(_is_stream(i, 1.0) for i in range(1000)) == 1000
    assert sum(_is_stream(i, 0.25) for i in range(1000)) == 250


def test_report_has_note_at_top_and_bottom_and_ends_with_reproduce() -> None:
    summary = summarize([12.0, 15.0], errors=0, duration_s=1.0)
    run = {
        "concurrency": 2,
        "warmup": 0,
        "stream_ratio": 0.0,
        "backends": "rate limit=in-memory (per process), cache=disabled in config, logs=in-memory",
        "error_kinds": {},
        "python": "3.12.0",
        "platform": "test",
        "cpu_count": 1,
    }
    reproduce = "Reproduce: .venv/bin/python -m scripts.load_test --requests 2"
    lines = format_report(summary, run, reproduce).splitlines()
    assert lines[0] == NOTE
    assert lines[-2] == NOTE
    assert lines[-1] == reproduce


def test_mask_url_hides_password() -> None:
    masked = _mask_url("postgresql://user:s3cret@db.local:5432/logs")
    assert "s3cret" not in masked
    assert masked == "postgresql://user:***@db.local:5432/logs"
    assert _mask_url("redis://localhost:6379/0") == "redis://localhost:6379/0"


def test_reproduce_line_masks_urls_and_keeps_args() -> None:
    line = _reproduce_line(["--requests", "100", "--database-url", "postgresql://u:pw@h/db"])
    assert line == (
        "Reproduce: .venv/bin/python -m scripts.load_test "
        "--requests 100 --database-url 'postgresql://u:***@h/db'"
    )
