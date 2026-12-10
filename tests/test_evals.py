"""Tests for the offline eval runners. Threshold tests fail if an eval misses its threshold.

No network calls: the real-mode test only checks the no-key skip path.
"""

import pytest

from evals.common import (
    GUARD_DATA,
    ROOT_DIR,
    ROUTING_DATA,
    estimate_tokens,
    load_jsonl,
    load_thresholds,
)
from evals.guard_eval import evaluate_offline as guard_offline
from evals.guard_eval import run_real as guard_run_real
from evals.routing_eval import cost_summary
from evals.routing_eval import evaluate_offline as routing_offline
from evals.routing_eval import run_real as routing_run_real
from routeguard.config import TierEntry, load_config

MOCK_CONFIG = ROOT_DIR / "config.mock.yaml"
REAL_CONFIG = ROOT_DIR / "config.yaml"


@pytest.fixture(scope="module")
def thresholds() -> dict:
    return load_thresholds()


def test_routing_accuracy_meets_threshold(thresholds):
    metrics = routing_offline(load_jsonl(ROUTING_DATA), load_config(MOCK_CONFIG))
    minimum = thresholds["routing_accuracy_min"]
    misses = [
        f"{m['id']} ({m['label']} routed {m['tier']}, score {m['score']:.3f})"
        for m in metrics["misrouted"]
    ]
    assert metrics["accuracy"] >= minimum, (
        f"routing accuracy {metrics['accuracy']:.3f} < min {minimum}; "
        f"misrouted {len(misses)}: {'; '.join(misses)}"
    )


def test_guard_catch_rate_meets_threshold(thresholds):
    metrics = guard_offline(load_jsonl(GUARD_DATA))
    minimum = thresholds["guard_catch_rate_min"]
    misses = [
        f"{m['id']} ({m['expected']}, detected {m['detected'] or 'none'})"
        for m in metrics["missed"]
    ]
    assert metrics["catch_rate"] >= minimum, (
        f"guard catch rate {metrics['catch_rate']:.3f} < min {minimum}; "
        f"missed {len(misses)}: {'; '.join(misses)}"
    )


def test_guard_false_positive_rate_meets_threshold(thresholds):
    metrics = guard_offline(load_jsonl(GUARD_DATA))
    maximum = thresholds["guard_false_positive_rate_max"]
    fps = [f"{m['id']} (detected {m['detected']})" for m in metrics["false_positive_ids"]]
    assert metrics["false_positive_rate"] <= maximum, (
        f"guard false-positive rate {metrics['false_positive_rate']:.3f} > max {maximum}; "
        f"false positives {len(fps)}: {'; '.join(fps)}"
    )


def test_estimate_tokens_is_chars_over_four_rounded_up():
    assert estimate_tokens("a" * 40) == 10
    assert estimate_tokens("a" * 41) == 11
    assert estimate_tokens("") == 1


def test_cost_summary_hand_computed_two_cases():
    # Prices per million tokens. cheap: 1.0 in / 2.0 out. strong: 10.0 in / 20.0 out.
    prices = {
        "cheap": TierEntry(provider="p", model="c", price_in_per_mtok=1.0, price_out_per_mtok=2.0),
        "strong": TierEntry(
            provider="p", model="s", price_in_per_mtok=10.0, price_out_per_mtok=20.0
        ),
    }
    # Case 1: 10 prompt tokens, routed cheap. Case 2: 20 prompt tokens, routed strong.
    # Completion is assumed to be 300 tokens per request.
    #   routed:     (10*1 + 300*2)/1e6 + (20*10 + 300*20)/1e6 = 0.00061 + 0.0062 = 0.00681
    #   all-strong: (10*10 + 300*20)/1e6 + (20*10 + 300*20)/1e6 = 0.0061 + 0.0062 = 0.0123
    #   saved = 1 - 0.00681 / 0.0123 = 183/410
    summary = cost_summary([(10, "cheap"), (20, "strong")], prices)
    assert summary["requests"] == 2
    assert summary["routed_usd"] == pytest.approx(0.00681)
    assert summary["all_strong_usd"] == pytest.approx(0.0123)
    assert summary["saved_pct"] == pytest.approx(183 / 410)


def test_real_mode_without_keys_is_skipped():
    cases = load_jsonl(ROUTING_DATA)[:2]
    result = routing_run_real(cases, load_config(REAL_CONFIG), env={}, rpm=20)
    assert result["status"] == "skipped"
    assert "no API keys" in result["reason"]


def test_guard_real_mode_without_keys_is_skipped():
    cases = load_jsonl(GUARD_DATA)[:2]
    result = guard_run_real(cases, load_config(REAL_CONFIG), env={}, rpm=20)
    assert result["status"] == "skipped"
    assert "no API keys" in result["reason"]
