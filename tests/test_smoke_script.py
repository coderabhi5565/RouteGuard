"""Unit tests for the real-provider smoke script. No network calls."""

from pathlib import Path

from routeguard.config import AppConfig
from scripts.envfile import read_env_file
from scripts.smoke_real import PlannedCheck, plan_checks

KEY_A = "FAKE_KEY_A"
KEY_B = "FAKE_KEY_B"


def _config() -> AppConfig:
    provider = {
        "type": "openai_compatible",
        "base_url": "http://fake.invalid/v1",
    }
    return AppConfig.model_validate(
        {
            "providers": {
                "alpha": {**provider, "api_key_env": KEY_A},
                "beta": {**provider, "api_key_env": KEY_B},
            },
            "tiers": {
                "cheap": [
                    {"provider": "alpha", "model": "alpha-cheap"},
                    {"provider": "beta", "model": "beta-cheap"},
                ],
                "strong": [
                    {"provider": "alpha", "model": "alpha-strong"},
                    {"provider": "beta", "model": "beta-strong"},
                ],
            },
        }
    )


def _by_name(checks: list[PlannedCheck]) -> dict[str, PlannedCheck]:
    return {c.name: c for c in checks}


# ---------------------------------------------------------------- read_env_file


def test_read_env_file_parses_comments_quotes_and_blanks(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# a comment",
                "",
                "PLAIN=value",
                'DOUBLE="quoted value"',
                "SINGLE='single quoted'",
                "EMPTY=",
                "NO_EQUALS_LINE",
                "  SPACED = spaced  ",
                'MISMATCH="open',
            ]
        ),
        encoding="utf-8",
    )
    assert read_env_file(env_file) == {
        "PLAIN": "value",
        "DOUBLE": "quoted value",
        "SINGLE": "single quoted",
        "EMPTY": "",
        "SPACED": "spaced",
        "MISMATCH": '"open',
    }


def test_read_env_file_missing_file_returns_empty(tmp_path: Path) -> None:
    assert read_env_file(tmp_path / "does-not-exist.env") == {}


# ---------------------------------------------------------------- plan_checks


def test_plan_both_keys_present_expects_first_then_second() -> None:
    env = {KEY_A: "x", KEY_B: "y"}
    checks = _by_name(plan_checks(_config(), env))

    cheap = checks["cheap: non-streaming"]
    assert cheap.skip_reason is None
    assert (cheap.expected_provider, cheap.expected_model) == ("alpha", "alpha-cheap")

    strong = checks["strong: non-streaming"]
    assert strong.skip_reason is None
    assert (strong.expected_provider, strong.expected_model) == ("alpha", "alpha-strong")

    assert checks["cheap: streaming"].skip_reason is None

    fallback = checks["cheap: fallback"]
    assert fallback.skip_reason is None
    assert (fallback.expected_provider, fallback.expected_model) == ("beta", "beta-cheap")
    assert fallback.broken_provider == "alpha"
    assert fallback.broken_env == KEY_A


def test_plan_only_second_key_present_expects_second_and_skips_fallback() -> None:
    env = {KEY_B: "y"}
    checks = _by_name(plan_checks(_config(), env))

    cheap = checks["cheap: non-streaming"]
    assert cheap.skip_reason is None
    assert (cheap.expected_provider, cheap.expected_model) == ("beta", "beta-cheap")

    strong = checks["strong: non-streaming"]
    assert (strong.expected_provider, strong.expected_model) == ("beta", "beta-strong")

    fallback = checks["cheap: fallback"]
    assert fallback.skip_reason is not None
    assert fallback.expected_provider is None


def test_plan_no_keys_skips_every_tier() -> None:
    checks = _by_name(plan_checks(_config(), {}))

    cheap = checks["cheap: non-streaming"]
    assert cheap.skip_reason == "no API key for any provider in tier cheap"
    assert cheap.expected_provider is None

    strong = checks["strong: non-streaming"]
    assert strong.skip_reason == "no API key for any provider in tier strong"

    assert checks["cheap: streaming"].skip_reason is not None
    assert checks["cheap: fallback"].skip_reason is not None
