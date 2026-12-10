"""Bearer parsing and gateway key matching."""

import hmac

import pytest

from routeguard.auth import find_client, parse_bearer


@pytest.mark.parametrize(
    ("header", "token"),
    [
        ("Bearer abc123", "abc123"),
        ("bearer abc123", "abc123"),
        ("BEARER   abc123  ", "abc123"),
        (None, None),
        ("", None),
        ("Bearer", None),
        ("Bearer    ", None),
        ("Basic abc123", None),
        ("abc123", None),
    ],
)
def test_parse_bearer(header: str | None, token: str | None) -> None:
    assert parse_bearer(header) == token


def test_find_client_matches_exact_key() -> None:
    keys = {"app": "key-one", "batch": "key-two"}
    assert find_client("key-two", keys) == "batch"
    assert find_client("key-one", keys) == "app"


def test_find_client_rejects_prefixes_and_unknown_keys() -> None:
    keys = {"app": "key-one"}
    assert find_client("key", keys) is None
    assert find_client("key-one-extra", keys) is None
    assert find_client("other", keys) is None


def test_find_client_without_token_or_keys() -> None:
    assert find_client(None, {"app": "key-one"}) is None
    assert find_client("key-one", {}) is None
    assert find_client("", {"app": ""}) is None


def test_find_client_compares_every_key(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[bytes, bytes]] = []
    real = hmac.compare_digest

    def counting(a: bytes, b: bytes) -> bool:
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(hmac, "compare_digest", counting)
    keys = {"first": "k1", "second": "k2", "third": "k3"}
    assert find_client("k1", keys) == "first"
    assert len(calls) == len(keys)
