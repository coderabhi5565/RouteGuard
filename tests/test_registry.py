import logging
import sys
import types
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from routeguard.config import AppConfig, load_config
from routeguard.providers.mock import MockProvider
from routeguard.providers.registry import build_providers, usable_tiers

MOCK_CONFIG = Path(__file__).resolve().parents[1] / "config.mock.yaml"
OPENAI_KEY_ENV = "ROUTEGUARD_TEST_OPENAI_KEY"


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as http:
        yield http


class FakeOpenAICompatProvider:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.name = kwargs["name"]


@pytest.fixture
def fake_openai_module(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("routeguard.providers.openai_compat")
    module.OpenAICompatProvider = FakeOpenAICompatProvider  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "routeguard.providers.openai_compat", module)


def _config(providers: dict[str, dict[str, Any]], cheap: list[str], strong: list[str]) -> AppConfig:
    return AppConfig.model_validate(
        {
            "providers": providers,
            "tiers": {
                "cheap": [{"provider": p, "model": f"{p}-model"} for p in cheap],
                "strong": [{"provider": p, "model": f"{p}-model"} for p in strong],
            },
        }
    )


def _openai_config() -> AppConfig:
    return _config(
        {
            "openai_x": {
                "type": "openai_compatible",
                "base_url": "https://example.invalid/v1",
                "api_key_env": OPENAI_KEY_ENV,
                "timeout_s": 12.0,
                "extra_headers": {"X-Test": "1"},
            },
            "mock_a": {"type": "mock"},
        },
        cheap=["openai_x", "mock_a"],
        strong=["mock_a"],
    )


async def test_builds_mock_providers_from_config_mock_yaml(client):
    cfg = load_config(MOCK_CONFIG)
    providers, skipped = build_providers(cfg, {}, client)

    assert skipped == []
    assert set(providers) == set(cfg.providers)
    assert all(isinstance(p, MockProvider) for p in providers.values())
    flaky = providers["mock_flaky"]
    assert isinstance(flaky, MockProvider)
    assert flaky.latency_ms == 40
    assert flaky.failure_rate == 0.2
    assert flaky.failure_mode == "server_error"


async def test_openai_provider_skipped_when_env_missing(client, caplog):
    caplog.set_level(logging.WARNING)
    providers, skipped = build_providers(_openai_config(), {}, client)

    assert skipped == ["openai_x"]
    assert "openai_x" not in providers
    assert "mock_a" in providers
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("openai_x" in w and OPENAI_KEY_ENV in w for w in warnings)


async def test_openai_provider_skipped_when_env_empty(client):
    _, skipped = build_providers(_openai_config(), {OPENAI_KEY_ENV: ""}, client)
    assert skipped == ["openai_x"]


async def test_openai_provider_built_when_env_present(client, fake_openai_module):
    secret = "sk-test-secret-value"
    providers, skipped = build_providers(_openai_config(), {OPENAI_KEY_ENV: secret}, client)

    assert skipped == []
    openai = providers["openai_x"]
    assert isinstance(openai, FakeOpenAICompatProvider)
    assert openai.kwargs == {
        "name": "openai_x",
        "base_url": "https://example.invalid/v1",
        "api_key": secret,
        "timeout_s": 12.0,
        "client": client,
        "extra_headers": {"X-Test": "1"},
    }


async def test_usable_tiers_filters_and_preserves_order(client):
    cfg = _config(
        {"a": {"type": "mock"}, "b": {"type": "mock"}, "c": {"type": "mock"}},
        cheap=["c", "b", "a"],
        strong=["b", "c"],
    )
    providers = {"a": MockProvider("a"), "c": MockProvider("c")}

    tiers = usable_tiers(cfg, providers)

    assert [e.provider for e in tiers["cheap"]] == ["c", "a"]
    assert [e.provider for e in tiers["strong"]] == ["c"]
    assert tiers["cheap"][0].model == "c-model"


async def test_usable_tiers_keeps_full_mock_config(client):
    cfg = load_config(MOCK_CONFIG)
    providers, _ = build_providers(cfg, {}, client)

    tiers = usable_tiers(cfg, providers)

    assert [e.provider for e in tiers["cheap"]] == [e.provider for e in cfg.tiers["cheap"]]
    assert [e.provider for e in tiers["strong"]] == [e.provider for e in cfg.tiers["strong"]]


async def test_usable_tiers_raises_when_tier_empty():
    cfg = _config(
        {"a": {"type": "mock"}, "b": {"type": "mock"}},
        cheap=["a"],
        strong=["b"],
    )
    providers = {"a": MockProvider("a")}

    with pytest.raises(ValueError, match="no usable providers for tier 'strong'"):
        usable_tiers(cfg, providers)
