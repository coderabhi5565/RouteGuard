import pytest

from routeguard.clock import FakeClock
from routeguard.config import AppConfig, ClientConfig, load_config, parse_gateway_keys
from routeguard.schemas import ChatRequest


def test_parse_gateway_keys():
    assert parse_gateway_keys(" a:k1 , b:k2,") == {"a": "k1", "b": "k2"}
    assert parse_gateway_keys("") == {}


@pytest.mark.parametrize("raw", ["nokey", "a:", ":k"])
def test_parse_gateway_keys_rejects_bad_entries(raw):
    with pytest.raises(ValueError):
        parse_gateway_keys(raw)


def test_mock_config_loads():
    cfg = load_config("config.mock.yaml")
    assert cfg.tiers["cheap"] and cfg.tiers["strong"]


def test_tier_with_unknown_provider_rejected():
    with pytest.raises(ValueError):
        AppConfig.model_validate(
            {
                "providers": {"m": {"type": "mock"}},
                "tiers": {"cheap": [{"provider": "x", "model": "y"}], "strong": []},
            }
        )


def test_openai_provider_needs_base_url_and_key_env():
    with pytest.raises(ValueError):
        AppConfig.model_validate(
            {
                "providers": {"p": {"type": "openai_compatible"}},
                "tiers": {"cheap": [{"provider": "p", "model": "m"}]},
            }
        )


def test_rpm_override_per_client():
    cfg = load_config("config.mock.yaml")
    cfg.clients["vip"] = ClientConfig()
    cfg.clients["vip"].requests_per_minute = 5
    assert cfg.rpm_for("vip") == 5
    assert cfg.rpm_for("other") == cfg.rate_limit.requests_per_minute


def test_fake_clock_advances():
    c = FakeClock(100.0)
    c.advance(2.5)
    assert c.now() == 102.5 and c.monotonic() == 102.5


def test_chat_request_payload_and_prompt_text():
    req = ChatRequest.model_validate(
        {
            "model": "auto",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0,
            "seed": 7,
            "stream": False,
        }
    )
    assert req.provider_payload("real-model")["model"] == "real-model"
    assert req.prompt_text() == "hi"


def test_real_config_loads_and_uses_env_var_names_only():
    cfg = load_config("config.yaml")
    assert {"cheap", "strong"} <= set(cfg.tiers)
    for pc in cfg.providers.values():
        assert pc.api_key_env and pc.api_key_env.isupper()


def test_guard_actions_default_and_per_client_override():
    cfg = load_config("config.mock.yaml")
    assert cfg.pii_action_for("anyone") == "redact"
    assert cfg.injection_action_for("anyone") == "block"
    cfg.clients["strict"] = ClientConfig(pii_action="block", injection_action="flag")
    assert cfg.pii_action_for("strict") == "block"
    assert cfg.injection_action_for("strict") == "flag"
