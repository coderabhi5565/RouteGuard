"""Loads config.yaml (non-secret settings) and environment variables (secrets)."""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

Tier = Literal["cheap", "strong"]
FailureMode = Literal[
    "timeout", "rate_limited", "server_error", "client_error", "empty", "malformed"
]


class ProviderConfig(BaseModel):
    type: Literal["openai_compatible", "mock"]
    base_url: str | None = None
    api_key_env: str | None = None
    timeout_s: float = 30.0
    extra_headers: dict[str, str] = Field(default_factory=dict)
    # Mock-only settings
    latency_ms: float = 0.0
    failure_rate: float = 0.0
    failure_mode: FailureMode = "server_error"

    @model_validator(mode="after")
    def _check(self) -> "ProviderConfig":
        if self.type == "openai_compatible" and not (self.base_url and self.api_key_env):
            raise ValueError("openai_compatible providers need base_url and api_key_env")
        return self


class TierEntry(BaseModel):
    provider: str
    model: str
    # USD per million tokens. Used for cost estimates; free-tier usage is billed $0.
    price_in_per_mtok: float = 0.0
    price_out_per_mtok: float = 0.0


class RoutingConfig(BaseModel):
    # "auto" requests with complexity score >= this go to the strong tier.
    strong_threshold: float = 0.5


class BreakerConfig(BaseModel):
    failure_threshold: int = 3
    cooldown_s: float = 30.0


class CacheConfig(BaseModel):
    enabled: bool = True
    ttl_s: int = 3600


class RateLimitConfig(BaseModel):
    requests_per_minute: int = 60


PiiAction = Literal["redact", "block"]
InjectionAction = Literal["block", "flag"]


class GuardrailsConfig(BaseModel):
    enabled: bool = True
    # What to do when the prompt contains emails, phone numbers or card numbers.
    pii_action: PiiAction = "redact"
    # "flag" only logs the decision and lets the request through.
    injection_action: InjectionAction = "block"


class ClientConfig(BaseModel):
    requests_per_minute: int | None = None
    pii_action: PiiAction | None = None
    injection_action: InjectionAction | None = None


class StatsConfig(BaseModel):
    # /stats is computed over the most recent N logged requests.
    window: int = 10_000


class AppConfig(BaseModel):
    providers: dict[str, ProviderConfig]
    tiers: dict[Tier, list[TierEntry]]
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    breaker: BreakerConfig = Field(default_factory=BreakerConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    clients: dict[str, ClientConfig] = Field(default_factory=dict)
    stats: StatsConfig = Field(default_factory=StatsConfig)
    guardrails: GuardrailsConfig = Field(default_factory=GuardrailsConfig)

    @model_validator(mode="after")
    def _check_tiers(self) -> "AppConfig":
        for tier in ("cheap", "strong"):
            if not self.tiers.get(tier):
                raise ValueError(f"tier '{tier}' must list at least one provider")
            for entry in self.tiers[tier]:
                if entry.provider not in self.providers:
                    raise ValueError(f"tier '{tier}' uses unknown provider '{entry.provider}'")
        return self

    def rpm_for(self, client: str) -> int:
        override = self.clients.get(client)
        if override and override.requests_per_minute is not None:
            return override.requests_per_minute
        return self.rate_limit.requests_per_minute

    def pii_action_for(self, client: str) -> PiiAction:
        override = self.clients.get(client)
        if override and override.pii_action is not None:
            return override.pii_action
        return self.guardrails.pii_action

    def injection_action_for(self, client: str) -> InjectionAction:
        override = self.clients.get(client)
        if override and override.injection_action is not None:
            return override.injection_action
        return self.guardrails.injection_action


def load_config(path: str | Path) -> AppConfig:
    with open(path, encoding="utf-8") as f:
        return AppConfig.model_validate(yaml.safe_load(f))


class Settings(BaseModel):
    """Everything read from the environment."""

    config_path: str = "config.yaml"
    # client_name -> gateway key
    gateway_keys: dict[str, str] = Field(default_factory=dict)
    redis_url: str | None = None
    database_url: str | None = None
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            config_path=os.getenv("ROUTEGUARD_CONFIG", "config.yaml"),
            gateway_keys=parse_gateway_keys(os.getenv("ROUTEGUARD_KEYS", "")),
            redis_url=os.getenv("REDIS_URL") or None,
            database_url=os.getenv("DATABASE_URL") or None,
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )


def parse_gateway_keys(raw: str) -> dict[str, str]:
    """Parse "app1:key1,app2:key2" into {"app1": "key1", "app2": "key2"}."""
    keys: dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        client, sep, key = item.partition(":")
        if not sep or not client.strip() or not key.strip():
            raise ValueError("ROUTEGUARD_KEYS entries must look like client_name:key")
        keys[client.strip()] = key.strip()
    return keys
