"""Builds provider instances from config and keeps only the tier entries that can serve."""

import logging
from collections.abc import Mapping

import httpx

from routeguard.config import AppConfig, ProviderConfig, Tier, TierEntry
from routeguard.providers.base import Provider
from routeguard.providers.mock import MockProvider

log = logging.getLogger(__name__)


def build_providers(
    cfg: AppConfig, env: Mapping[str, str], client: httpx.AsyncClient
) -> tuple[dict[str, Provider], list[str]]:
    """Return (providers by name, names skipped because their API key is missing)."""
    providers: dict[str, Provider] = {}
    skipped: list[str] = []
    for name, pc in cfg.providers.items():
        if pc.type == "mock":
            providers[name] = _build_mock(name, pc)
            continue
        api_key = env.get(pc.api_key_env or "", "")
        if not api_key:
            log.warning(
                "skipping provider %s: environment variable %s is not set",
                name,
                pc.api_key_env,
            )
            skipped.append(name)
            continue
        providers[name] = _build_openai(name, pc, api_key, client)
    return providers, skipped


def _build_mock(name: str, pc: ProviderConfig) -> MockProvider:
    return MockProvider(
        name,
        latency_ms=pc.latency_ms,
        failure_rate=pc.failure_rate,
        failure_mode=pc.failure_mode,
    )


def _build_openai(
    name: str, pc: ProviderConfig, api_key: str, client: httpx.AsyncClient
) -> Provider:
    # Imported lazily so mock-only setups never load the HTTP provider.
    from routeguard.providers.openai_compat import OpenAICompatProvider

    return OpenAICompatProvider(
        name=name,
        base_url=pc.base_url or "",
        api_key=api_key,
        timeout_s=pc.timeout_s,
        client=client,
        extra_headers=pc.extra_headers,
    )


def usable_tiers(cfg: AppConfig, providers: Mapping[str, Provider]) -> dict[Tier, list[TierEntry]]:
    """Tier entries whose provider was built, in their configured order."""
    result: dict[Tier, list[TierEntry]] = {}
    for tier, entries in cfg.tiers.items():
        usable = [e for e in entries if e.provider in providers]
        if not usable:
            raise ValueError(
                f"no usable providers for tier '{tier}'; set the API keys or use config.mock.yaml"
            )
        result[tier] = usable
    return result
