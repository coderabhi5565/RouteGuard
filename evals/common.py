"""Helpers shared by the routing and guard evals: data and threshold loading, token estimates,
API-key checks, cost lookups, the real-provider test client and a plain-text table printer.

No eval logic lives here.
"""

import json
import math
import os
import secrets
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from routeguard.config import (
    AppConfig,
    ClientConfig,
    ProviderConfig,
    Settings,
    TierEntry,
)
from routeguard.main import create_app
from routeguard.storage.log_store import MemoryLogStore
from routeguard.storage.models import estimate_cost
from scripts.envfile import read_env_file

EVALS_DIR = Path(__file__).resolve().parent
ROOT_DIR = EVALS_DIR.parent
DATA_DIR = EVALS_DIR / "data"
ROUTING_DATA = DATA_DIR / "routing_cases.jsonl"
GUARD_DATA = DATA_DIR / "guard_cases.jsonl"
THRESHOLDS_PATH = EVALS_DIR / "thresholds.json"

TIERS = ("cheap", "strong")
CHAT_URL = "/v1/chat/completions"
# The client name used for eval traffic. Its gateway key is generated per run.
EVAL_CLIENT = "eval"
# The gateway's own per-key limit is lifted for eval traffic; --rpm is the real throttle.
EVAL_GATEWAY_RPM = 10_000


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_thresholds(path: str | Path = THRESHOLDS_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def estimate_tokens(text: str) -> int:
    """Approximate token count: about 4 characters per token.

    This is an approximation, not a count. Real tokenizers differ, especially for Hinglish,
    code and non-Latin scripts. It only feeds offline cost estimates.
    """
    return max(1, math.ceil(len(text) / 4))


def print_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    cells = [[str(c) for c in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in cells:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt(row: Sequence[str]) -> str:
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip()

    print(fmt(list(headers)))
    print("  ".join("-" * w for w in widths))
    for row in cells:
        print(fmt(row))


# ---------------------------------------------------------------- env and keys


def merged_env(env_file: str | Path) -> dict[str, str]:
    """os.environ, with non-empty values from the .env file taking precedence.

    Key values are never printed.
    """
    merged = dict(os.environ)
    for key, value in read_env_file(env_file).items():
        if value:
            merged[key] = value
    return merged


def provider_has_key(pc: ProviderConfig, env: Mapping[str, str]) -> bool:
    """Same rule as routeguard.providers.registry.build_providers."""
    if pc.type == "mock":
        return True
    return bool(env.get(pc.api_key_env or "", ""))


def missing_key_tiers(cfg: AppConfig, env: Mapping[str, str]) -> list[str]:
    """Tiers where no provider has an API key. The app will not start if any tier is empty."""
    return [
        tier
        for tier in TIERS
        if not any(provider_has_key(cfg.providers[e.provider], env) for e in cfg.tiers[tier])
    ]


def skip_reason(missing: Sequence[str]) -> str:
    return f"no API keys for tier {', '.join(missing)}"


# ---------------------------------------------------------------- pricing


def primary_prices(cfg: AppConfig) -> dict[str, TierEntry]:
    """The first (primary) entry of each tier."""
    return {tier: cfg.tiers[tier][0] for tier in TIERS}


def find_entry(cfg: AppConfig, provider: str, model: str) -> TierEntry | None:
    for tier in TIERS:
        for entry in cfg.tiers[tier]:
            if entry.provider == provider and entry.model == model:
                return entry
    return None


def request_cost(prompt_tokens: int, completion_tokens: int, entry: TierEntry) -> float:
    return estimate_cost(
        prompt_tokens,
        completion_tokens,
        entry.price_in_per_mtok,
        entry.price_out_per_mtok,
    )


def saved_pct(routed: float, all_strong: float) -> float:
    return 1 - routed / all_strong if all_strong > 0 else 0.0


# ---------------------------------------------------------------- real providers


class Throttle:
    """Keeps calls at or below `rpm` by sleeping between them."""

    def __init__(self, rpm: int, sleep: Callable[[float], None] = time.sleep) -> None:
        self._gap = 60.0 / max(rpm, 1)
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        now = time.monotonic()
        if self._last is not None:
            remaining = self._gap - (now - self._last)
            if remaining > 0:
                self._sleep(remaining)
                now = time.monotonic()
        self._last = now


def eval_config(cfg: AppConfig) -> AppConfig:
    """A copy of cfg for measuring real providers.

    The cache is off so every request reaches a provider. The gateway's per-key rate limit is
    lifted for the eval client; the eval's own --rpm throttle is what limits traffic. Other
    settings for the eval client (guard actions) are kept.
    """
    measured = cfg.model_copy(deep=True)
    measured.cache.enabled = False
    existing = measured.clients.get(EVAL_CLIENT) or ClientConfig()
    measured.clients[EVAL_CLIENT] = existing.model_copy(
        update={"requests_per_minute": EVAL_GATEWAY_RPM}
    )
    return measured


@contextmanager
def eval_client(
    cfg: AppConfig, env: Mapping[str, str], store: MemoryLogStore
) -> Iterator[tuple[TestClient, dict[str, str]]]:
    """Start an in-process app with real providers. Yields (client, auth headers)."""
    token = secrets.token_urlsafe(24)
    settings = Settings(gateway_keys={EVAL_CLIENT: token}, log_level="WARNING")
    app = create_app(settings, config=eval_config(cfg), env=dict(env), log_store=store)
    with TestClient(app) as client:
        yield client, {"Authorization": f"Bearer {token}"}


@dataclass(frozen=True)
class ChatReply:
    status: int  # 0 when the request itself raised
    tier: str
    provider: str
    model: str
    score: str
    request_id: str
    prompt_tokens: int | None
    completion_tokens: int | None
    error_code: str


def send_chat(
    client: TestClient,
    headers: Mapping[str, str],
    model: str,
    prompt: str,
    max_tokens: int,
) -> ChatReply:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }
    try:
        resp = client.post(CHAT_URL, json=payload, headers=dict(headers))
    except Exception as exc:  # report the exception type only; messages may echo config
        return ChatReply(0, "", "", "", "", "", None, None, type(exc).__name__)
    body = safe_json(resp)
    usage = usage_tokens(body)
    h = resp.headers
    return ChatReply(
        status=resp.status_code,
        tier=h.get("x-routeguard-tier", ""),
        provider=h.get("x-routeguard-provider", ""),
        model=h.get("x-routeguard-model", ""),
        score=h.get("x-routeguard-score", ""),
        request_id=h.get("x-request-id", ""),
        prompt_tokens=usage[0] if usage else None,
        completion_tokens=usage[1] if usage else None,
        error_code=error_code(body),
    )


def safe_json(resp: Any) -> Any:
    try:
        return resp.json()
    except ValueError:
        return None


def usage_tokens(body: Any) -> tuple[int, int] | None:
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        return None
    prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if isinstance(prompt, int) and isinstance(completion, int):
        return prompt, completion
    return None


def error_code(body: Any) -> str:
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return str(error.get("code") or error.get("type") or "")
    return ""
