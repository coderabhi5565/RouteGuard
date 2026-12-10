"""Real-provider smoke test for RouteGuard.

Run from the project root:
    .venv/bin/python -m scripts.smoke_real [--config config.yaml] [--env-file .env]

Sends a few real requests through the gateway to every provider that has an API key.
Providers without a key are reported as skipped. Key values are never printed.
Exit code is 1 if any check FAILED, else 0.
"""

import argparse
import json
import os
import secrets
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from fastapi.testclient import TestClient

from routeguard.config import AppConfig, ProviderConfig, Settings, Tier, TierEntry, load_config
from routeguard.main import create_app
from routeguard.storage.log_store import MemoryLogStore
from scripts.envfile import read_env_file

TIERS: tuple[Tier, ...] = ("cheap", "strong")
PROMPT = "Reply with the single word: pong"
INVALID_KEY = "invalid-key-routeguard-smoke-test"
URL = "/v1/chat/completions"
PASS, FAIL, SKIPPED = "PASS", "FAIL", "SKIPPED"
REPLY_PREVIEW_CHARS = 60

CheckKind = Literal["complete", "stream", "fallback"]


@dataclass(frozen=True)
class PlannedCheck:
    name: str
    kind: CheckKind
    tier: Tier
    expected_provider: str | None = None
    expected_model: str | None = None
    # Fallback only: the provider whose key is replaced by INVALID_KEY, and its env var.
    broken_provider: str | None = None
    broken_env: str | None = None
    skip_reason: str | None = None


@dataclass(frozen=True)
class Result:
    name: str
    status: str
    detail: str


@dataclass(frozen=True)
class Observed:
    status: int
    tier: str
    provider: str
    model: str
    fallbacks: int | None
    latency_ms: float
    usage: str
    reply: str
    error_code: str = ""
    # Streaming only.
    chunks: int | None = None
    done_seen: bool = False


# ---------------------------------------------------------------- planning (no network)


def provider_available(pc: ProviderConfig, env: Mapping[str, str]) -> bool:
    """Same rule as routeguard.providers.registry.build_providers."""
    if pc.type == "mock":
        return True
    return bool(env.get(pc.api_key_env or ""))


def available_entries(cfg: AppConfig, env: Mapping[str, str], tier: Tier) -> list[TierEntry]:
    return [e for e in cfg.tiers[tier] if provider_available(cfg.providers[e.provider], env)]


def _tier_skip_reason(cfg: AppConfig, env: Mapping[str, str], tier: Tier) -> str | None:
    """Why checks for `tier` cannot run, or None. The app only starts if every tier is usable."""
    if not available_entries(cfg, env, tier):
        return f"no API key for any provider in tier {tier}"
    for other in TIERS:
        if not available_entries(cfg, env, other):
            return f"app cannot start: no API key for any provider in tier {other}"
    return None


def _complete_check(cfg: AppConfig, env: Mapping[str, str], tier: Tier) -> PlannedCheck:
    name = f"{tier}: non-streaming"
    reason = _tier_skip_reason(cfg, env, tier)
    if reason:
        return PlannedCheck(name, "complete", tier, skip_reason=reason)
    first = available_entries(cfg, env, tier)[0]
    return PlannedCheck(
        name, "complete", tier, expected_provider=first.provider, expected_model=first.model
    )


def _stream_check(cfg: AppConfig, env: Mapping[str, str]) -> PlannedCheck:
    reason = _tier_skip_reason(cfg, env, "cheap")
    return PlannedCheck("cheap: streaming", "stream", "cheap", skip_reason=reason)


def _fallback_check(cfg: AppConfig, env: Mapping[str, str]) -> PlannedCheck:
    name = "cheap: fallback"
    reason = _tier_skip_reason(cfg, env, "cheap")
    if reason:
        return PlannedCheck(name, "fallback", "cheap", skip_reason=reason)
    avail = available_entries(cfg, env, "cheap")
    primary = avail[0]
    nxt = next((e for e in avail if e.provider != primary.provider), None)
    if nxt is None:
        return PlannedCheck(
            name,
            "fallback",
            "cheap",
            skip_reason="fewer than 2 providers in tier cheap have API keys",
        )
    primary_pc = cfg.providers[primary.provider]
    if primary_pc.type != "openai_compatible" or not primary_pc.api_key_env:
        return PlannedCheck(
            name,
            "fallback",
            "cheap",
            skip_reason=f"first provider {primary.provider} has no API key env var",
        )
    return PlannedCheck(
        name,
        "fallback",
        "cheap",
        expected_provider=nxt.provider,
        expected_model=nxt.model,
        broken_provider=primary.provider,
        broken_env=primary_pc.api_key_env,
    )


def plan_checks(cfg: AppConfig, env: Mapping[str, str]) -> list[PlannedCheck]:
    """Decide what to run and what each check must observe. Makes no network calls."""
    return [
        _complete_check(cfg, env, "cheap"),
        _complete_check(cfg, env, "strong"),
        _stream_check(cfg, env),
        _fallback_check(cfg, env),
    ]


# ---------------------------------------------------------------- env and reporting


def merged_env(env_file: str) -> dict[str, str]:
    """os.environ, with non-empty values from the .env file taking precedence."""
    merged = dict(os.environ)
    for key, value in read_env_file(env_file).items():
        if value:
            merged[key] = value
    return merged


def report_keys(cfg: AppConfig, env: Mapping[str, str]) -> None:
    """Print key NAMES and whether they are set. Values are never read out."""
    for name, pc in cfg.providers.items():
        if pc.type != "openai_compatible":
            continue
        state = "set" if env.get(pc.api_key_env or "") else "missing -> skipped"
        print(f"{name}: key {pc.api_key_env} {state}")
    print()


def _preview(text: str) -> str:
    return text.replace("\n", " ")[:REPLY_PREVIEW_CHARS]


def _print_observed(name: str, obs: Observed) -> None:
    fallbacks = "-" if obs.fallbacks is None else str(obs.fallbacks)
    print(f"[{name}]")
    print(
        f"  HTTP {obs.status}  tier={obs.tier or '-'}  provider={obs.provider or '-'}  "
        f"model={obs.model or '-'}  fallbacks={fallbacks}  latency={obs.latency_ms:.0f} ms"
    )
    if obs.chunks is not None:
        print(f"  stream: {obs.chunks} content chunks, [DONE] seen={obs.done_seen}")
    else:
        print(f"  usage: {obs.usage}")
    if obs.error_code:
        print(f"  error code: {obs.error_code}")
    print(f'  reply: "{_preview(obs.reply)}"')


# ---------------------------------------------------------------- request helpers


def _payload(model: str, stream: bool) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 16,
        "temperature": 0.2,
        "stream": stream,
    }


def _int_header(headers: httpx.Headers, name: str) -> int | None:
    try:
        return int(headers[name])
    except (KeyError, ValueError):
        return None


def _usage_text(body: Any) -> str:
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict):
        return "n/a"
    return (
        f"prompt={usage.get('prompt_tokens')} completion={usage.get('completion_tokens')} "
        f"total={usage.get('total_tokens')}"
    )


def _reply_text(body: Any) -> str:
    try:
        return str(body["choices"][0]["message"]["content"] or "")
    except (KeyError, IndexError, TypeError):
        return ""


def _error_code(body: Any) -> str:
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        return str(error.get("code") or error.get("type") or "")
    return ""


def _observe_complete(resp: httpx.Response, latency_ms: float) -> Observed:
    try:
        body: Any = resp.json()
    except ValueError:
        body = None
    return Observed(
        status=resp.status_code,
        tier=resp.headers.get("x-routeguard-tier", ""),
        provider=resp.headers.get("x-routeguard-provider", ""),
        model=resp.headers.get("x-routeguard-model", ""),
        fallbacks=_int_header(resp.headers, "x-routeguard-fallbacks"),
        latency_ms=latency_ms,
        usage=_usage_text(body),
        reply=_reply_text(body),
        error_code=_error_code(body),
    )


def _send_complete(client: TestClient, tier: str, headers: dict[str, str]) -> Observed:
    start = time.perf_counter()
    resp = client.post(URL, json=_payload(tier, False), headers=headers)
    return _observe_complete(resp, (time.perf_counter() - start) * 1000)


def _content_of_chunk(data: str) -> str:
    try:
        chunk = json.loads(data)
        return str(chunk["choices"][0]["delta"].get("content") or "")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return ""


def _send_stream(client: TestClient, headers: dict[str, str]) -> Observed:
    start = time.perf_counter()
    with client.stream("POST", URL, json=_payload("cheap", True), headers=headers) as resp:
        lines = [line.strip() for line in resp.iter_lines()]
    latency_ms = (time.perf_counter() - start) * 1000
    data_lines = [ln[len("data:") :].strip() for ln in lines if ln.startswith("data:")]
    contents = [_content_of_chunk(d) for d in data_lines if d != "[DONE]"]
    contents = [c for c in contents if c]
    return Observed(
        status=resp.status_code,
        tier=resp.headers.get("x-routeguard-tier", ""),
        provider=resp.headers.get("x-routeguard-provider", ""),
        model=resp.headers.get("x-routeguard-model", ""),
        fallbacks=_int_header(resp.headers, "x-routeguard-fallbacks"),
        latency_ms=latency_ms,
        usage="n/a",
        reply="".join(contents),
        chunks=len(contents),
        done_seen=bool(data_lines) and data_lines[-1] == "[DONE]",
    )


# ---------------------------------------------------------------- judging


def _judge_complete(check: PlannedCheck, obs: Observed) -> tuple[str, str]:
    if obs.status != 200:
        return FAIL, f"HTTP {obs.status} {obs.error_code}".strip()
    if obs.provider != check.expected_provider or obs.model != check.expected_model:
        return FAIL, (
            f"expected {check.expected_provider}/{check.expected_model}, "
            f"got {obs.provider}/{obs.model}"
        )
    if obs.fallbacks != 0:
        return FAIL, f"fallbacks={obs.fallbacks}, expected 0"
    return PASS, f"{obs.provider} {obs.model}"


def _judge_stream(obs: Observed) -> tuple[str, str]:
    if obs.status != 200:
        return FAIL, f"HTTP {obs.status} {obs.error_code}".strip()
    if not obs.chunks:
        return FAIL, "no content chunks"
    if not obs.done_seen:
        return FAIL, "last data line is not [DONE]"
    return PASS, f"{obs.chunks} chunks via {obs.provider} {obs.model}"


def _judge_fallback(check: PlannedCheck, obs: Observed) -> tuple[str, str]:
    if obs.status != 200:
        return FAIL, f"HTTP {obs.status} {obs.error_code}".strip()
    if obs.provider != check.expected_provider:
        return FAIL, f"expected next provider {check.expected_provider}, got {obs.provider}"
    if obs.fallbacks is None or obs.fallbacks < 1:
        return FAIL, f"fallbacks={obs.fallbacks}, expected >= 1"
    return PASS, f"{check.broken_provider} rejected key; served by {obs.provider}"


# ---------------------------------------------------------------- running


@contextmanager
def _started_client(
    cfg: AppConfig, config_path: str, env: Mapping[str, str]
) -> Iterator[tuple[TestClient, dict[str, str]]]:
    """Start a fresh in-process app and yield (client, auth headers)."""
    token = secrets.token_urlsafe(24)
    settings = Settings(gateway_keys={"smoke": token}, config_path=config_path, log_level="WARNING")
    app = create_app(settings, config=cfg, env=env, log_store=MemoryLogStore())
    with TestClient(app) as client:
        yield client, {"Authorization": f"Bearer {token}"}


def _run_main_checks(
    cfg: AppConfig, config_path: str, env: Mapping[str, str], checks: list[PlannedCheck]
) -> list[Result]:
    runnable = [c for c in checks if c.skip_reason is None]
    if not runnable:
        return [Result(c.name, SKIPPED, c.skip_reason or "") for c in checks]
    results: list[Result] = []
    with _started_client(cfg, config_path, env) as (client, headers):
        for check in checks:
            if check.skip_reason is not None:
                results.append(Result(check.name, SKIPPED, check.skip_reason))
                continue
            results.append(_run_one(check, client, headers))
    return results


def _run_one(check: PlannedCheck, client: TestClient, headers: dict[str, str]) -> Result:
    try:
        if check.kind == "stream":
            obs = _send_stream(client, headers)
            _print_observed(check.name, obs)
            status, detail = _judge_stream(obs)
        else:
            obs = _send_complete(client, check.tier, headers)
            _print_observed(check.name, obs)
            judge = _judge_complete if check.kind == "complete" else _judge_fallback
            status, detail = judge(check, obs)
    except Exception as exc:  # report the exception type only; messages may echo config
        status, detail = FAIL, f"unexpected {type(exc).__name__}"
    return Result(check.name, status, detail)


def _run_fallback_check(
    check: PlannedCheck, cfg: AppConfig, config_path: str, env: Mapping[str, str]
) -> Result:
    if check.skip_reason is not None or check.broken_env is None:
        return Result(check.name, SKIPPED, check.skip_reason or "no broken provider")
    broken_env = dict(env)
    broken_env[check.broken_env] = INVALID_KEY
    with _started_client(cfg, config_path, broken_env) as (client, headers):
        return _run_one(check, client, headers)


def run(cfg: AppConfig, config_path: str, env: Mapping[str, str]) -> list[Result]:
    checks = plan_checks(cfg, env)
    main_checks = [c for c in checks if c.kind != "fallback"]
    results = _run_main_checks(cfg, config_path, env, main_checks)
    for check in checks:
        if check.kind == "fallback":
            results.append(_run_fallback_check(check, cfg, config_path, env))
    return results


def print_summary(results: list[Result]) -> None:
    width = max([len("CHECK")] + [len(r.name) for r in results])
    print()
    print(f"{'RESULT':<8} {'CHECK':<{width}}  DETAIL")
    for r in results:
        print(f"{r.status:<8} {r.name:<{width}}  {r.detail}")
    counts = {s: sum(1 for r in results if r.status == s) for s in (PASS, FAIL, SKIPPED)}
    print(f"\nPASS={counts[PASS]} FAIL={counts[FAIL]} SKIPPED={counts[SKIPPED]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RouteGuard real-provider smoke test.")
    parser.add_argument("--config", default="config.yaml", help="path to config.yaml")
    parser.add_argument("--env-file", default=".env", help="path to .env (may be missing)")
    args = parser.parse_args(argv)

    env = merged_env(args.env_file)
    cfg = load_config(args.config)
    report_keys(cfg, env)
    results = run(cfg, args.config, env)
    print_summary(results)
    return 1 if any(r.status == FAIL for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
