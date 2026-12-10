"""HTTP layer: auth, chat completions, rate limits, stats, health, dashboard, logging."""

import asyncio
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from fastapi.testclient import TestClient

from routeguard.clock import FakeClock
from routeguard.config import AppConfig, Settings
from routeguard.main import create_app
from routeguard.storage.log_store import MemoryLogStore

KEY = "test-key"
AUTH = {"Authorization": f"Bearer {KEY}"}
MARKER = "ZQX-PROMPT-MARKER-42"
START = 60 * 28_333_333


def make_config(
    *,
    failing: frozenset[str] = frozenset(),
    rpm: int = 600,
    breaker_threshold: int = 3,
) -> AppConfig:
    providers = {
        name: {
            "type": "mock",
            "latency_ms": 0,
            "failure_rate": 1.0 if name in failing else 0.0,
        }
        for name in ("mock_a", "mock_b")
    }
    return AppConfig.model_validate(
        {
            "providers": providers,
            "tiers": {
                "cheap": [
                    {"provider": "mock_a", "model": "cheap-a-model"},
                    {"provider": "mock_b", "model": "cheap-b-model"},
                ],
                "strong": [{"provider": "mock_b", "model": "strong-model"}],
            },
            "breaker": {"failure_threshold": breaker_threshold},
            "rate_limit": {"requests_per_minute": rpm},
        }
    )


@contextmanager
def serving(
    config: AppConfig | None = None, store: MemoryLogStore | None = None
) -> Iterator[TestClient]:
    app = create_app(
        Settings(gateway_keys={"app": KEY}, config_path="unused"),
        config=config or make_config(),
        env={},
        clock=FakeClock(start=START),
        log_store=store or MemoryLogStore(),
    )
    with TestClient(app) as client:
        yield client


def chat(model: str = "auto", content: str = "hello", **extra: Any) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": content}], **extra}


def error_of(resp: Any) -> dict[str, Any]:
    return resp.json()["error"]


def test_missing_or_wrong_auth_is_401_with_challenge() -> None:
    with serving() as client:
        no_header = client.post("/v1/chat/completions", json=chat())
        wrong_key = client.post(
            "/v1/chat/completions", json=chat(), headers={"Authorization": "Bearer nope"}
        )
        basic = client.post(
            "/v1/chat/completions", json=chat(), headers={"Authorization": f"Basic {KEY}"}
        )
        for resp in (no_header, wrong_key, basic):
            assert resp.status_code == 401
            assert resp.headers["WWW-Authenticate"] == "Bearer"
            assert error_of(resp)["code"] == "invalid_api_key"
        assert client.get("/v1/models").status_code == 401
        assert client.get("/stats").status_code == 401


def test_right_key_is_accepted() -> None:
    with serving() as client:
        resp = client.get("/v1/models", headers=AUTH)
        assert resp.status_code == 200


def test_happy_path_returns_openai_body_and_headers() -> None:
    with serving() as client:
        resp = client.post("/v1/chat/completions", json=chat(), headers=AUTH)
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["role"] == "assistant"
        assert resp.headers["x-routeguard-tier"] == "cheap"
        assert resp.headers["x-routeguard-provider"] == "mock_a"
        assert resp.headers["x-routeguard-fallbacks"] == "0"
        assert resp.headers["X-RateLimit-Limit"] == "600"
        assert resp.headers["X-RateLimit-Remaining"] == "599"


def test_unknown_model_is_400() -> None:
    with serving() as client:
        resp = client.post("/v1/chat/completions", json=chat(model="gpt-9"), headers=AUTH)
        assert resp.status_code == 400
        error = error_of(resp)
        assert error["code"] == "unknown_model"
        assert error["type"] == "invalid_request_error"


def test_invalid_json_is_400() -> None:
    with serving() as client:
        resp = client.post(
            "/v1/chat/completions",
            content=b'{"model": "auto", "messages": [',
            headers={**AUTH, "Content-Type": "application/json"},
        )
        assert resp.status_code == 400
        assert error_of(resp)["code"] == "invalid_request"


def test_missing_messages_is_400_and_names_only_the_field() -> None:
    with serving() as client:
        resp = client.post("/v1/chat/completions", json={"model": "auto"}, headers=AUTH)
        assert resp.status_code == 400
        assert error_of(resp)["message"] == "invalid field(s): messages"


def test_validation_error_does_not_echo_body_content() -> None:
    bad = {"model": "auto", "messages": [{"content": "hi", "role": {"v": MARKER}}]}
    with serving() as client:
        resp = client.post("/v1/chat/completions", json=bad, headers=AUTH)
        assert resp.status_code == 400
        assert error_of(resp)["message"] == "invalid field(s): messages.0.role"
        assert MARKER not in resp.text


def test_rate_limit_returns_429_with_retry_after_and_is_logged() -> None:
    store = MemoryLogStore()
    with serving(make_config(rpm=2), store) as client:
        assert client.post("/v1/chat/completions", json=chat(), headers=AUTH).status_code == 200
        assert client.post("/v1/chat/completions", json=chat(), headers=AUTH).status_code == 200
        resp = client.post("/v1/chat/completions", json=chat(), headers=AUTH)
        assert resp.status_code == 429
        assert error_of(resp)["code"] == "rate_limited"
        assert int(resp.headers["Retry-After"]) >= 1
        assert resp.headers["X-RateLimit-Remaining"] == "0"

        stats = client.get("/stats", headers=AUTH).json()
        assert stats["status_counts"]["rate_limited"] == 1
        assert stats["status_counts"]["ok"] == 2


def test_rejections_in_one_window_log_a_single_rate_limited_row() -> None:
    store = MemoryLogStore()
    with serving(make_config(rpm=2), store) as client:
        statuses = [
            client.post("/v1/chat/completions", json=chat(), headers=AUTH) for _ in range(5)
        ]
        assert [r.status_code for r in statuses] == [200, 200, 429, 429, 429]
        for rejected in statuses[2:]:
            assert int(rejected.headers["Retry-After"]) >= 1
        rows = asyncio.run(store.recent(100))
    limited = [row for row in rows if row.status == "rate_limited"]
    assert len(limited) == 1
    assert [row.status for row in rows].count("ok") == 2


def test_fallback_sets_fallback_header() -> None:
    with serving(make_config(failing=frozenset({"mock_a"}))) as client:
        resp = client.post("/v1/chat/completions", json=chat(model="cheap"), headers=AUTH)
        assert resp.status_code == 200
        assert resp.headers["x-routeguard-fallbacks"] == "1"
        assert resp.headers["x-routeguard-provider"] == "mock_b"


def test_all_providers_failing_is_502_upstream_error() -> None:
    config = make_config(failing=frozenset({"mock_a", "mock_b"}))
    with serving(config) as client:
        resp = client.post("/v1/chat/completions", json=chat(model="cheap"), headers=AUTH)
        assert resp.status_code == 502
        error = error_of(resp)
        assert error["type"] == "upstream_error"
        assert error["code"] == "all_providers_failed"


def test_streaming_returns_sse_chunks_ending_with_done() -> None:
    with serving() as client:
        resp = client.post("/v1/chat/completions", json=chat(stream=True), headers=AUTH)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers["cache-control"] == "no-cache"
        assert resp.headers["x-accel-buffering"] == "no"
        lines = [line for line in resp.text.splitlines() if line.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        chunks = [json.loads(line[len("data: ") :]) for line in lines[:-1]]
        assert chunks
        assert all(c["object"] == "chat.completion.chunk" for c in chunks)


def test_temperature_zero_second_call_is_cache_hit() -> None:
    with serving() as client:
        body = chat(temperature=0)
        first = client.post("/v1/chat/completions", json=body, headers=AUTH)
        second = client.post("/v1/chat/completions", json=body, headers=AUTH)
        assert first.headers["x-routeguard-cache"] == "miss"
        assert second.headers["x-routeguard-cache"] == "hit"
        assert second.json()["choices"] == first.json()["choices"]


def test_stats_requires_auth_and_reports_window() -> None:
    with serving() as client:
        client.post("/v1/chat/completions", json=chat(temperature=0), headers=AUTH)
        client.post("/v1/chat/completions", json=chat(temperature=0), headers=AUTH)
        client.post("/v1/chat/completions", json=chat(), headers=AUTH)

        assert client.get("/stats").status_code == 401
        stats = client.get("/stats", headers=AUTH).json()
        assert stats["total_requests"] == 3
        assert stats["window_size"] == 10_000
        assert stats["cache_hit_rate"] == pytest.approx(1 / 3, abs=1e-4)
        assert set(stats["latency_ms"]) == {"cached", "uncached"}
        assert stats["by_provider"] == {"mock_a": 2}
        assert stats["by_tier"] == {"cheap": 3}


def test_health_is_public_and_lists_closed_providers() -> None:
    with serving() as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["skipped_providers"] == []
        assert body["providers"]["mock_a"]["state"] == "closed"
        assert body["providers"]["mock_b"]["state"] == "closed"


def test_health_shows_open_breaker_after_failures() -> None:
    config = make_config(failing=frozenset({"mock_a"}), breaker_threshold=1)
    with serving(config) as client:
        client.post("/v1/chat/completions", json=chat(model="cheap"), headers=AUTH)
        body = client.get("/health").json()
        assert body["providers"]["mock_a"]["state"] == "open"
        assert body["providers"]["mock_b"]["state"] == "closed"
        assert body["status"] == "ok"


def test_health_is_degraded_when_a_whole_tier_is_open() -> None:
    config = make_config(failing=frozenset({"mock_a", "mock_b"}), breaker_threshold=1)
    with serving(config) as client:
        client.post("/v1/chat/completions", json=chat(model="cheap"), headers=AUTH)
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "degraded"


def test_dashboard_and_root_redirect() -> None:
    with serving() as client:
        dash = client.get("/dashboard")
        assert dash.status_code == 200
        assert dash.headers["content-type"].startswith("text/html")
        assert "RouteGuard" in dash.text
        root = client.get("/", follow_redirects=False)
        assert root.status_code in (307, 308)
        assert root.headers["location"] == "/dashboard"


def test_models_lists_routable_names() -> None:
    with serving() as client:
        body = client.get("/v1/models", headers=AUTH).json()
        assert body["object"] == "list"
        assert [m["id"] for m in body["data"]] == ["auto", "cheap", "strong"]
        assert all(m["owned_by"] == "routeguard" for m in body["data"])


def test_empty_gateway_keys_refuse_to_start() -> None:
    app = create_app(
        Settings(gateway_keys={}, config_path="unused"),
        config=make_config(),
        env={},
        clock=FakeClock(start=START),
        log_store=MemoryLogStore(),
    )
    with pytest.raises(RuntimeError, match="ROUTEGUARD_KEYS"), TestClient(app):
        pass


def test_no_prompt_text_reaches_logs(caplog: pytest.LogCaptureFixture) -> None:
    store = MemoryLogStore()
    caplog.set_level(logging.DEBUG)
    with serving(store=store) as client:
        client.post("/v1/chat/completions", json=chat(content=MARKER), headers=AUTH)
        client.post("/v1/chat/completions", json=chat(content=MARKER, stream=True), headers=AUTH)
        client.post(
            "/v1/chat/completions",
            json={"model": "auto", "messages": [{"role": {"v": MARKER}}]},
            headers=AUTH,
        )
        records = asyncio.run(store.recent(100))
    assert len(records) == 3
    assert all(MARKER not in repr(record) for record in records)
    assert MARKER not in caplog.text
