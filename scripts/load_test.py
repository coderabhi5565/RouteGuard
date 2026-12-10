"""Gateway-overhead load test for RouteGuard.

Run from the project root:
    .venv/bin/python -m scripts.load_test [--requests 5000] [--concurrency 50] [--warmup 200]
        [--port 8090] [--redis-url URL] [--database-url URL] [--stream-ratio 0.0] [--json OUT]

Starts the gateway as a subprocess with MockProvider at 0 ms latency (scripts/loadtest_config.yaml),
drives POST /v1/chat/completions with concurrent workers, and reports latency percentiles,
throughput and errors. It measures RouteGuard's own overhead. It does not measure model latency.
"""

import argparse
import asyncio
import contextlib
import json
import math
import os
import platform
import secrets
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = "scripts/loadtest_config.yaml"
CHAT_PATH = "/v1/chat/completions"
HEALTH_TIMEOUT_S = 20.0
STOP_TIMEOUT_S = 5.0
REQUEST_TIMEOUT_S = 30.0
NOTE = (
    "NOTE: measures RouteGuard gateway overhead with MockProvider (0 ms simulated model latency). "
    "It does not measure LLM/model latency. Client and server share this machine's CPU."
)
SYSTEM_PROMPT = "You are a concise assistant. Answer in plain language."
# Plain text: no contact details or card-like digit runs, no injection phrases.
USER_PROMPT = (
    "I am comparing two ways to spend a free weekend: a short hike to a lake, or a visit to a "
    "museum in the city. Give me three quick points to weigh for each option, please."
)


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile: the value at rank ceil(pct / 100 * N) of the sorted values."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    if not 0 < pct <= 100:
        raise ValueError("pct must be in (0, 100]")
    ordered = sorted(values)
    # round() guards against float noise such as 99.9 * 1000 / 100 = 999.0000000000001.
    rank = max(1, math.ceil(round(pct * len(ordered) / 100, 9)))
    return float(ordered[rank - 1])


def summarize(latencies_ms: Sequence[float], errors: int, duration_s: float) -> dict[str, Any]:
    """Turn raw results into metrics. latencies_ms covers successful requests only.

    Latency fields are None when no request succeeded.
    """
    successes = len(latencies_ms)
    total = successes + errors
    if latencies_ms:
        latency: dict[str, float | None] = {
            "p50": percentile(latencies_ms, 50),
            "p95": percentile(latencies_ms, 95),
            "p99": percentile(latencies_ms, 99),
            "max": float(max(latencies_ms)),
        }
    else:
        latency = {"p50": None, "p95": None, "p99": None, "max": None}
    return {
        "requests": total,
        "successes": successes,
        "errors": errors,
        "error_rate": errors / total if total else 0.0,
        "duration_s": duration_s,
        "throughput_rps": total / duration_s if duration_s > 0 else 0.0,
        "latency_ms": latency,
    }


def _is_stream(index: int, ratio: float) -> bool:
    """Spread streamed requests evenly: exactly floor(N * ratio) of the first N are streamed."""
    return int((index + 1) * ratio) > int(index * ratio)


def _chat_body(stream: bool) -> dict[str, Any]:
    return {
        "model": "auto",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT},
        ],
        "temperature": 0.7,
        "stream": stream,
    }


async def _send(client: httpx.AsyncClient, stream: bool) -> str | None:
    """Send one chat request. Returns None on success, or a short error label."""
    body = _chat_body(stream)
    try:
        if stream:
            async with client.stream("POST", CHAT_PATH, json=body) as resp:
                if not 200 <= resp.status_code < 300:
                    await resp.aread()
                    return f"HTTP {resp.status_code}"
                async for _ in resp.aiter_bytes():
                    pass
                return None
        resp = await client.post(CHAT_PATH, json=body)
        if 200 <= resp.status_code < 300:
            return None
        return f"HTTP {resp.status_code}"
    except Exception as exc:  # every failure counts as an error, labelled by type
        return type(exc).__name__


async def _run_phase(
    base_url: str, token: str, total: int, concurrency: int, stream_ratio: float
) -> tuple[list[float], Counter[str], float]:
    """Send `total` requests with `concurrency` workers pulling from one shared counter."""
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    headers = {"Authorization": f"Bearer {token}"}
    latencies: list[float] = []
    errors: Counter[str] = Counter()
    next_index = 0

    async with httpx.AsyncClient(
        base_url=base_url, headers=headers, limits=limits, timeout=REQUEST_TIMEOUT_S
    ) as client:

        async def worker() -> None:
            nonlocal next_index
            while True:
                # No await between the check and the increment, so workers cannot double-claim.
                index = next_index
                if index >= total:
                    return
                next_index += 1
                started = time.perf_counter()
                label = await _send(client, _is_stream(index, stream_ratio))
                elapsed_ms = (time.perf_counter() - started) * 1000
                if label is None:
                    latencies.append(elapsed_ms)
                else:
                    errors[label] += 1

        started_all = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        duration = time.perf_counter() - started_all
    return latencies, errors, duration


def _check_port_free(port: int) -> None:
    """Fail early if something already listens on the port, since /health would hit that server."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            pass
    except OSError:
        return
    raise SystemExit(f"port {port} is already in use; choose another with --port")


def _tail(log: Any) -> str:
    log.seek(0)
    return log.read()[-2000:].decode("utf-8", errors="replace")


@contextlib.contextmanager
def gateway_server(
    port: int, token: str, redis_url: str | None, database_url: str | None
) -> Iterator[str]:
    """Run the gateway in a subprocess, wait for /health, and always stop it on exit."""
    _check_port_free(port)
    # Drop inherited backend URLs so the run uses only the backends it reports.
    env = {k: v for k, v in os.environ.items() if k not in ("REDIS_URL", "DATABASE_URL")}
    env.update(
        ROUTEGUARD_KEYS=f"load:{token}",
        ROUTEGUARD_CONFIG=CONFIG_PATH,
        LOG_LEVEL="WARNING",
    )
    if redis_url:
        env["REDIS_URL"] = redis_url
    if database_url:
        env["DATABASE_URL"] = database_url
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "routeguard.main:create_app",
        "--factory",
        "--port",
        str(port),
        "--log-level",
        "warning",
        "--no-access-log",
    ]
    base_url = f"http://127.0.0.1:{port}"
    # A file, not a pipe: an unread pipe could fill up and block the server.
    log = tempfile.TemporaryFile()  # noqa: SIM115 - closed in the finally block below
    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + HEALTH_TIMEOUT_S
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"gateway exited early (code {proc.returncode}):\n{_tail(log)}")
            with contextlib.suppress(httpx.HTTPError):
                if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                    break
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"gateway did not return 200 from /health within {HEALTH_TIMEOUT_S:.0f} s:\n"
                    f"{_tail(log)}"
                )
            time.sleep(0.1)
        yield base_url
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log.close()


def _fmt_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f} ms"


def format_report(summary: dict[str, Any], run: dict[str, Any], reproduce: str) -> str:
    lat = summary["latency_ms"]
    lines = [
        NOTE,
        "RouteGuard load test",
        f"  requests:       {summary['requests']} (successful {summary['successes']})",
        f"  concurrency:    {run['concurrency']}",
        f"  warmup:         {run['warmup']} requests (not measured)",
        f"  stream ratio:   {run['stream_ratio']}",
        f"  duration:       {summary['duration_s']:.3f} s",
        f"  throughput:     {summary['throughput_rps']:.1f} req/s",
        "  latency (successful requests):",
        f"    p50:          {_fmt_ms(lat['p50'])}",
        f"    p95:          {_fmt_ms(lat['p95'])}",
        f"    p99:          {_fmt_ms(lat['p99'])}",
        f"    max:          {_fmt_ms(lat['max'])}",
        f"  errors:         {summary['errors']} ({summary['error_rate'] * 100:.2f}%)",
    ]
    if summary["errors"]:
        kinds = ", ".join(f"{k}={v}" for k, v in sorted(run["error_kinds"].items()))
        lines.append(f"  error kinds:    {kinds}")
    lines += [
        f"  backends:       {run['backends']}",
        f"  python:         {run['python']}",
        f"  platform:       {run['platform']}",
        f"  cpu count:      {run['cpu_count']}",
        NOTE,
        reproduce,
    ]
    return "\n".join(lines)


def _mask_url(url: str) -> str:
    """Hide the password in a connection URL so it is not printed."""
    parts = urlsplit(url)
    if parts.password is None:
        return url
    host = parts.hostname or ""
    if parts.port:
        host += f":{parts.port}"
    return urlunsplit((parts.scheme, f"{parts.username}:***@{host}", parts.path, parts.query, ""))


def _reproduce_line(argv: Sequence[str]) -> str:
    masked: list[str] = []
    mask_next = False
    for token in argv:
        if mask_next:
            masked.append(_mask_url(token))
            mask_next = False
        elif token in ("--redis-url", "--database-url"):
            masked.append(token)
            mask_next = True
        elif token.startswith(("--redis-url=", "--database-url=")):
            flag, _, value = token.partition("=")
            masked.append(f"{flag}={_mask_url(value)}")
        else:
            masked.append(token)
    args = shlex.join(masked)
    return f"Reproduce: .venv/bin/python -m scripts.load_test {args}".rstrip()


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=NOTE)
    parser.add_argument("--requests", type=int, default=5000, help="measured requests")
    parser.add_argument("--concurrency", type=int, default=50, help="concurrent workers")
    parser.add_argument("--warmup", type=int, default=200, help="unmeasured warmup requests")
    parser.add_argument("--port", type=int, default=8090, help="gateway port on 127.0.0.1")
    parser.add_argument("--redis-url", default=None, help="use Redis for rate limits")
    parser.add_argument("--database-url", default=None, help="use Postgres for request logs")
    parser.add_argument(
        "--stream-ratio", type=float, default=0.0, help="fraction of requests with stream=true"
    )
    parser.add_argument("--json", metavar="OUT", default=None, help="also write metrics as JSON")
    args = parser.parse_args(argv)
    if args.requests < 1:
        parser.error("--requests must be at least 1")
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.warmup < 0:
        parser.error("--warmup must be 0 or more")
    if not 0.0 <= args.stream_ratio <= 1.0:
        parser.error("--stream-ratio must be between 0 and 1")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = _parse_args(raw_argv)
    token = secrets.token_urlsafe(24)
    backends = {
        "rate_limit": "redis" if args.redis_url else "in-memory (per process)",
        "cache": "disabled in config",
        "logs": "postgres" if args.database_url else "in-memory",
    }
    backends_label = (
        f"rate limit={backends['rate_limit']}, cache={backends['cache']}, logs={backends['logs']}"
    )
    print(NOTE, flush=True)
    print("starting gateway subprocess ...", flush=True)
    with gateway_server(args.port, token, args.redis_url, args.database_url) as base_url:
        if args.warmup:
            w_lat, w_err, _ = asyncio.run(
                _run_phase(base_url, token, args.warmup, args.concurrency, args.stream_ratio)
            )
            print(
                f"warmup done: {len(w_lat) + sum(w_err.values())} requests, "
                f"{sum(w_err.values())} errors (not measured)",
                flush=True,
            )
        latencies, errors, duration = asyncio.run(
            _run_phase(base_url, token, args.requests, args.concurrency, args.stream_ratio)
        )

    summary = summarize(latencies, sum(errors.values()), duration)
    run = {
        "concurrency": args.concurrency,
        "warmup": args.warmup,
        "stream_ratio": args.stream_ratio,
        "backends": backends_label,
        "error_kinds": dict(errors),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }
    reproduce = _reproduce_line(raw_argv)
    print(format_report(summary, run, reproduce), flush=True)
    if args.json:
        payload = {
            "note": NOTE,
            "summary": summary,
            "run": {**run, "backends": backends},
            "reproduce": reproduce,
        }
        Path(args.json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
