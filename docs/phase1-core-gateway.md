# Phase 1: core gateway

RouteGuard is one HTTP endpoint, `POST /v1/chat/completions`, that looks like
OpenAI's API. Your apps point their OpenAI client at RouteGuard by changing only
the base URL. RouteGuard then chooses a model tier, picks a provider, falls back
to another provider when one fails, caches safe repeats, and logs every request
without storing any message text.

## How a request flows

1. **Auth** checks the `Authorization: Bearer <key>` header against the keys in
   `ROUTEGUARD_KEYS` and finds which client (app) is calling.
2. **Rate limit** counts the client's requests in the current minute. Over the
   limit gives a `429` with a `Retry-After` header.
3. **Routing**: the `model` field picks the tier. `cheap` and `strong` force a
   tier. `auto` scores how complex the prompt looks and picks a tier from the score.
4. **Cache**: if `temperature` is exactly 0, an identical earlier request is
   answered from Redis without calling any provider.
5. **Fallback**: each tier has an ordered provider list. A timeout, 429, 5xx, or
   an empty/broken answer moves on to the next provider. Any other 4xx error stops
   here, because the request itself is wrong and another provider would reject it too.
   Exception: if a provider answers 401, 403, 404 or 408, the problem is the gateway's
   own provider key, access or model id, not the client's request. That counts as a
   provider failure: the next provider is tried, the breaker counts it, and a warning
   is logged so you can fix the config. (Decided with the project owner, 2026-12-10.)
6. **Circuit breaker**: a provider that failed N times in a row is skipped for a
   cooldown period. After the cooldown, exactly one "probe" request is let through
   to test whether the provider has recovered.
7. **Logging**: one row per request goes to PostgreSQL: who, which tier and
   provider, latency, tokens, cost and status. It never stores prompt or reply text.

## Files and why they exist

### Shared basics
| File | What it does | Why |
|---|---|---|
| `routeguard/config.py` | Reads `config.yaml` (providers, tiers, prices, limits) and environment variables (keys, URLs). | Keeps every URL, model name and price out of code, and every secret out of files. |
| `routeguard/schemas.py` | The shape of an OpenAI chat request. Unknown fields are kept. | New OpenAI parameters still reach the provider without code changes. |
| `routeguard/clock.py` | A `Clock` with a real version and a fake one for tests. | Rate limits, cache expiry and breaker cooldowns can be tested instantly, without `sleep`. |
| `config.yaml` | Real providers: Groq, Gemini, OpenRouter (Cerebras commented out). | Production settings. Every value came from the provider docs (checked 2026-12-10). |
| `config.mock.yaml` | The same structure, using only mock providers. | Runs the whole gateway with no API keys. |
| `.env.example` | The list of environment variables to set. | A template; your real `.env` is never committed. |

### Providers
| File | What it does | Why |
|---|---|---|
| `routeguard/providers/base.py` | The provider interface and its error types (timeout, rate limited, server error, client error, invalid response). | The gateway decides "fall back or stop" from the error type alone. |
| `routeguard/providers/openai_compat.py` | One adapter for any OpenAI-compatible API, both normal and streaming. | Groq, Gemini, OpenRouter and Cerebras all speak this format, so one class serves them all. Error messages never include the upstream body, which may echo the prompt. |
| `routeguard/providers/mock.py` | A fake provider with configurable delay, failure rate and failure type. | Tests and local runs need no keys, and failures can be produced on demand. |
| `routeguard/providers/registry.py` | Builds providers from config and skips any whose API key env var is empty. | You can enable just the providers you have keys for. |
| `routeguard/validation.py` | Checks that an answer has real content. | An empty or broken answer counts as a failure and triggers fallback. |

### Decisions
| File | What it does | Why |
|---|---|---|
| `routeguard/scorer.py` | `score_complexity(text)`: a number from 0 to 1 built from length, code blocks and reasoning words ("prove", "debug", "step by step"...). | Small and pure, so it is easy to test and to tune with the Phase 3 eval. |
| `routeguard/router.py` | Turns `auto` / `cheap` / `strong` into a tier. | Keeps the naming rules apart from the scoring maths. |
| `routeguard/breaker.py` | Per-provider circuit breaker (closed, open, half-open with one probe). | Stops sending traffic to a provider that is down, then retries it carefully. |
| `routeguard/ratelimit.py` | Requests-per-minute limit per client, in Redis or in memory. | Redis shares counts across restarts. If Redis is down, requests are allowed rather than blocked. |
| `routeguard/cache.py` | Exact-match cache, only for `temperature: 0`. The key is the whole request except `stream`, `stream_options` and `user`. | Only deterministic requests are safe to repeat. Any field that reaches the provider (even ones RouteGuard does not know, like `reasoning_effort`) changes the key. |

### The core
| File | What it does | Why |
|---|---|---|
| `routeguard/gateway.py` | Runs the steps above: route, cache, try providers in order, update breakers, compute cost, log. | One place holds the whole request story. |
| `routeguard/gateway_stream.py` | Streaming: waits for the first real content chunk, then relays the rest as server-sent events. | Fallback is possible until the first content arrives. After that the client has already received data, so a failure ends the stream with an error event. |

### Storage and stats
| File | What it does | Why |
|---|---|---|
| `routeguard/storage/models.py` | The log row (`RequestLog`) and the cost formula. | It has no field for message text, so prompts cannot be logged by accident. |
| `routeguard/storage/postgres.py` | Writes and reads log rows in PostgreSQL (creates the table itself). | A database write error is logged as a warning and never fails the user's request. |
| `routeguard/storage/log_store.py` | The storage interface plus an in-memory version. | Tests and local runs work without PostgreSQL. |
| `routeguard/stats.py` | Computes error rate, cache hit rate, fallback rate, p50/p95 latency (cached and uncached separately), cost per request, and counts by provider and tier. | Plain Python over recent rows, so it is easy to test with hand-made data. |

### HTTP layer
| File | What it does | Why |
|---|---|---|
| `routeguard/auth.py` | Reads the Bearer key and compares it to every known key in constant time. | Timing does not reveal which part of a key was right. |
| `routeguard/errors.py` | Returns errors in OpenAI's `{"error": {...}}` format. | OpenAI client libraries can read them. |
| `routeguard/main.py` | Builds the app: config, providers, Redis or memory, Postgres or memory. | Run with `uvicorn routeguard.main:create_app --factory`. Importing it has no side effects. |
| `routeguard/api/chat.py` | `POST /v1/chat/completions` and `GET /v1/models`. | The OpenAI-compatible surface. |
| `routeguard/api/stats.py` | `GET /stats` (needs a gateway key). | Numbers for the dashboard. |
| `routeguard/api/throttle.py` | Writes at most one "rate limited" log row per client per minute. | A client hammering past its limit cannot flood the database. |
| `routeguard/api/health.py` | `GET /health` (public): each provider's breaker state. | Used by Docker health checks and for a quick look. |
| `routeguard/api/dashboard.py`, `routeguard/static/dashboard.html` | A one-page dashboard that reads `/stats` every 5 seconds. | You type your gateway key into the page. It is kept in the browser tab only. |

## Response headers

Every successful answer includes:
`x-routeguard-tier`, `x-routeguard-provider`, `x-routeguard-model`,
`x-routeguard-cache` (`hit` / `miss` / `bypass`), `x-routeguard-fallbacks`,
`x-routeguard-score` (only for `auto`), and `X-RateLimit-Limit` / `X-RateLimit-Remaining`.

## What the stats mean

- `error_rate`: requests that failed because of the gateway or its providers, divided by all requests.
- `client_error_rate`: bad requests (400) and rate-limited requests (429), divided by all requests.
- `cache_hit_rate`: cache hits divided by successful non-streaming requests (streams are never cached).
- `fallback_rate`: successful uncached requests that needed at least one fallback.
- Latency is split into `cached` and `uncached`, each with p50 and p95 (nearest-rank).

## Known limits

- Circuit breakers live in process memory. Run one gateway process (the plan is
  one small VM), or breakers in different processes will not share state.
- Streaming answers are never cached.
- `/stats` covers the most recent `stats.window` requests (default 10,000).
  `total_requests` is all-time.
- If a client disconnects before a stream sends its first byte, that request may
  not get a log row.
- Streaming token counts come from the provider only if the client asks for them
  (`stream_options: {"include_usage": true}`). Otherwise they are estimated as
  characters / 4. RouteGuard does not add that option itself, because it adds an
  extra final chunk with no `choices`, which breaks some client code.
- `status_counts` shows at most one `rate_limited` row per client per minute (see throttle above).
- A slow request that finishes while the breaker's single probe is in flight
  is treated as the probe result.
