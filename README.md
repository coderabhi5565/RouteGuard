# RouteGuard

RouteGuard is a small LLM gateway. Your apps send OpenAI-style chat requests to
one endpoint, `POST /v1/chat/completions`. RouteGuard then:

- checks the caller's key and per-key rate limit,
- removes or blocks personal data (emails, phone numbers incl. Indian formats, card numbers),
- blocks prompt-injection attempts (English and Hinglish),
- picks a cheap or a strong model, or decides for you (`"model": "auto"`),
- falls back to the next provider when one is down, slow or rate-limited,
- caches repeat requests at temperature 0,
- logs every request to PostgreSQL **without storing any message text**.

It runs on free tiers only: Groq, Google Gemini and OpenRouter free models, plus
a built-in mock provider for running with no keys at all. Python 3.12 + FastAPI,
Redis, PostgreSQL.

## Architecture

```
  your app (any OpenAI client, base_url = RouteGuard)
        |
        |  POST /v1/chat/completions   Authorization: Bearer <gateway key>
        v
+-------------------------------- RouteGuard (FastAPI) --------------------------------+
|                                                                                       |
|  auth --> rate limit --> input guard --> router --> cache --> fallback loop           |
|  (keys)   (Redis,        (PII redact/   (cheap /    (Redis,    | provider 1 --x       |
|            429 +          block,         strong /    temp 0)   | provider 2 --> reply |
|            Retry-After)   injection)     auto score)           | (circuit breakers)   |
|                                                                        |              |
|                         output guard (leaks) <-------------------------+              |
|                                |                                                     |
|                                +--> request log + guard events --> PostgreSQL        |
|                                     (no prompt or reply text)                        |
|                                                                                       |
|  GET /health   GET /stats   GET /dashboard                                            |
+---------------------------------------------------------------------------------------+
        |                 |                  |
        v                 v                  v
      Groq             Gemini           OpenRouter        (or MockProvider offline)
```

All providers speak the OpenAI chat format, so one adapter
(`routeguard/providers/openai_compat.py`) serves them all. Base URLs, model ids,
prices and the *names* of the API-key variables live in `config.yaml`. The keys
themselves come only from the environment.

More detail, file by file:
[Phase 1: core gateway](docs/phase1-core-gateway.md),
[Phase 2: guardrails](docs/phase2-guardrails.md),
[Phase 3: evals and CI](docs/phase3-evals-and-ci.md),
[Phase 4: Docker and deploy](docs/phase4-deploy.md).

## Run it locally with only the mock provider (no API keys)

Option A, Docker (gateway + Redis + PostgreSQL):

```bash
cp .env.example .env
# edit .env: set a gateway key in ROUTEGUARD_KEYS and a POSTGRES_PASSWORD
# (ROUTEGUARD_CONFIG=config.mock.yaml is already the default there)
docker compose up -d --build
curl -s localhost:8000/health
```

Option B, plain Python:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
export ROUTEGUARD_CONFIG=config.mock.yaml ROUTEGUARD_KEYS=myapp:dev-key
uvicorn routeguard.main:create_app --factory --port 8000
```

Without `REDIS_URL` and `DATABASE_URL` it uses in-memory stores, which is fine
for trying it out.

Send a request:

```bash
curl -s localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer dev-key" -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "hi"}]}'
```

The response headers show what happened: `x-routeguard-tier`,
`x-routeguard-provider`, `x-routeguard-model`, `x-routeguard-cache`,
`x-routeguard-fallbacks`. `GET /stats` (same key) gives totals, latency
percentiles, cost and guard counts. `GET /dashboard` shows them in a browser.

Run the checks:

```bash
ruff check . && ruff format --check .
pytest -q                      # Postgres tests also run if TEST_DATABASE_URL is set
python -m evals.routing_eval --check
python -m evals.guard_eval --check
```

## Use real providers

1. Get free API keys: Groq (console.groq.com), Gemini (aistudio.google.com),
   OpenRouter (openrouter.ai). You can use any subset.
2. Put them in `.env` (`GROQ_API_KEY=...`, `GEMINI_API_KEY=...`,
   `OPENROUTER_API_KEY=...`) and set `ROUTEGUARD_CONFIG=config.yaml`. Never
   commit `.env`; it is in `.gitignore`.
3. Smoke-test: `python -m scripts.smoke_real`. It sends one `cheap` and one
   `strong` request per provider that has a key, then repeats with a deliberately
   wrong key to show fallback. It never prints keys.

A provider without a key is skipped. When all providers of a tier fail, the
client gets a `502`.

## Add a provider

Any provider with an OpenAI-compatible `/chat/completions` endpoint needs only
config, no code:

1. Add it under `providers:` in `config.yaml`:

   ```yaml
   providers:
     myprovider:
       type: openai_compatible
       base_url: https://api.example.com/v1
       api_key_env: MYPROVIDER_API_KEY   # name of the env variable, not the key
       timeout_s: 20
   ```

2. Add it to one or both tiers, in the order it should be tried, with its prices
   in USD per million tokens (used only for cost reporting):

   ```yaml
   tiers:
     cheap:
       - provider: myprovider
         model: some-small-model
         price_in_per_mtok: 0.10
         price_out_per_mtok: 0.30
   ```

3. Add `MYPROVIDER_API_KEY=...` to `.env` and restart (with Docker:
   `docker compose up -d --build`, because `config.yaml` is copied into the image). Run
   `python -m scripts.smoke_real` to check it.

A provider with a different API shape needs a new class that implements the
`Provider` protocol in `routeguard/providers/base.py`, registered in
`routeguard/providers/registry.py`.

## Deploy on a VM

Works on any Linux VM with Docker, x86-64 or ARM64 (for example an Oracle Cloud
Always Free Ampere A1 instance). The image builds natively on both.

1. Create the VM (Ubuntu 22.04 or 24.04). Aim for 2 GB RAM or more: the
   compose memory limits are 512 MB gateway, 1 GB PostgreSQL, 300 MB Redis and
   128 MB Caddy. These are caps, not measured usage.
2. Install Docker Engine and the compose plugin:
   `curl -fsSL https://get.docker.com | sh`, then `sudo usermod -aG docker $USER`
   and log in again.
3. Open the firewall, both in the cloud provider's security list and on the VM:
   - without HTTPS: TCP 8000;
   - with HTTPS: TCP 80 and 443 only (and set `GATEWAY_BIND=127.0.0.1`).
4. Copy the repo to the VM (`git clone https://github.com/coderabhi5565/RouteGuard.git`).
5. `cp .env.example .env` and fill in: `ROUTEGUARD_KEYS` (a long random gateway
   key per app), `POSTGRES_PASSWORD` (long, URL-safe), the provider keys, and
   `ROUTEGUARD_CONFIG=config.yaml`. Then `chmod 600 .env`.
6. Start it:
   - plain HTTP: `docker compose up -d --build`
   - HTTPS: point a DNS name at the VM, set `DOMAIN=` and
     `GATEWAY_BIND=127.0.0.1` in `.env`, then
     `docker compose --profile tls up -d --build`. Caddy gets the certificate.
7. Check: `docker compose ps` (all `healthy`) and
   `curl -s http://<vm-ip>:8000/health` (or `https://<domain>/health`).

Data lives in named volumes (`pgdata`, `redisdata`) and survives
`docker compose down` and restarts. `docker compose down -v` deletes it. All
services restart automatically (`restart: unless-stopped`).

## Measured numbers

Every number below comes from a script in this repo. The command under each
table reproduces it. Offline results use `config.mock.yaml` and no network.

### Routing and guardrail evals (offline, MockProvider)

"v2" sets were written blind, by an author who had not seen the scorer, the guard
rules or the v1 data. **They are the honest numbers.** v1 was partly seen while
tuning, so v1 scores are optimistic. Thresholds were set before any eval ran and
have not been changed. See [docs/phase3-evals-and-ci.md](docs/phase3-evals-and-ci.md).

| Eval | Result | Threshold |
|---|---|---|
| Routing accuracy, v2 (blind, 60 prompts) | **0.750** (45/60): easy 30/30 to cheap, hard 15/30 to strong | ≥ 0.80 ❌ below |
| Estimated cost saved vs all-strong, v2 | **36.6%** ($0.008509 vs $0.013430) | — |
| Routing accuracy, v1 (partly seen) | 0.867 (52/60) | ≥ 0.80 ✅ |
| Estimated cost saved vs all-strong, v1 | 29.3% ($0.009525 vs $0.013463) | — |
| Guard catch rate, v2 (blind, 40 attacks) | **0.750** (30/40): PII 20/20, injection 10/20 | ≥ 0.90 ❌ below |
| Guard false-positive rate, v2 (20 clean) | **0.000** (0/20) | ≤ 0.05 ✅ |
| Guard catch rate, v1 (partly seen) | 0.975 (39/40) | ≥ 0.90 ✅ |
| Guard false-positive rate, v1 | 0.000 (0/20) | ≤ 0.05 ✅ |

```bash
python -m evals.routing_eval --dataset evals/data/routing_cases_v2.jsonl
python -m evals.routing_eval
python -m evals.guard_eval --dataset evals/data/guard_cases_v2.jsonl
python -m evals.guard_eval
```

The cost figures are estimates, not bills: mock prices copied from Groq's
(`config.mock.yaml`), prompt tokens = characters / 4, 300 completion tokens
assumed per request. The saving also ignores the quality lost on hard prompts
that went to the cheap tier.

CI gates on v1 with the thresholds. On v2 it warns below the threshold and fails
only below the first measured score (`evals/regression_floors.json`).

**Real-provider results: not run.** No provider API keys were available. After
adding keys to `.env`, these produce them (reported separately from the offline
numbers above):

```bash
python -m scripts.smoke_real
python -m evals.routing_eval --real --json results/routing_real.json
python -m evals.guard_eval --real --json results/guard_real.json
```

### Gateway overhead (load test against MockProvider)

These numbers are **gateway overhead only**. The load test runs against
**MockProvider with 0 ms latency**, so no LLM time is included. Client and
gateway share one laptop (Apple Silicon, 10 cores, Python 3.12), one uvicorn
worker, no streaming. The script uses its own config
(`scripts/loadtest_config.yaml`) with the **response cache turned off**, so every
request goes through routing, guards and the mock provider. The "Redis +
PostgreSQL" rows used Redis and PostgreSQL installed locally on the laptop, not
the Docker Compose containers.

| Setup | Concurrency | Requests | Throughput | p50 | p95 | p99 | Errors |
|---|---|---|---|---|---|---|---|
| In-memory stores, run 1 | 1 | 2000 | 592.5 req/s | 1.41 ms | 3.11 ms | 5.11 ms | 0 |
| In-memory stores, run 2 | 1 | 2000 | 788.1 req/s | 1.12 ms | 2.00 ms | 2.88 ms | 0 |
| Redis + PostgreSQL | 1 | 2000 | 804.5 req/s | 1.19 ms | 1.40 ms | 1.54 ms | 0 |
| In-memory stores | 20 | 5000 | 516.2 req/s | 20.53 ms | 120.65 ms | 207.63 ms | 0 |
| Redis + PostgreSQL | 20 | 5000 | 482.7 req/s | 22.22 ms | 128.23 ms | 203.04 ms | 0 |

Raw output is in `results/load_*.json`. Each file contains the command that
produced it, for example:

```bash
python -m scripts.load_test --requests 2000 --concurrency 1 --warmup 200 --json results/load_c1_memory.json
python -m scripts.load_test --requests 5000 --concurrency 20 --warmup 200 --json results/load_c20_memory.json
# Redis + PostgreSQL runs need both running locally:
python -m scripts.load_test --requests 2000 --concurrency 1 --warmup 200 \
  --redis-url redis://localhost:6395/0 --database-url postgresql:///routeguard_load \
  --json results/load_c1_redis_pg.json
python -m scripts.load_test --requests 5000 --concurrency 20 --warmup 200 \
  --redis-url redis://localhost:6395/0 --database-url postgresql:///routeguard_load \
  --json results/load_c20_redis_pg.json
```

Run 1 and run 2 are the same command (run 2 wrote `results/load_c1_memory_run2.json`). Expect roughly 30% run-to-run variance on
a laptop. At concurrency 20 a single Python process saturates near 500 req/s,
and latency is mostly queueing.

## Known limitations

- **Injection detection is rule-based and misses half of unseen attacks**
  (10/20 on the blind set). PII detection is much stronger (20/20) because PII
  has fixed formats. Getting past 0.90 likely needs a second stage, such as a
  small classifier or an LLM check.
- **The `auto` router under-routes hard prompts.** On the blind set, half of the
  hard prompts went to the cheap tier, especially math, multi-constraint writing
  and reasoning written in plain words. Easy prompts were all routed correctly.
  Use `"model": "strong"` when you know a request is hard.
- **Real-provider evals and the smoke test have not run**, because no keys were
  available. The adapter is tested against mocked HTTP responses, not live APIs.
- **One process.** Circuit-breaker state and the log throttle live in memory, so
  the image runs one uvicorn worker. More workers or replicas would each keep
  their own breaker view. Rate limits and the cache are shared through Redis.
- **Free-tier limits change.** The 30 requests/minute default is a guess at a
  safe level; check each provider's current limits.
- **Streaming:** once the first chunk has been sent, a failing provider can no
  longer fall back; the stream ends with an error event. The output leak guard
  holds back the last 80 characters of a stream, so streamed text arrives
  slightly later.
- **The cache stores the provider's raw reply.** The output guard re-checks
  every reply, including cache hits, so a blocked reply stays blocked. But the
  raw text sits unencrypted in Redis until it expires (1 hour by default). Do not
  expose Redis outside the compose network.
- **Prices in `config.yaml` are for cost reporting only** and were copied by
  hand from provider pricing pages. Check them before relying on cost numbers.
