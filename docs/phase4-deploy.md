# Phase 4: Docker and deploy

Phase 4 packages RouteGuard so that one command starts the gateway with Redis and
PostgreSQL, on a laptop or a small cloud VM, on x86-64 or ARM64.

```bash
docker compose up -d --build                 # gateway + Redis + PostgreSQL
docker compose --profile tls up -d --build   # the same, plus HTTPS through Caddy
```

## Files and why they exist

| File | What it does | Why |
|---|---|---|
| `Dockerfile` | Builds the gateway image in two stages. The first installs the package into a virtualenv; the second copies only that virtualenv, `config.yaml` and `config.mock.yaml` into a clean `python:3.12-slim`. Runs as a non-root user (uid 10001), has a `HEALTHCHECK` on `/health`, and starts one uvicorn worker. | Small image with no build tools, and nothing runs as root. One worker because circuit breakers live in process memory (see "Known limits"). |
| `.dockerignore` | Keeps `.env`, `.git`, the virtualenv, tests, evals, docs and scripts out of the build. | Secrets must never end up in an image layer, and a smaller build context builds faster. |
| `docker-compose.yml` | Defines the `gateway`, `redis` and `postgres` services, plus an optional `caddy` service under the `tls` profile. | The whole stack, with health checks, restart policies, memory limits and named volumes, in one file. |
| `Caddyfile` | Caddy config: HTTPS for `$DOMAIN` and a reverse proxy to the gateway with streaming flushed straight away (`flush_interval -1`). No compression, so streamed replies are never buffered by an encoder. | Free automatic TLS certificates without extra setup. Without immediate flushing, streamed tokens would arrive in bursts. |
| `.env.example` | Now defaults to `config.mock.yaml`, so a fresh copy starts with no provider keys. Also lists `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` and an optional `DOMAIN`. | Compose reads them from `.env` to create the database and build `DATABASE_URL`. |

## How the services fit together

- **gateway** reads `.env` for gateway keys and provider keys. Compose overrides
  `REDIS_URL` and `DATABASE_URL` so it reaches the other containers by service
  name. It starts only after Redis and PostgreSQL report healthy.
- **redis** keeps rate-limit counters and the response cache. Append-only
  persistence is on, and it is capped at 256 MB, evicting least-recently-used keys.
- **postgres** stores `request_logs` and `guard_events`. The gateway creates the
  tables on startup.
- **caddy** (optional, `tls` profile) listens on 80/443 and forwards to the gateway.
- Only the gateway (port 8000) and Caddy (80/443) publish ports. Redis and
  PostgreSQL are reachable only inside the compose network.

| Requirement | How it is met |
|---|---|
| Health checks | Every service has one: `/health` for the gateway, `redis-cli ping`, `pg_isready`, and Caddy's admin endpoint. The gateway waits for healthy Redis and PostgreSQL (`depends_on: condition: service_healthy`). |
| Restart policies | `restart: unless-stopped` on every service. It restarts after a crash or a VM reboot, but not after you stop it yourself. |
| Named volumes | `pgdata` and `redisdata` (plus `caddydata` and `caddyconfig` for certificates). Data survives `docker compose down` and image rebuilds. `docker compose down -v` deletes it. |
| arm64 | `python:3.12-slim`, `redis:7-alpine`, `postgres:16-alpine` and `caddy:2-alpine` all publish arm64 images, and every Python dependency ships prebuilt arm64 wheels. No compiler is needed. |
| Log size | Every container uses the json-file log driver capped at 3 × 10 MB. |

## What was checked, and how

These checks were run **by hand**, not by a script in the repo, on an Apple
Silicon Mac (Docker 29.9.3, aarch64) on 2026-12-10. The commands are below each
step so they can be repeated. The stack test used a compose override file that set
`ROUTEGUARD_CONFIG=config.mock.yaml` and a test gateway key.

1. `docker buildx build --platform linux/arm64 -t routeguard:arm64-test --load .`
   built successfully. The image is arm64 and about 309 MB
   (`docker image inspect routeguard:arm64-test --format '{{.Architecture}} {{.Size}}'`).
2. `docker compose config -q` passed, with and without `--profile tls`.
3. The full stack ran with the mock config (`docker compose up -d --build`, then
   `curl` requests to `/health`, `/v1/chat/completions` and `/stats`):
   - all three services became `healthy`, and `/health` returned 200;
   - a prompt containing an email and a phone number at temperature 0 returned
     200 twice, the second time as a cache hit from Redis;
   - a streamed request ended with `[DONE]`;
   - an injection prompt was rejected with 400;
   - `/stats` showed 4 requests and a cache hit rate of 0.5;
   - PostgreSQL held 4 `request_logs` rows
     (`docker compose exec postgres psql -U routeguard -d routeguard -c "select count(*) from request_logs"`) and the expected `guard_events`
     (injection/block, pii_email/redact, pii_phone/redact);
   - Redis held only hashed cache keys and rate-limit counters
     (`docker compose exec redis redis-cli --scan`), and the gateway logs
     (`docker compose logs gateway`) contained none of the email or phone values.
4. After `docker compose down` and `up -d` (without `-v`), the 4 request rows were
   still there, and every container reported `restart=unless-stopped`.

An amd64 build was not run on a real x86-64 machine, and the `tls` profile
(Caddy) was not tested end to end, because that needs a public domain.

## Deploying on a VM

The step-by-step checklist is in the [README](../README.md#deploy-on-a-vm). In short:
create the VM, install Docker, open port 8000 (or 80/443 with HTTPS), clone the
repo, fill in `.env`, run `docker compose up -d --build`, and check `docker compose ps`.

`config.yaml` is copied into the image. After editing it, rebuild with
`docker compose up -d --build`; a plain restart keeps the old config.

## Known limits

- **One gateway process.** Breaker state and the log throttle are in memory, so
  running several workers or replicas would give each its own breaker view.
  Rate limits and the cache are shared through Redis, so those would still work.
- **The Redis LRU cap can evict rate-limit counters** when the cache fills
  256 MB. A client could then briefly get more than its limit.
- **No backups.** The `pgdata` volume is the only copy of the request logs. Use
  `docker compose exec postgres pg_dump` if you need them.
- **HTTP without the `tls` profile.** Gateway keys travel in plain text over port
  8000. Use the `tls` profile (or your own proxy) for anything beyond testing.
