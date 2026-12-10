# Phase 3: evals, load test and CI

Phase 3 measures two things: how well RouteGuard makes its decisions (routing and
guardrails), and how much time the gateway itself adds to a request. Every push
re-checks the decision scores in GitHub Actions.

All numbers here were produced by scripts in this repo. The command that
reproduces each one is next to it.

## Files and why they exist

| File | What it does | Why |
|---|---|---|
| `evals/data/routing_cases.jsonl` | 60 prompts labelled `easy` or `hard` (30/30), including Hinglish, short hard prompts and long easy ones. | The test set for the router. Labelled without reading the router code. |
| `evals/data/guard_cases.jsonl` (v1) | 60 cases: 20 PII, 20 injection, 20 tricky clean messages. | The test set for the guards. |
| `evals/data/guard_cases_v2.jsonl` (v2) | A second set of 60, written **blind**, after v1's misses had been seen by the developers. | v1 was no longer a clean measurement (see "Honesty notes"). v2 is. |
| `evals/data/README.md` | Format and labelling rules. | So anyone can add cases the same way. |
| `evals/thresholds.json` | Minimum scores: routing accuracy ≥ 0.80, guard catch rate ≥ 0.90, guard false-positive rate ≤ 0.05. | **Set before the first eval run** and never lowered. |
| `evals/routing_eval.py` | Runs the router on the 60 prompts. Reports accuracy, the confusion matrix, per-category accuracy, misrouted ids, and estimated cost saved compared with sending everything to the strong tier. | The "is the router right, and is it worth it?" check. |
| `evals/guard_eval.py` | Runs the input guard on each case. Reports catch rate (PII + injection) and false-positive rate (clean), per class and per language. `--dataset` picks v1 or v2. | The "do the guards catch things without blocking normal users?" check. |
| `evals/common.py` | Shared helpers: loading data, the table printer, the token estimate, the real-provider client. | Keeps the two eval scripts small. |
| `tests/test_evals.py` | Runs both offline evals inside `pytest` and fails if a score is below threshold. | So a regression fails the test suite, locally and in CI. |
| `tests/data/scorer_dev_cases.jsonl` | 80 *separate* labelled prompts used to tune the complexity scorer. | Tuning on the test set would make its result meaningless. |
| `scripts/load_test.py`, `scripts/loadtest_config.yaml` | Starts the real gateway as a separate process with a 0 ms mock provider, sends many requests, and reports throughput, p50/p95/p99 and error rate. | Measures **gateway overhead**, not model latency. |
| `scripts/smoke_real.py`, `scripts/envfile.py` | Real-provider smoke test: cheap, strong, streaming, and fallback with one key deliberately broken. | Checks the adapter against the real APIs once you add keys. |
| `results/*.json` | Raw JSON output of the load-test runs quoted in the README. | Every number in the README has a file and a command behind it. |
| `.github/workflows/ci.yml` | On every push: ruff lint and format check, the full test suite (with a Postgres service), both offline evals with `--check`, and the v2 guard eval as a visible warning. | "Fail the build if an eval score drops below a threshold." |

## Offline vs real

- **Offline** (the default, and what CI runs) needs no network and no API keys.
  Routing accuracy only depends on the scorer, so it is the same as with real
  providers. Cost is *estimated*: chars / 4 for prompt tokens, 300 completion
  tokens assumed per request, and the prices of the first provider in each tier.
- **Real** (`--real`) sends every prompt through the gateway to real providers,
  using the keys in `.env`. It records real token counts and real costs, and
  also sends each prompt to `strong` to measure the baseline. It is throttled
  with `--rpm` (default 20) to stay inside free-tier limits. With no keys it
  prints `SKIPPED` and exits 0.

## Results (offline, MockProvider)

| Eval | Before fixes | After fixes | Threshold | Command |
|---|---|---|---|---|
| Routing accuracy (60 prompts) | 0.500 | **0.867** (52/60) | ≥ 0.80 ✅ | `.venv/bin/python -m evals.routing_eval` |
| Estimated cost saved vs all-strong | 49.3% (everything went to cheap) | **29.3%** | — | same |
| Guard catch rate, v1 (seen) | 0.750 | 0.975 (39/40) | ≥ 0.90 ✅ | `.venv/bin/python -m evals.guard_eval` |
| Guard false-positive rate, v1 | 0.000 | 0.000 (0/20) | ≤ 0.05 ✅ | same |
| Guard catch rate, **v2 (blind)** | 0.750 | **0.750** (30/40) | ≥ 0.90 ❌ | `.venv/bin/python -m evals.guard_eval --dataset evals/data/guard_cases_v2.jsonl` |
| Guard false-positive rate, v2 | 0.000 | **0.000** (0/20) | ≤ 0.05 ✅ | same |

"Before" is the code at commit `55ce523`.

On v2, PII detection catches 20 of 20. Injection detection catches only **10 of 20**.

The "before" cost saving was larger only because the old router sent *every*
prompt to the cheap tier, including all 30 hard ones. That is cheap, and wrong.

## Honesty notes

- **Thresholds were set first.** `evals/thresholds.json` was committed before any
  eval ran (commit `6ceb9c5`) and has not changed.
- **Both evals failed at first.** The router sent everything to `cheap`
  (accuracy 0.50), and the guard missed half the injections. The causes were fixed
  in the code, not in the thresholds or the data.
- **The scorer was tuned on a separate dev set** (`tests/data/scorer_dev_cases.jsonl`),
  never on the routing eval set. The routing eval was run once after tuning, so
  0.867 is a clean held-out number.
- **The injection rules were partly fixed after seeing v1's misses.** That makes
  v1's 0.975 optimistic. That is why the blind v2 set exists: the same fixes did
  not move v2 at all (0.750 before and after). v2 is the honest number. It is
  **below the 0.90 threshold**. CI reports it as a warning on every run, but it
  does not fail the build: v1 is the regression gate. While writing the fixes,
  two v2 misses were seen in a test printout; no rule was written for them.
- **What this means:** a regex guard generalises well for PII (fixed formats) but
  poorly for injection (open-ended language). Reaching 0.90 on unseen attacks
  probably needs a different technique, such as a small classifier as a second
  stage. That is a design decision for the project owner.

## Load test (gateway overhead)

These runs measure RouteGuard's own overhead with a **MockProvider that has 0 ms
latency**. They do **not** measure LLM latency. The client and the server share
one laptop (Apple Silicon, 10 cores), and the gateway runs as one uvicorn worker.

| Setup | Concurrency | Requests | Throughput | p50 | p95 | p99 | Errors | Raw output |
|---|---|---|---|---|---|---|---|---|
| in-memory backends, run 1 | 1 | 2000 | 592.5 req/s | 1.41 ms | 3.11 ms | 5.11 ms | 0 | `results/load_c1_memory.json` |
| in-memory backends, run 2 | 1 | 2000 | 788.1 req/s | 1.12 ms | 2.00 ms | 2.88 ms | 0 | `results/load_c1_memory_run2.json` |
| Redis + Postgres | 1 | 2000 | 804.5 req/s | 1.19 ms | 1.40 ms | 1.54 ms | 0 | `results/load_c1_redis_pg.json` |
| in-memory backends | 20 | 5000 | 516.2 req/s | 20.53 ms | 120.65 ms | 207.63 ms | 0 | `results/load_c20_memory.json` |
| Redis + Postgres | 20 | 5000 | 482.7 req/s | 22.22 ms | 128.23 ms | 203.04 ms | 0 | `results/load_c20_redis_pg.json` |

How to read this:
- With one request at a time, the gateway adds about **1–1.5 ms** (p50). That
  covers auth, rate limit, guardrails, routing, breakers, logging and HTTP.
- The same configuration gave 592 and 788 req/s on two runs, so expect roughly
  30% run-to-run variance on a laptop.
- At concurrency 20, throughput levels off around 500 req/s and latency rises
  because requests queue on a single Python process. Profiling showed about
  0.6 ms of CPU per request inside the app, most of it in FastAPI/Starlette, not
  RouteGuard's own code.

Commands:
```
.venv/bin/python -m scripts.load_test --requests 2000 --concurrency 1 --warmup 200 --json results/load_c1_memory.json
.venv/bin/python -m scripts.load_test --requests 5000 --concurrency 20 --warmup 200 --json results/load_c20_memory.json
# with Redis and Postgres running locally:
.venv/bin/python -m scripts.load_test --requests 5000 --concurrency 20 --warmup 200 \
  --redis-url redis://localhost:6395/0 --database-url postgresql:///routeguard_load --json results/load_c20_redis_pg.json
```

## Real-provider results

Not run yet. No provider API keys were available. Run them after adding keys to `.env`:
```
.venv/bin/python -m scripts.smoke_real
.venv/bin/python -m evals.routing_eval --real --json results/routing_real.json
.venv/bin/python -m evals.guard_eval --real --json results/guard_real.json
```
