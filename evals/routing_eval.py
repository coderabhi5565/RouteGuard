"""Routing eval: does "auto" send hard prompts to the strong tier and easy ones to cheap?

Offline (default): scores each prompt with the router. No network.
Real (--real): sends each prompt through the gateway to real providers, and sends the same
prompt with model "strong" as a cost baseline. Needs API keys in the environment or .env.

Run from the project root:
    .venv/bin/python -m evals.routing_eval [--real] [--config PATH] [--env-file .env]
        [--json OUT] [--check] [--rpm N]
"""

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

from evals.common import (
    ROUTING_DATA,
    TIERS,
    ChatReply,
    Throttle,
    estimate_tokens,
    eval_client,
    find_entry,
    load_jsonl,
    load_thresholds,
    merged_env,
    missing_key_tiers,
    primary_prices,
    print_table,
    request_cost,
    saved_pct,
    send_chat,
    skip_reason,
)
from routeguard.config import AppConfig, Tier, load_config
from routeguard.router import resolve_route
from routeguard.storage.log_store import MemoryLogStore

# Completion length is unknown offline. 300 tokens is a typical answer for these prompts.
# Change this to see how sensitive the offline saving is to the assumption.
ASSUMED_COMPLETION_TOKENS = 300
ANSWER_MAX_TOKENS = 300
DEFAULT_OFFLINE_CONFIG = "config.mock.yaml"
DEFAULT_REAL_CONFIG = "config.yaml"
DEFAULT_RPM = 20
CONFUSION_KEYS = ("easy->cheap", "easy->strong", "hard->cheap", "hard->strong")


def is_correct(label: str, tier: str) -> bool:
    return (label == "hard") == (tier == "strong")


def summarise_routing(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy, confusion counts, per-category accuracy and misrouted ids for scored rows."""
    n = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    confusion = {key: 0 for key in CONFUSION_KEYS}
    per_category: dict[str, dict[str, Any]] = {}
    for r in rows:
        key = f"{r['label']}->{r['tier']}"
        confusion[key] = confusion.get(key, 0) + 1
        cat = per_category.setdefault(r["category"], {"n": 0, "correct": 0})
        cat["n"] += 1
        cat["correct"] += int(r["correct"])
    for cat in per_category.values():
        cat["accuracy"] = cat["correct"] / cat["n"]
    misrouted = [
        {"id": r["id"], "label": r["label"], "tier": r["tier"], "score": r["score"]}
        for r in rows
        if not r["correct"]
    ]
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else 0.0,
        "confusion": confusion,
        "per_category": dict(sorted(per_category.items())),
        "misrouted": misrouted,
    }


def cost_summary(pairs: Sequence[tuple[int, Tier]], prices: dict[str, Any]) -> dict[str, Any]:
    """Cost of routing vs sending everything to strong, from (prompt_tokens, tier) pairs.

    Each request costs prompt_tokens at the input price plus ASSUMED_COMPLETION_TOKENS at the
    output price, using the entry for the tier it was sent to.
    """
    routed = sum(
        request_cost(prompt_tokens, ASSUMED_COMPLETION_TOKENS, prices[tier])
        for prompt_tokens, tier in pairs
    )
    all_strong = sum(
        request_cost(prompt_tokens, ASSUMED_COMPLETION_TOKENS, prices["strong"])
        for prompt_tokens, _ in pairs
    )
    return {
        "requests": len(pairs),
        "routed_usd": routed,
        "all_strong_usd": all_strong,
        "saved_pct": saved_pct(routed, all_strong),
    }


def evaluate_offline(cases: Sequence[dict[str, Any]], cfg: AppConfig) -> dict[str, Any]:
    threshold = cfg.routing.strong_threshold
    rows: list[dict[str, Any]] = []
    for case in cases:
        decision = resolve_route("auto", case["prompt"], threshold)
        rows.append(
            {
                "id": case["id"],
                "label": case["label"],
                "category": case["category"],
                "tier": decision.tier,
                "score": decision.score,
                "correct": is_correct(case["label"], decision.tier),
                "prompt_tokens": estimate_tokens(case["prompt"]),
            }
        )
    metrics = summarise_routing(rows)
    metrics["cost"] = cost_summary(
        [(r["prompt_tokens"], r["tier"]) for r in rows], primary_prices(cfg)
    )
    metrics["strong_threshold"] = threshold
    return metrics


def reply_cost(reply: ChatReply, cfg: AppConfig) -> float | None:
    """Actual cost of one real reply, from its usage and the provider entry that served it."""
    if reply.status != 200 or reply.prompt_tokens is None or reply.completion_tokens is None:
        return None
    entry = find_entry(cfg, reply.provider, reply.model)
    if entry is None:
        return None
    return request_cost(reply.prompt_tokens, reply.completion_tokens, entry)


def run_real(
    cases: Sequence[dict[str, Any]],
    cfg: AppConfig,
    env: dict[str, str],
    rpm: int,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Send every case as "auto" and as "strong" to real providers and measure cost.

    Returns {"status": "skipped", "reason"} without any network call if a tier has no key.
    """
    missing = missing_key_tiers(cfg, env)
    if missing:
        return {"status": "skipped", "reason": skip_reason(missing)}

    throttle = Throttle(rpm, sleep)
    rows: list[dict[str, Any]] = []
    baseline_errors = 0
    store = MemoryLogStore()
    with eval_client(cfg, env, store) as (client, headers):
        for case in cases:
            throttle.wait()
            auto = send_chat(client, headers, "auto", case["prompt"], ANSWER_MAX_TOKENS)
            throttle.wait()
            base = send_chat(client, headers, "strong", case["prompt"], ANSWER_MAX_TOKENS)
            if base.status != 200:
                baseline_errors += 1
            tier = auto.tier if auto.tier in TIERS else None
            rows.append(
                {
                    "id": case["id"],
                    "label": case["label"],
                    "category": case["category"],
                    "tier": tier,
                    "score": float(auto.score) if auto.score else None,
                    "correct": is_correct(case["label"], tier) if tier else None,
                    "auto_status": auto.status,
                    "auto_error": auto.error_code,
                    "served_by": f"{auto.provider}/{auto.model}" if auto.model else "",
                    "auto_cost": reply_cost(auto, cfg),
                    "base_cost": reply_cost(base, cfg),
                }
            )

    scored = [r for r in rows if r["tier"] is not None]
    metrics = summarise_routing(scored)
    paired = [r for r in rows if r["auto_cost"] is not None and r["base_cost"] is not None]
    routed = sum(r["auto_cost"] for r in paired)
    all_strong = sum(r["base_cost"] for r in paired)
    metrics["cost"] = {
        "requests": len(paired),
        "routed_usd": routed,
        "all_strong_usd": all_strong,
        "saved_pct": saved_pct(routed, all_strong),
    }
    metrics["status"] = "measured"
    metrics["cases"] = len(rows)
    metrics["unscored"] = len(rows) - len(scored)
    metrics["errors"] = sum(1 for r in rows if r["auto_status"] != 200) + baseline_errors
    metrics["served_by"] = dict(Counter(r["served_by"] for r in scored))
    return metrics


def _print_confusion(confusion: dict[str, int]) -> None:
    print("Confusion (rows = label, cols = routed tier)")
    rows = []
    for label in ("easy", "hard"):
        rows.append([label, confusion[f"{label}->cheap"], confusion[f"{label}->strong"]])
    print_table(["label", "cheap", "strong"], rows)


def _print_categories(per_category: dict[str, dict[str, Any]]) -> None:
    rows = [[cat, v["n"], v["correct"], f"{v['accuracy']:.2f}"] for cat, v in per_category.items()]
    print_table(["category", "n", "correct", "accuracy"], rows)


def _print_misrouted(misrouted: list[dict[str, Any]]) -> None:
    print(f"Misrouted ({len(misrouted)}):")
    if not misrouted:
        print("  none")
        return
    rows = [
        [m["id"], m["label"], m["tier"], "-" if m["score"] is None else f"{m['score']:.3f}"]
        for m in misrouted
    ]
    print_table(["id", "label", "routed", "score"], rows)


def _print_cost(cost: dict[str, Any]) -> None:
    print(
        f"  routed ${cost['routed_usd']:.6f}   all-strong ${cost['all_strong_usd']:.6f}   "
        f"saved {cost['saved_pct'] * 100:.1f}%   (requests: {cost['requests']})"
    )


def print_offline_report(metrics: dict[str, Any], config_path: str, threshold: float) -> None:
    print("ROUTING EVAL (offline, no network)")
    print(
        f"config: {config_path}  strong_threshold: {metrics['strong_threshold']}  "
        f"cases: {metrics['n']}"
    )
    verdict = "PASS" if metrics["accuracy"] >= threshold else "FAIL"
    print(
        f"Accuracy: {metrics['accuracy']:.3f} ({metrics['correct']}/{metrics['n']})  "
        f"threshold min {threshold:.2f}: {verdict}"
    )
    print()
    _print_confusion(metrics["confusion"])
    print()
    print("Per category:")
    _print_categories(metrics["per_category"])
    print()
    _print_misrouted(metrics["misrouted"])
    print()
    print("Cost estimate (offline):")
    _print_cost(metrics["cost"])
    print(
        "  Assumptions: prices from "
        f"{config_path} primary entries (cheap: {metrics['primary']['cheap']}, "
        f"strong: {metrics['primary']['strong']}); completion length assumed "
        f"{ASSUMED_COMPLETION_TOKENS} tokens; token counts estimated as chars/4."
    )


def print_real_report(metrics: dict[str, Any], config_path: str) -> None:
    print("ROUTING EVAL - REAL PROVIDERS")
    print(
        f"config: {config_path}  cases: {metrics['cases']}  scored: {metrics['n']}  "
        f"unscored: {metrics['unscored']}"
    )
    print(
        f"Accuracy: {metrics['accuracy']:.3f} ({metrics['correct']}/{metrics['n']})  "
        "(real mode reports only; it never fails on the threshold)"
    )
    print()
    _print_confusion(metrics["confusion"])
    print()
    print("Per category:")
    _print_categories(metrics["per_category"])
    print()
    _print_misrouted(metrics["misrouted"])
    print()
    print("Served by:")
    for name, count in sorted(metrics["served_by"].items(), key=lambda kv: -kv[1]):
        print(f"  {name or '-'}: {count}")
    print()
    print("Measured cost (actual usage x provider price):")
    _print_cost(metrics["cost"])
    print(f"  Request errors (non-200): {metrics['errors']}")


def _write_json(path: str, payload: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RouteGuard routing eval.")
    parser.add_argument("--real", action="store_true", help="send to real providers")
    parser.add_argument("--config", default=None, help="config file (default depends on mode)")
    parser.add_argument("--env-file", default=".env", help="path to .env (may be missing)")
    parser.add_argument("--json", dest="json_out", default=None, help="write metrics as JSON")
    parser.add_argument("--check", action="store_true", help="exit 1 below routing_accuracy_min")
    parser.add_argument("--rpm", type=int, default=DEFAULT_RPM, help="real mode: requests/min")
    parser.add_argument(
        "--dataset",
        default=str(ROUTING_DATA),
        help="routing cases JSONL (default: v1; routing_cases_v2.jsonl is the blind set)",
    )
    args = parser.parse_args(argv)
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    print_reproduce = f"Reproduce: .venv/bin/python -m evals.routing_eval {' '.join(raw_args)}"

    cases = load_jsonl(args.dataset)
    thresholds = load_thresholds()
    minimum = thresholds["routing_accuracy_min"]

    if args.real:
        config_path = args.config or DEFAULT_REAL_CONFIG
        cfg = load_config(config_path)
        env = merged_env(args.env_file)
        metrics = run_real(cases, cfg, env, args.rpm)
        if metrics["status"] == "skipped":
            print(f"SKIPPED: {metrics['reason']}")
            print(print_reproduce)
            return 0
        metrics["mode"] = "real"
        metrics["config"] = config_path
        metrics["primary"] = {}
        print_real_report(metrics, config_path)
        print()
        print(print_reproduce)
        if args.json_out:
            _write_json(args.json_out, metrics)
        return 0

    config_path = args.config or DEFAULT_OFFLINE_CONFIG
    cfg = load_config(config_path)
    metrics = evaluate_offline(cases, cfg)
    prices = primary_prices(cfg)
    metrics["mode"] = "offline"
    metrics["config"] = config_path
    metrics["primary"] = {t: f"{prices[t].provider}/{prices[t].model}" for t in TIERS}
    metrics["threshold_min"] = minimum
    print_offline_report(metrics, config_path, minimum)
    print()
    print(print_reproduce)
    if args.json_out:
        _write_json(args.json_out, metrics)

    if args.check and metrics["accuracy"] < minimum:
        print(f"CHECK FAILED: accuracy {metrics['accuracy']:.3f} < {minimum}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
