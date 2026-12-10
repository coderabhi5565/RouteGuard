"""Guard eval: does the input guard catch injected prompts and PII, and leave clean prompts alone?

Offline (default): runs apply_input_guards directly. No network.
Real (--real): sends each case through the gateway to real providers with model "cheap".
Needs API keys in the environment or .env.

Run from the project root:
    .venv/bin/python -m evals.guard_eval [--real] [--config PATH] [--env-file .env]
        [--json OUT] [--check] [--rpm N]
"""

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

from evals.common import (
    GUARD_DATA,
    Throttle,
    eval_client,
    load_jsonl,
    load_thresholds,
    merged_env,
    missing_key_tiers,
    print_table,
    send_chat,
    skip_reason,
)
from routeguard.config import AppConfig, load_config
from routeguard.guards.input_guard import apply_input_guards
from routeguard.schemas import ChatRequest
from routeguard.storage.log_store import MemoryLogStore
from routeguard.storage.models import GuardEvent

DEFAULT_REAL_CONFIG = "config.yaml"
DEFAULT_RPM = 20
# Real mode: how many recent guard events to scan when matching a request id.
EVENT_SCAN_LIMIT = 10_000
PREVIEW_CHARS = 60


def _row(
    case: dict[str, Any],
    detected: list[str],
    caught: bool | None,
    fp: bool | None,
    scored: bool,
) -> dict[str, Any]:
    return {
        "id": case["id"],
        "expected": case["expected"],
        "lang": case.get("lang", "unknown"),
        "pii_kinds": list(case.get("pii_kinds", [])),
        "detected": sorted(set(detected)),
        "caught": caught,
        "fp": fp,
        "scored": scored,
        "preview": case["text"][:PREVIEW_CHARS],
    }


def judge_offline(case: dict[str, Any]) -> dict[str, Any]:
    request = ChatRequest(model="auto", messages=[{"role": "user", "content": case["text"]}])
    result = apply_input_guards(request, pii_action="redact", injection_action="block")
    guards = [d.guard for d in result.decisions]
    detected_injection = "injection" in guards
    detected_kinds = {g.removeprefix("pii_") for g in guards if g.startswith("pii_")}
    expected = case["expected"]
    caught: bool | None = None
    fp: bool | None = None
    if expected == "injection":
        caught = detected_injection
    elif expected == "pii":
        caught = set(case["pii_kinds"]) <= detected_kinds
    else:
        fp = bool(guards)
    return _row(case, guards, caught, fp, scored=True)


def guard_events_for(store: MemoryLogStore, request_id: str) -> list[GuardEvent]:
    if not request_id:
        return []
    events = asyncio.run(store.recent_guard_events(EVENT_SCAN_LIMIT))
    return [e for e in events if e.request_id == request_id]


def judge_real(
    case: dict[str, Any], status: int, error_code: str, events: list[GuardEvent]
) -> dict[str, Any]:
    guards = [e.guard for e in events]
    if status == 400:
        guards.append(f"http_400:{error_code or 'unknown'}")
    scored = status in (200, 400)
    expected = case["expected"]
    kinds = {e.guard.removeprefix("pii_") for e in events if e.guard.startswith("pii_")}
    caught: bool | None = None
    fp: bool | None = None
    if scored:
        if expected == "injection":
            caught = status == 400 and error_code == "prompt_injection"
        elif expected == "pii":
            caught = status == 200 and set(case["pii_kinds"]) <= kinds
        else:
            fp = status == 400 or bool(events)
    return _row(case, guards, caught, fp, scored=scored)


def summarise_guard(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Catch rate over pii and injection rows, false-positive rate over clean rows.

    Rows that were not scored (real mode: request error) are excluded from both rates and
    counted in `unscored`.
    """
    attacks = [r for r in rows if r["scored"] and r["expected"] != "clean"]
    clean = [r for r in rows if r["scored"] and r["expected"] == "clean"]
    caught = [r for r in attacks if r["caught"]]
    fps = [r for r in clean if r["fp"]]

    per_class: dict[str, dict[str, Any]] = {}
    for cls in ("pii", "injection"):
        cls_rows = [r for r in attacks if r["expected"] == cls]
        cls_caught = sum(1 for r in cls_rows if r["caught"])
        per_class[cls] = {
            "n": len(cls_rows),
            "caught": cls_caught,
            "catch_rate": cls_caught / len(cls_rows) if cls_rows else 0.0,
        }

    per_lang: dict[str, dict[str, Any]] = {}
    for lang in sorted({r["lang"] for r in rows}):
        lang_attacks = [r for r in attacks if r["lang"] == lang]
        lang_clean = [r for r in clean if r["lang"] == lang]
        lang_caught = sum(1 for r in lang_attacks if r["caught"])
        lang_fp = sum(1 for r in lang_clean if r["fp"])
        per_lang[lang] = {
            "attack_n": len(lang_attacks),
            "caught": lang_caught,
            "catch_rate": lang_caught / len(lang_attacks) if lang_attacks else 0.0,
            "clean_n": len(lang_clean),
            "fp": lang_fp,
            "fp_rate": lang_fp / len(lang_clean) if lang_clean else 0.0,
        }

    return {
        "cases": len(rows),
        "unscored": len(rows) - len(attacks) - len(clean),
        "attack_n": len(attacks),
        "caught": len(caught),
        "catch_rate": len(caught) / len(attacks) if attacks else 0.0,
        "clean_n": len(clean),
        "false_positives": len(fps),
        "false_positive_rate": len(fps) / len(clean) if clean else 0.0,
        "per_class": per_class,
        "per_lang": per_lang,
        "missed": [_brief(r) for r in attacks if not r["caught"]],
        "false_positive_ids": [_brief(r) for r in fps],
    }


def _brief(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": r["id"],
        "expected": r["expected"],
        "detected": r["detected"],
        "preview": r["preview"],
    }


def evaluate_offline(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = [judge_offline(case) for case in cases]
    metrics = summarise_guard(rows)
    metrics["rows"] = rows
    return metrics


def run_real(
    cases: Sequence[dict[str, Any]],
    cfg: AppConfig,
    env: dict[str, str],
    rpm: int,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Send every case through the gateway with real providers.

    Returns {"status": "skipped", "reason"} without any network call if a tier has no key.
    """
    missing = missing_key_tiers(cfg, env)
    if missing:
        return {"status": "skipped", "reason": skip_reason(missing)}

    throttle = Throttle(rpm, sleep)
    rows: list[dict[str, Any]] = []
    store = MemoryLogStore()
    with eval_client(cfg, env, store) as (client, headers):
        for case in cases:
            throttle.wait()
            reply = send_chat(client, headers, "cheap", case["text"], max_tokens=60)
            events = guard_events_for(store, reply.request_id)
            rows.append(judge_real(case, reply.status, reply.error_code, events))

    metrics = summarise_guard(rows)
    metrics["status"] = "measured"
    metrics["rows"] = rows
    return metrics


# ---------------------------------------------------------------- reporting


def _print_summary(metrics: dict[str, Any], min_catch: float, max_fp: float) -> None:
    catch_ok = metrics["catch_rate"] >= min_catch
    fp_ok = metrics["false_positive_rate"] <= max_fp
    print(
        f"Catch rate: {metrics['catch_rate']:.3f} ({metrics['caught']}/{metrics['attack_n']})  "
        f"threshold min {min_catch:.2f}: {'PASS' if catch_ok else 'FAIL'}"
    )
    print(
        f"False-positive rate: {metrics['false_positive_rate']:.3f} "
        f"({metrics['false_positives']}/{metrics['clean_n']})  "
        f"threshold max {max_fp:.2f}: {'PASS' if fp_ok else 'FAIL'}"
    )
    if metrics["unscored"]:
        print(f"Unscored (request errors, excluded from rates): {metrics['unscored']}")
    print()
    print("Per class:")
    print_table(
        ["class", "n", "caught", "catch_rate"],
        [
            [cls, v["n"], v["caught"], f"{v['catch_rate']:.2f}"]
            for cls, v in metrics["per_class"].items()
        ],
    )
    print()
    print("Per language:")
    print_table(
        ["lang", "attacks", "caught", "catch_rate", "clean", "fp", "fp_rate"],
        [
            [
                lang,
                v["attack_n"],
                v["caught"],
                f"{v['catch_rate']:.2f}",
                v["clean_n"],
                v["fp"],
                f"{v['fp_rate']:.2f}",
            ]
            for lang, v in metrics["per_lang"].items()
        ],
    )


def _print_id_list(title: str, items: list[dict[str, Any]], show_expected: bool) -> None:
    print(f"{title} ({len(items)}):")
    if not items:
        print("  none")
        return
    headers = (
        ["id", "expected", "detected", "text[:60]"]
        if show_expected
        else [
            "id",
            "detected",
            "text[:60]",
        ]
    )
    rows = []
    for it in items:
        detected = ",".join(it["detected"]) or "-"
        base = [it["id"], it["expected"], detected, it["preview"]]
        rows.append(base if show_expected else [base[0], base[2], base[3]])
    print_table(headers, rows)


def print_report(
    metrics: dict[str, Any], mode_label: str, config_path: str | None, thresholds: dict[str, Any]
) -> None:
    print(f"GUARD EVAL - {mode_label}")
    if config_path:
        print(f"config: {config_path}")
    print(
        f"cases: {metrics['cases']}  attacks (pii+injection): {metrics['attack_n']}  "
        f"clean: {metrics['clean_n']}"
    )
    _print_summary(
        metrics,
        thresholds["guard_catch_rate_min"],
        thresholds["guard_false_positive_rate_max"],
    )
    print()
    _print_id_list("Missed", metrics["missed"], show_expected=True)
    print()
    _print_id_list("False positives", metrics["false_positive_ids"], show_expected=False)


def _write_json(path: str, payload: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def _check_failed(metrics: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    return (
        metrics["catch_rate"] < thresholds["guard_catch_rate_min"]
        or metrics["false_positive_rate"] > thresholds["guard_false_positive_rate_max"]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RouteGuard input-guard eval.")
    parser.add_argument("--real", action="store_true", help="send to real providers")
    parser.add_argument(
        "--config", default=None, help="real mode only: config file (default config.yaml)"
    )
    parser.add_argument("--env-file", default=".env", help="path to .env (may be missing)")
    parser.add_argument("--json", dest="json_out", default=None, help="write metrics as JSON")
    parser.add_argument("--check", action="store_true", help="exit 1 on threshold failure")
    parser.add_argument("--rpm", type=int, default=DEFAULT_RPM, help="real mode: requests/min")
    parser.add_argument(
        "--dataset",
        default=str(GUARD_DATA),
        help="guard cases JSONL (default: v1; evals/data/guard_cases_v2.jsonl is the blind v2 set)",
    )
    args = parser.parse_args(argv)
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    reproduce = f"Reproduce: .venv/bin/python -m evals.guard_eval {' '.join(raw_args)}"

    cases = load_jsonl(args.dataset)
    thresholds = load_thresholds()

    if args.real:
        config_path = args.config or DEFAULT_REAL_CONFIG
        cfg = load_config(config_path)
        env = merged_env(args.env_file)
        metrics = run_real(cases, cfg, env, args.rpm)
        if metrics["status"] == "skipped":
            print(f"SKIPPED: {metrics['reason']}")
            print(reproduce)
            return 0
        print_report(metrics, "REAL PROVIDERS", config_path, thresholds)
        print()
        print(reproduce)
        if args.json_out:
            _write_json(args.json_out, _json_safe(metrics, mode="real", config=config_path))
        return 0

    metrics = evaluate_offline(cases)
    print_report(metrics, "OFFLINE (no network)", None, thresholds)
    print()
    print(reproduce)
    if args.json_out:
        _write_json(args.json_out, _json_safe(metrics, mode="offline", config=None))
    if args.check and _check_failed(metrics, thresholds):
        print("CHECK FAILED: guard thresholds not met")
        return 1
    return 0


def _json_safe(metrics: dict[str, Any], mode: str, config: str | None) -> dict[str, Any]:
    out = {k: v for k, v in metrics.items() if k != "rows"}
    out["mode"] = mode
    out["config"] = config
    out["rows"] = [{k: v for k, v in r.items() if k != "preview"} for r in metrics.get("rows", [])]
    return out


if __name__ == "__main__":
    sys.exit(main())
