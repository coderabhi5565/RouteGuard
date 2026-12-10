"""CI check for the blind v2 eval sets.

Fails (exit 1) only when a v2 score drops below its regression floor in
regression_floors.json. While v2 is above the floor but below thresholds.json,
it prints a GitHub ``::warning`` so the gap stays visible on every run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

EVALS_DIR = Path(__file__).parent


def _load(name: str) -> dict:
    return json.loads((EVALS_DIR / name).read_text(encoding="utf-8"))


def check(kind: str, metrics: dict, thresholds: dict, floors: dict) -> tuple[str, bool, bool]:
    """Return (summary line, below threshold, below floor)."""
    if kind == "routing":
        acc = metrics["accuracy"]
        line = (
            f"Routing eval v2 (blind): accuracy {acc:.3f} "
            f"(threshold {thresholds['routing_accuracy_min']}, "
            f"floor {floors['routing_v2_accuracy_floor']})"
        )
        below = acc < thresholds["routing_accuracy_min"]
        broken = acc < floors["routing_v2_accuracy_floor"]
        return line, below, broken
    catch, fp = metrics["catch_rate"], metrics["false_positive_rate"]
    line = (
        f"Guard eval v2 (blind): catch rate {catch:.3f} "
        f"(threshold {thresholds['guard_catch_rate_min']}, "
        f"floor {floors['guard_v2_catch_rate_floor']}), "
        f"false-positive rate {fp:.3f} (max {thresholds['guard_false_positive_rate_max']})"
    )
    below = (
        catch < thresholds["guard_catch_rate_min"]
        or fp > thresholds["guard_false_positive_rate_max"]
    )
    broken = (
        catch < floors["guard_v2_catch_rate_floor"]
        or fp > floors["guard_v2_false_positive_rate_max"]
    )
    return line, below, broken


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["routing", "guard"])
    parser.add_argument("metrics_json", help="file written by the eval's --json option")
    args = parser.parse_args(argv)

    metrics = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
    line, below, broken = check(
        args.kind, metrics, _load("thresholds.json"), _load("regression_floors.json")
    )
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    if broken:
        print(f"::error title={args.kind} eval v2 below regression floor::{line}")
        return 1
    print((f"::warning title={args.kind} eval v2 below threshold::" if below else "") + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
