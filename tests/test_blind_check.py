import json

from evals.blind_check import check, main

T = {
    "routing_accuracy_min": 0.80,
    "guard_catch_rate_min": 0.90,
    "guard_false_positive_rate_max": 0.05,
}
F = {
    "routing_v2_accuracy_floor": 0.75,
    "guard_v2_catch_rate_floor": 0.75,
    "guard_v2_false_positive_rate_max": 0.05,
}


def test_routing_between_floor_and_threshold_warns_only() -> None:
    _, below, broken = check("routing", {"accuracy": 0.75}, T, F)
    assert below and not broken


def test_routing_below_floor_breaks() -> None:
    assert check("routing", {"accuracy": 0.7}, T, F)[2]


def test_routing_above_threshold_is_clean() -> None:
    _, below, broken = check("routing", {"accuracy": 0.9}, T, F)
    assert not below and not broken


def test_guard_false_positive_over_max_breaks() -> None:
    assert check("guard", {"catch_rate": 0.95, "false_positive_rate": 0.1}, T, F)[2]


def test_guard_catch_below_floor_breaks() -> None:
    assert check("guard", {"catch_rate": 0.7, "false_positive_rate": 0.0}, T, F)[2]


def test_main_exit_codes_use_committed_files(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps({"accuracy": 0.76}))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"accuracy": 0.5}))
    assert main(["routing", str(ok)]) == 0
    assert main(["routing", str(bad)]) == 1


def test_current_blind_scores_stay_above_their_floors(tmp_path) -> None:
    from evals.blind_check import _load
    from evals.guard_eval import main as guard_main
    from evals.routing_eval import main as routing_main

    routing_out, guard_out = tmp_path / "r.json", tmp_path / "g.json"
    routing_main(["--dataset", "evals/data/routing_cases_v2.jsonl", "--json", str(routing_out)])
    guard_main(["--dataset", "evals/data/guard_cases_v2.jsonl", "--json", str(guard_out)])
    thresholds, floors = _load("thresholds.json"), _load("regression_floors.json")
    for kind, out in (("routing", routing_out), ("guard", guard_out)):
        assert not check(kind, json.loads(out.read_text()), thresholds, floors)[2]
