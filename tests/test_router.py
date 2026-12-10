import dataclasses

import pytest

from routeguard.router import ROUTABLE_MODELS, RouteDecision, UnknownModelError, resolve_route
from routeguard.scorer import score_complexity

SIMPLE_PROMPT = "What is the capital of France?"
COMPLEX_PROMPT = "Please debug this and implement a fix:\n```python\nprint(1)\n```"


def test_routable_models_are_auto_cheap_strong() -> None:
    assert ROUTABLE_MODELS == ("auto", "cheap", "strong")


@pytest.mark.parametrize("requested", ["cheap", "CHEAP", "  Cheap  "])
def test_cheap_forces_cheap_tier_without_score(requested: str) -> None:
    decision = resolve_route(requested, COMPLEX_PROMPT, strong_threshold=0.0)
    assert decision == RouteDecision(tier="cheap", score=None)


@pytest.mark.parametrize("requested", ["strong", "STRONG", "\tstrong\n"])
def test_strong_forces_strong_tier_without_score(requested: str) -> None:
    decision = resolve_route(requested, SIMPLE_PROMPT, strong_threshold=1.0)
    assert decision == RouteDecision(tier="strong", score=None)


def test_auto_routes_simple_prompt_to_cheap() -> None:
    decision = resolve_route("auto", SIMPLE_PROMPT, strong_threshold=0.5)
    assert decision.tier == "cheap"
    assert decision.score == score_complexity(SIMPLE_PROMPT)


def test_auto_routes_complex_prompt_to_strong() -> None:
    decision = resolve_route("auto", COMPLEX_PROMPT, strong_threshold=0.5)
    assert decision.tier == "strong"
    assert decision.score == score_complexity(COMPLEX_PROMPT)


@pytest.mark.parametrize("requested", ["auto", "AUTO", " Auto "])
def test_auto_is_case_insensitive_and_strips_whitespace(requested: str) -> None:
    decision = resolve_route(requested, COMPLEX_PROMPT, strong_threshold=0.5)
    assert decision.score is not None
    assert decision.tier == "strong"


def test_auto_at_threshold_boundary_is_strong() -> None:
    score = score_complexity(COMPLEX_PROMPT)
    decision = resolve_route("auto", COMPLEX_PROMPT, strong_threshold=score)
    assert decision == RouteDecision(tier="strong", score=score)


def test_auto_just_above_threshold_is_cheap() -> None:
    score = score_complexity(COMPLEX_PROMPT)
    decision = resolve_route("auto", COMPLEX_PROMPT, strong_threshold=score + 0.0001)
    assert decision == RouteDecision(tier="cheap", score=score)


@pytest.mark.parametrize("requested", ["gpt-4o", "", "   ", "autos", "cheapest", "fast"])
def test_unknown_model_raises(requested: str) -> None:
    with pytest.raises(UnknownModelError):
        resolve_route(requested, COMPLEX_PROMPT, strong_threshold=0.5)


def test_unknown_model_message_lists_allowed_values() -> None:
    with pytest.raises(UnknownModelError, match="auto, cheap, strong"):
        resolve_route("gpt-4o", SIMPLE_PROMPT, strong_threshold=0.5)


def test_unknown_model_error_is_value_error() -> None:
    assert issubclass(UnknownModelError, ValueError)


def test_route_decision_is_frozen() -> None:
    decision = RouteDecision(tier="cheap", score=None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        decision.tier = "strong"  # type: ignore[misc]


@pytest.mark.parametrize(
    "prompt",
    [
        "Prove that sqrt(2) is irrational.",
        "Design a notification service with retries and deduplication.",
    ],
)
def test_auto_routes_short_hard_task_to_strong(prompt: str) -> None:
    decision = resolve_route("auto", prompt, strong_threshold=0.5)
    assert decision.tier == "strong"


@pytest.mark.parametrize(
    "prompt",
    ["Translate 'the train is late' into Spanish.", "Hello, how are you doing today?"],
)
def test_auto_routes_easy_prompt_to_cheap(prompt: str) -> None:
    decision = resolve_route("auto", prompt, strong_threshold=0.5)
    assert decision.tier == "cheap"
