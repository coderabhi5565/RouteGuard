import pytest

from routeguard.scorer import (
    _code_feature,
    _keyword_feature,
    score_complexity,
    tier_for_score,
)

COMPLEX_PROMPT = "Please debug this and implement a fix:\n```python\nprint(1)\n```"


def test_empty_string_scores_zero() -> None:
    assert score_complexity("") == 0.0


@pytest.mark.parametrize(
    "text",
    [
        "hi",
        "What is the capital of France?",
        "x" * 10_000,
        "step by step " * 500,
        "```" * 1001,
        "```python\n" + "print(1)\n" * 2000 + "```",
        "`a` " * 50,
        "Compare, prove, derive, analyze, debug, implement, refactor, justify. " * 20,
        "é中\U0001f600 " * 300,
    ],
)
def test_score_is_within_unit_interval(text: str) -> None:
    score = score_complexity(text)
    assert 0.0 <= score <= 1.0
    assert score == round(score, 4)


def test_scoring_is_deterministic() -> None:
    assert score_complexity(COMPLEX_PROMPT) == score_complexity(COMPLEX_PROMPT)


def test_greeting_scores_low() -> None:
    assert score_complexity("Hello there! How are you doing today?") < 0.15


def test_short_factual_question_scores_below_default_threshold() -> None:
    assert score_complexity("What is the capital of France?") < 0.3


def test_score_is_monotonic_as_plain_text_grows() -> None:
    lengths = [0, 1, 10, 100, 500, 1000, 2000, 5000]
    scores = [score_complexity("word " * n) for n in lengths]
    assert scores == sorted(scores)
    assert scores[-1] > scores[0]


def test_code_block_raises_score() -> None:
    plain = "Please look at this and tell me what you think."
    with_code = plain + "\n```\nx = 1\n```"
    assert score_complexity(with_code) > score_complexity(plain)


def test_inline_code_raises_score() -> None:
    plain = "Please look at this and tell me what you think."
    with_inline = "Please look at `this` and tell me what you `think`."
    assert score_complexity(with_inline) > score_complexity(plain)


def test_reasoning_keywords_raise_score() -> None:
    plain = "Tell me about cats and dogs."
    with_keywords = "Compare cats and dogs, then evaluate them."
    assert score_complexity(with_keywords) > score_complexity(plain)


def test_keyword_match_is_case_insensitive() -> None:
    assert score_complexity("PROVE it") == score_complexity("prove it")


def test_multi_word_keyword_matches_across_extra_whitespace() -> None:
    assert _keyword_feature("Explain  why it fails") == _keyword_feature("Explain why it fails")
    assert _keyword_feature("Do it step  by\nstep") == pytest.approx(1 / 3)


def test_keyword_match_requires_whole_word() -> None:
    # "prove" must not match inside "improve".
    assert score_complexity("Please improve the text.") < 0.05
    assert score_complexity("Please prove the text.") >= 0.1


def test_designated_does_not_match_design_a() -> None:
    assert score_complexity("The designated officer.") < 0.05
    assert score_complexity("Design a cache.") >= 0.1


def test_keywords_saturate_after_three_distinct_matches() -> None:
    assert _keyword_feature("prove derive analyze") == 1.0
    assert _keyword_feature("prove derive analyze compare debug implement refactor") == 1.0
    assert _keyword_feature("prove derive") == pytest.approx(2 / 3)


def test_repeated_keyword_counts_once() -> None:
    assert _keyword_feature("debug debug debug debug") == pytest.approx(1 / 3)


def test_code_block_plus_two_keywords_is_at_least_half() -> None:
    assert score_complexity(COMPLEX_PROMPT) >= 0.5


def test_unclosed_fence_counts_as_one_block() -> None:
    assert _code_feature("```python\nprint(1)") == 1.0
    assert score_complexity("Look:\n```\nx = 1") > score_complexity("Look:\nx = 1") + 0.3


def test_closed_fence_counts_as_one_block() -> None:
    assert _code_feature("```\nx = 1\n```") == 1.0


def test_inline_code_spans_add_bonus() -> None:
    assert _code_feature("`a`") == pytest.approx(0.25)
    assert _code_feature("`a` `b`") == pytest.approx(0.5)
    assert _code_feature("`a` `b` `c` `d` `e`") == 1.0


def test_unclosed_inline_backtick_is_not_code() -> None:
    assert _code_feature("it`s fine") == 0.0


def test_tier_threshold_boundary_is_strong() -> None:
    assert tier_for_score(0.5, 0.5) == "strong"


def test_tier_just_below_threshold_is_cheap() -> None:
    assert tier_for_score(0.4999, 0.5) == "cheap"


def test_tier_above_threshold_is_strong() -> None:
    assert tier_for_score(1.0, 0.5) == "strong"
    assert tier_for_score(0.0, 0.0) == "strong"
