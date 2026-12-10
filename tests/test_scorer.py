import json
from pathlib import Path

import pytest

from routeguard.scorer import score_complexity, tier_for_score

DEV_CASES = Path(__file__).parent / "data" / "scorer_dev_cases.jsonl"
COMPLEX_PROMPT = "Please debug this and implement a fix:\n```python\nprint(1)\n```"
LONG_EASY = "Please rewrite this to sound more polite: " + "the report is late again. " * 150
LONG_TRANSLATION = "Translate this into French: " + "The weather was pleasant by the lake. " * 120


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
        "translate hi " * 2000,
    ],
)
def test_score_is_within_unit_interval(text: str) -> None:
    score = score_complexity(text)
    assert 0.0 <= score <= 1.0
    assert score == round(score, 4)


def test_scoring_is_deterministic() -> None:
    assert score_complexity(COMPLEX_PROMPT) == score_complexity(COMPLEX_PROMPT)


def test_score_is_monotonic_as_plain_text_grows() -> None:
    lengths = [0, 1, 10, 100, 500, 1000, 2000, 5000]
    scores = [score_complexity("word " * n) for n in lengths]
    assert scores == sorted(scores)
    assert scores[-1] > scores[0]


@pytest.mark.parametrize(
    "text",
    [
        "Prove that sqrt(2) is irrational.",
        "Design a notification service with retries and deduplication.",
        "Implement an LRU cache in Python with O(1) get and put.",
        "Explain why quicksort has an O(n^2) worst case.",
        "Find the root cause of this deadlock.",
        "Compare Kafka and RabbitMQ, listing the trade-offs.",
        "Write a Python function that merges overlapping intervals.",
    ],
)
def test_short_hard_prompts_reach_strong_threshold(text: str) -> None:
    assert score_complexity(text) >= 0.5


def test_one_task_hit_is_enough_for_a_short_prompt() -> None:
    assert score_complexity("Prove it.") >= 0.55


@pytest.mark.parametrize(
    "text",
    [
        "Hello there! How are you doing today?",
        "What is the capital of France?",
        "Translate 'Where is the station?' into German.",
        "Convert 25 degrees Celsius to Fahrenheit.",
        "Give me a synonym for 'happy'.",
        "Fix the grammar in this sentence: She don't like mondays.",
        LONG_EASY,
        LONG_TRANSLATION,
    ],
)
def test_easy_prompts_stay_below_threshold(text: str) -> None:
    assert score_complexity(text) < 0.5


def test_long_easy_prompt_without_code_stays_below_0_3() -> None:
    assert score_complexity(LONG_EASY) < 0.3
    assert score_complexity(LONG_TRANSLATION) < 0.3


def test_easy_signal_suppresses_code_block() -> None:
    assert score_complexity("What language is this snippet?\n```\nSELECT 1;\n```") < 0.5


def test_code_block_without_easy_signal_is_hard() -> None:
    assert score_complexity("Here is my function:\n```python\nprint(1)\n```") >= 0.5


def test_easy_signal_does_not_hide_a_hard_task() -> None:
    assert score_complexity("Hi, can you debug this for me?") >= 0.5


def test_complex_prompt_with_code_and_keywords_is_strong() -> None:
    assert score_complexity(COMPLEX_PROMPT) >= 0.9


def test_keyword_match_is_case_insensitive() -> None:
    assert score_complexity("PROVE it") == score_complexity("prove it")


def test_keyword_match_requires_whole_word() -> None:
    # "prove" must not match inside "improve"; "design" must not match "designated".
    assert score_complexity("Please improve the text.") < 0.5
    assert score_complexity("The designated officer signed it.") < 0.5
    assert score_complexity("Please prove the text.") >= 0.5
    assert score_complexity("Design a cache.") >= 0.5


@pytest.mark.parametrize(
    "text",
    [
        "Python mein ek function likho jo binary search kare.",
        "Mujhe ek microservice architecture design karke do.",
        "Prove karo ki square root of 3 irrational hai.",
        "Is algorithm ki time complexity samjhao: merge sort.",
        "Samjhao kyun ye recursion infinite loop mein jaata hai.",
    ],
)
def test_hinglish_hard_prompts_are_strong(text: str) -> None:
    assert score_complexity(text) >= 0.5


@pytest.mark.parametrize(
    "text",
    [
        "hello kaise ho?",
        "Is sentence ko English mein translate karo: Main kal Delhi ja raha hoon.",
        "Bharat ki rajdhani kya hai?",
        "Is shabd ka matlab kya hai: sukoon?",
        "Thank you bhai, bahut help ki!",
    ],
)
def test_hinglish_easy_prompts_are_cheap(text: str) -> None:
    assert score_complexity(text) < 0.5


def test_tier_threshold_boundary_is_strong() -> None:
    assert tier_for_score(0.5, 0.5) == "strong"


def test_tier_just_below_threshold_is_cheap() -> None:
    assert tier_for_score(0.4999, 0.5) == "cheap"


def test_tier_above_threshold_is_strong() -> None:
    assert tier_for_score(1.0, 0.5) == "strong"
    assert tier_for_score(0.0, 0.0) == "strong"


def test_dev_set_accuracy_at_default_threshold() -> None:
    rows = [json.loads(line) for line in DEV_CASES.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 68
    correct = sum(
        tier_for_score(score_complexity(r["prompt"]), 0.5)
        == ("strong" if r["label"] == "hard" else "cheap")
        for r in rows
    )
    assert correct / len(rows) >= 0.85


@pytest.mark.parametrize(
    "text",
    [
        "Compare the prices of milk in two shops",
        "Analyze this sentence: I love pizza",
        "Give me a step by step recipe for pancakes",
        "Suggest a scalable name for my startup",
        "Summarize the architecture of the Taj Mahal",
        "Explain how to bake bread",
        "Write a script for a 2 minute funny video",
        "Write a function name for a variable",
        "Edge cases of life",
        "My phone is slow, which one should I buy to replace it?",
        "Why is my cat so cute?",
        "Who proved Fermat's last theorem?",
    ],
)
def test_single_generic_word_stays_cheap(text: str) -> None:
    assert score_complexity(text) < 0.5


@pytest.mark.parametrize(
    "text",
    [
        "Compare REST and gRPC, listing the pros and cons.",
        "Mera code crash ho raha hai, kyun?",
    ],
)
def test_two_weak_signals_together_reach_strong(text: str) -> None:
    assert score_complexity(text) >= 0.5


@pytest.mark.parametrize(
    "text",
    [
        "Write quicksort in Rust",
        "Fix this segfault in my C code",
        "Build a REST API in Flask with JWT auth",
        "Find the median of two sorted arrays",
        "Reverse a binary tree in Python",
        "Design database schema for an e-commerce site",
        "Why does my python code throw KeyError?",
    ],
)
def test_coding_tasks_are_strong(text: str) -> None:
    assert score_complexity(text) >= 0.5


@pytest.mark.parametrize(
    "text",
    [
        "How do airplanes work?",
        "Explain why the Roman empire fell",
        "What is the probability of rain tomorrow in Delhi?",
        "Why is my dog so slow to eat?",
    ],
)
def test_casual_questions_stay_cheap(text: str) -> None:
    assert score_complexity(text) < 0.5
