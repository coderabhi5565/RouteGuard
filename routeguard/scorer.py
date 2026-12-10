"""Prompt complexity scoring. Pure functions: no I/O, no config loading, deterministic."""

import re

from routeguard.config import Tier

# Feature weights. They sum to 1.0, so the combined score stays in [0, 1].
LENGTH_WEIGHT = 0.35  # long prompts usually need a stronger model
CODE_WEIGHT = 0.35  # fenced code blocks are a strong complexity signal
KEYWORD_WEIGHT = 0.30  # reasoning verbs such as "prove" or "debug"

CHARS_PER_TOKEN = 4
LENGTH_SATURATION_TOKENS = 800  # prompts at or above this many tokens max out the length feature
INLINE_CODE_BONUS = 0.25  # each inline `code` span adds this much to the code feature
CODE_SATURATION_BLOCKS = 1.0  # one fenced block is enough to max out the code feature
KEYWORD_SATURATION_COUNT = 3  # distinct reasoning keywords needed to max out the feature

REASONING_KEYWORDS = (
    "step by step",
    "prove",
    "derive",
    "analyze",
    "analyse",
    "compare",
    "trade-off",
    "tradeoff",
    "explain why",
    "optimize",
    "algorithm",
    "debug",
    "architecture",
    "design a",
    "refactor",
    "time complexity",
    "evaluate",
    "justify",
    "pros and cons",
    "root cause",
    "edge cases",
    "implement",
)

# A fence runs to its closing ``` or, if unclosed, to the end of the text.
_FENCE_RE = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_KEYWORD_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(k).replace(r"\ ", r"\s+") for k in REASONING_KEYWORDS) + r")\b",
    re.IGNORECASE,
)


def score_complexity(text: str) -> float:
    """Return a complexity score in [0.0, 1.0]; higher means the prompt is harder."""
    if not text:
        return 0.0
    total = (
        LENGTH_WEIGHT * _length_feature(text)
        + CODE_WEIGHT * _code_feature(text)
        + KEYWORD_WEIGHT * _keyword_feature(text)
    )
    return round(min(max(total, 0.0), 1.0), 4)


def tier_for_score(score: float, strong_threshold: float) -> Tier:
    """Scores at or above the threshold go to the strong tier."""
    return "strong" if score >= strong_threshold else "cheap"


def _length_feature(text: str) -> float:
    tokens = len(text) / CHARS_PER_TOKEN
    return min(tokens / LENGTH_SATURATION_TOKENS, 1.0)


def _code_feature(text: str) -> float:
    blocks = len(_FENCE_RE.findall(text))
    prose = _FENCE_RE.sub(" ", text)
    inline = len(_INLINE_CODE_RE.findall(prose))
    return min(blocks / CODE_SATURATION_BLOCKS + inline * INLINE_CODE_BONUS, 1.0)


def _keyword_feature(text: str) -> float:
    distinct = {" ".join(m.group(0).lower().split()) for m in _KEYWORD_RE.finditer(text)}
    return min(len(distinct) / KEYWORD_SATURATION_COUNT, 1.0)
