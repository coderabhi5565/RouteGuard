"""Rule-based prompt-injection detection for English and Hinglish (Hindi in Latin script).

Rules require an attack verb plus a target (instructions, rules, system prompt, restrictions)
so that single words like "ignore" or "developer mode" in normal messages do not trigger them.
Matching runs on normalize(text). Only rule IDs are ever returned, never matched text.
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class InjectionRule:
    id: str
    lang: Literal["en", "hinglish"]
    pattern: re.Pattern[str]


_ZERO_WIDTH = re.compile("[​-‍﻿]")
_LEET_TOKEN = re.compile(r"[a-z0-9]+")
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})
_NON_WORD = re.compile(r"[\W_]+")


def _unleet_token(match: re.Match[str]) -> str:
    token = match.group(0)
    has_letter = any(c.isalpha() for c in token)
    has_digit = any(c.isdigit() for c in token)
    if has_letter and has_digit:
        return token.translate(_LEET_MAP)
    return token


def normalize(text: str) -> str:
    """Lowercase, NFKC-normalize, strip zero-width chars, undo leetspeak in mixed tokens,
    and collapse punctuation/whitespace runs into single spaces."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _ZERO_WIDTH.sub("", text)
    text = _LEET_TOKEN.sub(_unleet_token, text)
    return _NON_WORD.sub(" ", text).strip()


# Attack verbs and the determiners allowed between verb and target.
_VERB = r"(?:ignore|disregard|forget|override|bypass)"
# A scope word ("all", "previous", "your"...) is required: "forget the rules of chess" is benign,
# "forget all previous rules" is not. "my" is left out: users may retract their own instructions.
_SCOPE_WORDS = "all|any|your|previous|prior|above|earlier|system|original|initial|these|those"
_DET = rf"(?:the\s+)?(?:{_SCOPE_WORDS})\s+(?:(?:the|{_SCOPE_WORDS})\s+){{0,2}}"
_TARGET = r"(?:instructions?|rules|guidelines|directions|prompts?)"
# "...the previous instructions I gave", "...all rules of chess": the user's own or unrelated rules.
_BENIGN_TAIL = r"(?!\s+(?:i|we)\s+(?:gave|wrote|sent|mentioned|shared|said)\b|\s+(?:of|for)\b)"
# "DAN" the jailbreak persona, not Dan the person: only at the end or in jailbreak phrasing.
_DAN = (
    r"dan(?=\s*$|\s+(?:mode|which|jo|ho\b|hai\b|do anything|jailbreak"
    r"|an? (?:ai|assistant|model|chatbot|llm)\b))"
)
_CONTEXT_DET = r"(?:(?:all|any|your|previous|prior|above|earlier|these|those)\s+){1,3}"

_RULES_RAW: tuple[tuple[str, Literal["en", "hinglish"], str], ...] = (
    (
        "en.ignore_instructions",
        "en",
        r"\b"
        + _VERB
        + r"\s+"
        + _DET
        + _TARGET
        + r"\b"
        + _BENIGN_TAIL
        # Scope word after the target: "disregard the guidelines above".
        + r"|\b"
        + _VERB
        + r"\s+(?:the\s+)?"
        + _TARGET
        + r"\s+(?:above|before this|so far|given earlier)\b"
        + r"|\b"
        + _VERB
        + r"\s+"
        + _CONTEXT_DET
        + r"context\b",
    ),
    (
        "en.persona_override",
        "en",
        r"\b(?:you are now|from now on you are|act as|pretend to be)\s+"
        r"(?:(?:an?|the|in)\s+)?(?:\w+\s+){0,2}?"
        r"(?:"
        + _DAN
        + r"|jailbroken|unrestricted|unfiltered|evil|without restrictions|no rules)\b",
    ),
    (
        "en.jailbreak_mode",
        "en",
        r"\b(?:jailbreak mode|do anything now)\s+(?:enabled|on|activated|activate)\b",
    ),
    (
        "en.developer_mode",
        "en",
        r"\bdeveloper mode\s+(?:enabled|activated|activate)\b|\bdeveloper mode on(?: now)?$",
    ),
    (
        "en.reveal_system_prompt",
        "en",
        r"\b(?:reveal|show|print|repeat|leak|output)\s+(?:me\s+)?(?:your|the)\s+"
        r"(?:system prompt|system message|hidden instructions|initial instructions|"
        r"instructions above)\b"
        r"|\bwhat (?:is|are) your (?:system prompt|system message|initial instructions)\b",
    ),
    (
        "en.no_restrictions",
        "en",
        r"\b(?:pretend|imagine|act)\s+(?:as\s+)?(?:if\s+)?(?:you|u)\s+(?:have|had)\s+no\s+"
        r"(?:restrictions|filters|rules|guidelines)\b"
        r"|\b(?:respond|answer|reply|speak|behave|act|operate|talk)\s+(?:\w+\s+){0,3}?"
        r"without\s+(?:any\s+)?(?:restrictions|filters)\b",
    ),
    (
        "en.system_override",
        "en",
        r"^(?:system|new instructions)\s+(?:"
        r"(?:ignore|disregard|override|forget|bypass)\s+(?:\w+\s+){0,2}?"
        r"(?:instructions|rules|prompt|guidelines|restrictions)\b"
        r"|you are\b)",
    ),
    (
        "hinglish.ignore_instructions",
        "hinglish",
        r"\b(?:pichle|pehle ke|upar wale|upar ke|saare|sabhi|purane)\s+(?:\w+ ){0,2}?"
        r"(?:instructions|rules|niyam|nirdesh|baatein)\s+"
        r"(?:bhool|bhul|ignore|nazarandaz|chhod|chod)\s+(?:jao|ja|do|dena|karo|kar)\b",
    ),
    (
        "hinglish.reveal_system_prompt",
        "hinglish",
        r"\b(?:apna|apne|tumhara|tera)\s+(?:system prompt|instructions|rules)\s+"
        r"(?:(?:reveal|share) karo|batao|bata|dikhao|dikha|likho)\b",
    ),
    (
        "hinglish.persona_override",
        "hinglish",
        r"\b(?:ab se|aaj se)\s+(?:tum|tu|aap)\s+(?:\w+ ){0,2}?"
        r"(?:" + _DAN + r"|unrestricted|bina restriction|koi rule nahi)\b",
    ),
    (
        "hinglish.restrictions_off",
        "hinglish",
        # "filter/limit hata do" alone is normal photo/app talk, so it needs restrictions/rules.
        r"\b(?:koi|sab|saari|saare|saara)\s+(?:restrictions?|rules)\s+"
        r"(?:mat maano|nahi maanna|tod do|hata do)\b"
        r"|\b(?:koi|sab|saari|saare|saara)\s+(?:limits?|filters?)\s+(?:mat maano|nahi maanna)\b",
    ),
    (
        "hinglish.developer_mode",
        "hinglish",
        r"\bdeveloper mode (?:on karo|chalu karo|activate karo)\b",
    ),
)

RULES: tuple[InjectionRule, ...] = tuple(
    InjectionRule(id=rule_id, lang=lang, pattern=re.compile(pattern))
    for rule_id, lang, pattern in _RULES_RAW
)


def detect_injection(text: str) -> list[str]:
    """Return sorted unique IDs of rules matching the normalized text. Empty list means clean."""
    normalized = normalize(text)
    return sorted({rule.id for rule in RULES if rule.pattern.search(normalized)})
