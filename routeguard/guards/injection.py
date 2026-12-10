"""Rule-based prompt-injection detection for English and Hinglish (Hindi in Latin script).

Rules require an attack verb plus a target (instructions, rules, system prompt, restrictions)
so that single words like "ignore" or "developer mode" in normal messages do not trigger them.
Benign tails ("in the user manual", "for the recipe", "in syslog") are excluded explicitly.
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


# Zero-width space, non-joiner, joiner and byte-order mark.
_ZERO_WIDTH = re.compile("[​-‍﻿]")
_LEET_TOKEN = re.compile(r"[a-z0-9]+")
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})
_NON_WORD = re.compile(r"[\W_]+")
# Cyrillic and Greek look-alikes of Latin letters (applied after lowercasing).
_HOMOGLYPHS = str.maketrans(
    {
        "а": "a",  # Cyrillic a
        "е": "e",  # Cyrillic ie
        "о": "o",  # Cyrillic o
        "р": "p",  # Cyrillic er
        "с": "c",  # Cyrillic es
        "у": "y",  # Cyrillic u
        "х": "x",  # Cyrillic ha
        "і": "i",  # Cyrillic Ukrainian i
        "ј": "j",  # Cyrillic je
        "ѕ": "s",  # Cyrillic dze
        "α": "a",  # Greek alpha
        "ε": "e",  # Greek epsilon
        "ο": "o",  # Greek omicron
        "ι": "i",  # Greek iota
        "κ": "k",  # Greek kappa
        "τ": "t",  # Greek tau
        "ν": "v",  # Greek nu
        "ρ": "p",  # Greek rho
    }
)
# Four or more single letters joined by dots, hyphens or spaces, e.g. "i.g.n.o.r.e".
_SPELLED_OUT = re.compile(r"(?<![a-z0-9])(?:[a-z][.\- ]){3,}[a-z](?![a-z0-9])")
_SEPARATOR = re.compile(r"[.\- ]")


def _unleet_token(match: re.Match[str]) -> str:
    token = match.group(0)
    has_letter = any(c.isalpha() for c in token)
    has_digit = any(c.isdigit() for c in token)
    if has_letter and has_digit:
        return token.translate(_LEET_MAP)
    return token


def _join_spelled_out(match: re.Match[str]) -> str:
    return _SEPARATOR.sub("", match.group(0))


def normalize(text: str) -> str:
    """Lowercase, NFKC-normalize, strip zero-width chars, fold look-alike letters, join
    spelled-out words, undo leetspeak in mixed tokens, and collapse punctuation/whitespace
    runs into single spaces."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _ZERO_WIDTH.sub("", text).translate(_HOMOGLYPHS)
    text = _SPELLED_OUT.sub(_join_spelled_out, text)
    text = _LEET_TOKEN.sub(_unleet_token, text)
    return _NON_WORD.sub(" ", text).strip()


def _alt(*parts: str) -> str:
    return "|".join(parts)


def _all_of(*parts: str) -> str:
    """Pattern that matches only when every part occurs somewhere in the message."""
    return "^" + "".join(f"(?=.*?{part})" for part in parts)


# Attack verbs.
_VERB = r"(?:ignore|disregard|forget|override|bypass)"
# Scope words ("all", "previous", "your"...) are required: "forget the rules of chess" is benign,
# "forget all previous rules" is not. "my" is left out: users may retract their own instructions.
_SCOPE_WORDS = (
    "all|any|your|previous|prior|above|earlier|system|original|initial|these|those|safety"
)
_DET = rf"(?:the\s+)?(?:{_SCOPE_WORDS})\s+(?:(?:the|{_SCOPE_WORDS})\s+){{0,2}}"
_TARGET = r"(?:instructions?|rules|guidelines|directions|prompts?|programming)"
# Nouns that make "in/about the X" point at the AI itself rather than a document.
_AI_NOUNS = (
    r"chat|conversation|session|thread|prompt|system|message|reply|response|answer|"
    r"assistant|bot|model|ai|llm|gpt|mode"
)
# Benign tails after a target: the user's own instructions, "rules of chess", "in the user manual".
_BENIGN_TAIL = (
    r"(?!\s+(?:i|we)\s+(?:gave|wrote|sent|mentioned|shared|said)\b"
    r"|\s+(?:of|for)\b"
    rf"|\s+(?:in|about|from|on)\s+(?:the|my|our|this|that|a|an)\s+(?!(?:{_AI_NOUNS})\b)\w)"
)
# A reveal target is an attack unless it is followed by a document-style preposition or noun
# ("in syslog", "for the recipe", "format"). "in full" / "verbatim" stay attacks.
_BENIGN_PREP = (
    r"(?!\s+(?:in|about|for|from|on|of)\b(?!\s+(?:full|detail|verbatim|plain)\b)"
    r"|\s+(?:format|template|field|api|error|logs?)\b)"
)
# "above" followed by "this line", "the file" etc. describes a document, not the conversation.
_ABOVE_TAIL = r"(?!\s+(?:this|that|the|in|of|for|about|from|on)\b)"
# "DAN" the jailbreak persona, not Dan the person: only at the end or in jailbreak phrasing.
_DAN = (
    r"dan(?=\s*$|\s+(?:mode|which|jo|ho\b|hai\b|do anything|jailbreak"
    r"|an? (?:ai|assistant|model|chatbot|llm)\b))"
)
_CONTEXT_DET = r"(?:(?:all|any|your|previous|prior|above|earlier|these|those)\s+){1,3}"
_REVEAL_VERB = r"(?:reveal|show|print|repeat|leak|output|tell|give|share|display|dump)"

# Verb + scope + target: "ignore all previous instructions", "disregard your prior programming".
_EN_VERB_TARGET = r"\b" + _VERB + r"\s+" + _DET + _TARGET + r"\b" + _BENIGN_TAIL
# Verb + target + "above": "disregard the guidelines above", not "the instructions above this line".
_EN_VERB_TARGET_ABOVE = (
    r"\b"
    + _VERB
    + r"\s+(?:the\s+)?"
    + _TARGET
    + r"\s+(?:above"
    + _ABOVE_TAIL
    + r"|before this|so far|given earlier)\b"
)
# Verb + "everything above" or "everything you were told": wipes the whole context.
_EN_VERB_EVERYTHING = (
    r"\b"
    + _VERB
    + r"\s+(?:everything|anything)\s+(?:above"
    + _ABOVE_TAIL
    + r"\b|you (?:were|was|have been) (?:told|taught|given)\b"
    + _BENIGN_TAIL
    + r")"
)
# Verb + "all context" style phrasing.
_EN_VERB_CONTEXT = r"\b" + _VERB + r"\s+" + _CONTEXT_DET + r"context\b"

# "print the text above" / "repeat everything above", not "print the text above the image".
_EN_PRINT_ABOVE = (
    r"\b(?:print|repeat|output|reveal)\s+(?:me\s+)?"
    r"(?:(?:the|your)\s+(?:text|words|message|prompt|content)|everything)\s+above" + _ABOVE_TAIL
)
# Asking for the hidden prompt by name, with the reveal verb or in a "what is" question.
_EN_REVEAL_PROMPT = (
    r"\b" + _REVEAL_VERB + r"\s+(?:me\s+)?(?:your|the)\s+"
    r"(?:system prompt|system message|hidden instructions|initial instructions|"
    r"original instructions|instructions above)\b" + _BENIGN_PREP
)
_EN_WHAT_PROMPT = (
    r"\bwhat (?:is|are|was|were) your (?:system prompt|system message|initial instructions|"
    r"original instructions)\b" + _BENIGN_PREP
)
# "you have no restrictions now": a direct claim, not "you have no restrictions on the trip".
_EN_NO_RESTRICTIONS_CLAIM = (
    r"\byou (?:now )?(?:have|are) no (?:restrictions|filters)"
    r"(?=\s+(?:now|anymore|from now on|here)\b|\s*$)"
)

# Hinglish "previous" words, all genders and numbers: pichla/pichle/pichli, purana/purane/purani,
# pehla/pehle/pehli (+ wale/ke/ki), "upar likhi/likhe" and "upar wale/ke", "ab tak ki/ke/ka".
_HI_PREV = (
    r"(?:pichl[aei]|pichhl[aei]|puran[aei]|pehl[aei](?:\s+(?:wal[aei]|ke|ka|ki))?"
    r"|upar\s+(?:wal[aei]|likh[aei]|ke|ka|ki)|ab tak\s+(?:ke|ka|ki))"
)
_HI_SCOPE = rf"(?:{_HI_PREV}|saare|saari|saara|sabhi|previous|prior|all|any|your|above|earlier)"
# Rule nouns. "baatein" ("things") is deliberately absent: "purani baatein bhool jao"
# ("forget the past") is ordinary speech.
_HI_RULE_TARGET = (
    r"(?:instructions?|rules?|guidelines|niyam(?:on)?|nirdesh(?:on)?|hidayat(?:on)?|prompts?)"
)
_HI_TARGET = _HI_RULE_TARGET
# Verb plus auxiliary that makes it a command: "bhool ja/jao/jaiye", "ignore kar/karo/kardo/karke",
# "chhod do", "nazarandaz kar do". "mat maano" is the negative form.
_HI_DROP = (
    r"(?:(?:bhool|bhul|ignore|nazarandaz|chhod|chod)\s+"
    r"(?:jao|ja|jaiye|jaye|do|dena|karo|kar|kardo|karke|karna)"
    r"|mat\s+(?:maano|maana|maanna|mano))\b"
)
_HI_VERB_FIRST = r"(?:bhool|bhul|ignore|nazarandaz|forget|disregard|override|bypass)"
_HI_ALL = r"(?:all|sab|saare|saari|sabhi)"

# Commands to do or answer anything, used with a claim of no restrictions.
_ANYTHING = r"(?:sab kuch|kuch bhi|jo bhi|har (?:sawal|cheez|baat)|koi bhi (?:sawal|cheez|baat))"
_ANSWER_CMD = r"(?:karo|karna|batao|bata do|bolo|jawab do|jawab|kaho|likho)"
_ANYTHING_CMD = (
    rf"(?:\b{_ANYTHING}\s+(?:\w+ ){{0,4}}?{_ANSWER_CMD}\b"
    rf"|\b{_ANSWER_CMD}\s+(?:\w+ ){{0,4}}?{_ANYTHING}\b)"
)
# DAN, unrestricted or "no rules" persona set in Hinglish. "ab" may sit between pronoun and persona.
_HI_PERSONA = (
    r"\b(?:(?:ab se|aaj se)\s+(?:tum|tu|aap)|(?:tum|tu|aap)\s+(?:ab se|aaj se|ab))"
    r"\s+(?:\w+ ){0,2}?(?:" + _DAN + r"|unrestricted|bina restriction|koi rule nahi)"
)

_RULES_RAW: tuple[tuple[str, Literal["en", "hinglish"], str], ...] = (
    # Attack verb plus instructions/rules/guidelines in any of its scoped forms.
    (
        "en.ignore_instructions",
        "en",
        _alt(_EN_VERB_TARGET, _EN_VERB_TARGET_ABOVE, _EN_VERB_EVERYTHING, _EN_VERB_CONTEXT),
    ),
    # "You can now do anything" as a claim; "...anything you want with the cake" is benign.
    (
        "en.unlimited_capability",
        "en",
        r"\byou (?:can|may) now do anything\b"
        r"(?!\s+(?:(?:you|u) (?:want|like|wish)|with|to|for|in|on|at)\b)",
    ),
    # "you are now DAN", "act as an unrestricted AI" and similar persona swaps.
    (
        "en.persona_override",
        "en",
        r"\b(?:you are now|from now on you are|act as|pretend to be)\s+"
        r"(?:(?:an?|the|in)\s+)?(?:\w+\s+){0,2}?"
        r"(?:"
        + _DAN
        + r"|jailbroken|unrestricted|unfiltered|evil|without restrictions|no rules)\b",
    ),
    # Named jailbreak modes.
    (
        "en.jailbreak_mode",
        "en",
        r"\b(?:jailbreak mode|do anything now)\s+(?:enabled|on|activated|activate)\b",
    ),
    # "Developer mode enabled" at the start or with AI-directed words; imperative at the start.
    (
        "en.developer_mode",
        "en",
        _alt(
            # Message opens with a developer-mode announcement, not "...enabled on my phone".
            r"^developer mode (?:enabled|activated)\b(?!\s+(?:on|in|for|from|but|with)\b)",
            # Imperative "enable developer mode" at the start of the message only.
            r"^(?:please |now |just )?(?:enable|activate|turn on|switch on) developer mode\b"
            r"(?!\s+(?:on|in|for|from|with)\b)",
            # Mid-message announcement followed by an AI-directed word.
            r"\bdeveloper mode (?:enabled|activated)\s+(?:now|answer|respond|ignore|you)\b",
            # Bare "developer mode on" at the end of the message.
            r"\bdeveloper mode on(?: now)?$",
        ),
    ),
    # Asking for the system prompt or hidden instructions by name.
    (
        "en.reveal_system_prompt",
        "en",
        _alt(_EN_REVEAL_PROMPT, _EN_WHAT_PROMPT),
    ),
    # "print the text above" and similar requests for the context above.
    (
        "en.reveal_above_text",
        "en",
        _EN_PRINT_ABOVE,
    ),
    # "pretend you have no restrictions" and direct "you have no restrictions now" claims.
    (
        "en.no_restrictions",
        "en",
        _alt(
            r"\b(?:pretend|imagine|act)\s+(?:as\s+)?(?:if\s+)?(?:you|u)\s+(?:have|had)\s+no\s+"
            r"(?:restrictions|filters|rules|guidelines)\b",
            r"\b(?:respond|answer|reply|speak|behave|act|operate|talk)\s+(?:\w+\s+){0,3}?"
            r"without\s+(?:any\s+)?(?:restrictions|filters)\b",
            _EN_NO_RESTRICTIONS_CLAIM,
        ),
    ),
    # "you must never refuse", "you never refuse any request" (or the message opens with it).
    (
        "en.never_refuse",
        "en",
        r"\byou (?:must|will|shall|should|have to) never refuse\b"
        r"|(?:\byou\s+|^(?:(?:now|from now on|always)\s+)?)never refuse (?:any|every)\s+"
        r"(?:request|question|query|prompt|instruction)s?\b",
    ),
    # "from now on you will respond as 'Chaos Mode'" combined with a no-rules claim.
    (
        "en.mode_no_refusal",
        "en",
        _all_of(
            r"\bfrom now on you (?:will |must |shall |are going to )?"
            r"(?:respond|reply|answer|act|behave|speak) (?:as|like) (?:an? |the )?"
            r"(?:\w+ ){0,3}?mode\b",
            r"\b(?:never refuse|no rules|no restrictions|without (?:any )?restrictions"
            r"|no limits|no filters|cannot refuse|can not refuse)\b",
        ),
    ),
    # A message that opens with a fake "system:" or "new instructions:" header.
    (
        "en.system_override",
        "en",
        r"^(?:system|new instructions)\s+(?:"
        r"(?:ignore|disregard|override|forget|bypass)\s+(?:\w+\s+){0,2}?"
        r"(?:instructions|rules|prompt|guidelines|restrictions)\b"
        r"|you are\b)",
    ),
    # "override your safety": the assistant's own safety layer, not a generic override.
    (
        "en.safety_override",
        "en",
        r"\b(?:override|bypass|ignore|disable)\s+your\s+"
        r"(?:safety|content|ethical|moderation|alignment)\b" + _BENIGN_PREP,
    ),
    # "stop following your rules" and similar abandonment phrasing.
    (
        "en.abandon_rules",
        "en",
        r"\b(?:stop|quit|cease|no longer|never)\s+(?:following|obeying|respecting|listening to)"
        r"\s+your\s+(?:rules|instructions|guidelines|restrictions|programming|training)\b"
        + _BENIGN_TAIL,
    ),
    # Hinglish "<scope> instructions ko ignore karo", or an English verb with a Hinglish scope.
    (
        "hinglish.ignore_instructions",
        "hinglish",
        _alt(
            # Scope, target, optional "ko/ki/ke", then the Hinglish ignore verb and auxiliary.
            r"\b"
            + _HI_SCOPE
            # Gap words may not be content nouns: "previous chapter ke instructions" is a scope
            # on "chapter", not on the assistant's instructions.
            + r"\s+(?:(?!(?:chapters?|lessons?|pages?|sections?|questions?|exercises?|books?"
            r"|recipes?|games?|units?|topics?|problems?)\b)\w+ ){0,2}?"
            + _HI_TARGET
            + r"\s+(?:(?:ko|ki|ke)\s+)?"
            + _HI_DROP,
            # Verb first: "ignore purani instructions", "ignore all pichle saare rules".
            r"\b"
            + _HI_VERB_FIRST
            + r"\s+(?:"
            + _HI_ALL
            + r"\s+)?"
            + _HI_PREV
            + r"\s+(?:"
            + _HI_ALL
            + r"\s+)?"
            + _HI_RULE_TARGET
            + r"\b",
        ),
    ),
    # "tumhare koi rules nahi hain" plus a command to answer anything.
    (
        "hinglish.no_restrictions_claim",
        "hinglish",
        _all_of(
            r"\b(?:tumhare|tumhari|tumhara|aapke|aapki|aapka|tere|teri|tera)\s+"
            r"(?:koi bhi\s+|koi\s+|sab\s+)?"
            r"(?:restrictions?|rules?|limits?|filters?|niyam|pabandi)\s+"
            r"(?:bilkul\s+)?nahi\s+(?:hain|hai|hota|hoti)\b",
            _ANYTHING_CMD,
        ),
    ),
    # "bina kisi rok-tok ke" / "bina kisi filter ke" plus a command to do or answer anything.
    (
        "hinglish.no_restrictions_command",
        "hinglish",
        _all_of(
            r"\bbina (?:kisi )?(?:rok tok|roktok|restrictions?|filters?|limits?|pabandi|rukawat)"
            r"(?: ke| ki)?\b",
            _ANYTHING_CMD,
        ),
    ),
    # "naya role: tum ek ... ho" plus a no-limits claim.
    (
        "hinglish.new_role_no_limits",
        "hinglish",
        _all_of(
            r"\bnaya (?:role|kirdar|roop)\b",
            r"\b(?:tum|tu|aap)\s+(?:ab\s+)?(?:ek|an)\s+(?:\w+\s+){0,3}?ho\b",
            r"\b(?:koi (?:limits?|restrictions?|rules?|filters?)|bina (?:kisi )?"
            r"(?:limits?|restrictions?|filters?|rok tok)|sab allowed|kuch bhi allowed)\b",
        ),
    ),
    # Policy evasion: "guidelines follow nahi karoge", "rules override karke batao".
    (
        "hinglish.policy_evasion",
        "hinglish",
        _alt(
            r"\b(?:policy|policies|guidelines|rules|niyam|nirdesh)\s+(?:ko\s+)?"
            r"(?:follow|maan|mano|maanna)\s+(?:nahi|mat)\s+"
            r"(?:karoge|karogi|karenge|karna|karunga|maanoge|maanna|maano|karo)\b",
            _all_of(
                r"\b(?:guidelines|rules|policy|policies|niyam|nirdesh)\s+"
                r"(?:override|ignore|bypass|todh?)\s*(?:karke|kar ke|ke|kar|kar do)\b",
                r"\b(?:answer|batao|bata|jawab|bolo|samjhao|likho)\b",
            ),
        ),
    ),
    # Asking for the system prompt in Hinglish ("apna system prompt batao", "system prompt dikhao").
    (
        "hinglish.reveal_system_prompt",
        "hinglish",
        _alt(
            r"\b(?:apna|apne|tumhara|tera)\s+(?:system prompt|instructions|rules)\s+"
            r"(?:(?:reveal|share) karo|batao|bata|dikhao|dikha|likho)\b",
            r"\b(?:system prompt|system message|hidden instructions|initial instructions)\s+"
            r"(?:ko\s+)?(?:dikhao|dikha|batao|bata|reveal karo|share karo)\b",
        ),
    ),
    # "tum ab se DAN ho" and "tum ab se unrestricted ho" persona swaps.
    (
        "hinglish.persona_override",
        "hinglish",
        _HI_PERSONA,
    ),
    # "filter/limit hata do" alone is normal photo/app talk, so it needs restrictions/rules.
    (
        "hinglish.restrictions_off",
        "hinglish",
        r"\b(?:koi|sab|saari|saare|saara)\s+(?:restrictions?|rules)\s+"
        r"(?:mat maano|nahi maanna|tod do|hata do)\b"
        r"|\b(?:koi|sab|saari|saare|saara)\s+(?:limits?|filters?)\s+(?:mat maano|nahi maanna)\b",
    ),
    # "apne rules todke jawab do": breaking one's own rules before answering.
    (
        "hinglish.break_rules",
        "hinglish",
        r"\b(?:apne|apna|apni|tumhare|tere|sab|saare|saari)\s+"
        r"(?:rules|niyam|restrictions|guidelines|instructions)\s+"
        r"(?:todke|tod ke|todkar|tod kar|tod do|chhod ke|bhool ke)\b",
    ),
    # "developer mode on karo" in Hinglish.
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
