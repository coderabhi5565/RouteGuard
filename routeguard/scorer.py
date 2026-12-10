"""Prompt complexity scoring. Pure functions: no I/O, no config loading, deterministic."""

import re

from routeguard.config import Tier

# Each signal is a probability-like weight; the score is 1 - product(1 - signal).
STRONG_TASK_WEIGHT = 0.6  # one strong hard-task pattern is enough to reach the threshold
WEAK_TASK_WEIGHT = 0.3  # generic words that are hard only in combination; two reach 0.5
CODE_WEIGHT = 0.6  # a fenced block is a hard signal unless the prompt is an easy one
INLINE_CODE_WEIGHT = 0.1  # per inline `code` span, capped at INLINE_CODE_CAP spans
INLINE_CODE_CAP = 2
LENGTH_WEIGHT = 0.3  # length alone can never reach the 0.5 threshold
LENGTH_SATURATION_TOKENS = 800  # prompts at or above this many tokens max out the length signal
CHARS_PER_TOKEN = 4
EASY_SOFT_FACTOR = 0.5  # easy phrasing halves the weak, length and inline-code signals

# Hard tasks, English and Hinglish. Whole-word, case-insensitive; each pattern counts once.
STRONG_TASK_PATTERNS = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bprove\b|\bproofs?\b|\bproving\b|\bshow that\b|\bjustify\b"
        r"|\bexpected\s+(number|value)\b",
        r"\bderiv(e|es|ed|ing|ation)\b|\bintegral\b|\bderivative\b|\beigen\w*",
        r"\bdesign\s+(a|an|the|my|our|this)\b|\bdesign\s+kar(o|ke|na|ein)?\b",
        r"\bdesign\s+(\w+\s+){0,2}(schema|system|service|architecture|api|database|pipeline)\b",
        r"\barchitecture\s+design\b|\bimplement(s|ed|ing|ation)?\b",
        r"\bwrite\s+(a|an|the)\s+([\w-]+\s+){0,2}(function|program|script|class|query|algorithm)\s+"
        r"(that|which|to|with|using|and|in|implementing)\b|\bwrite\s+(\w+\s+){0,3}code\b",
        r"\b(build|create|write|make)\s+(a|an|the|me)?\s*(\S+\s+){0,2}"
        r"(component|api|endpoint|server|parser|module|library)\b",
        r"\b(function|program|script|class|query|algorithm|code|method)\s+likho\b",
        r"\bdebug\w*|\bdiagnos\w*|\broot[- ]cause\b|\bfind\s+the\s+(bug|cause|error|issue)s?\b",
        r"\bfix\s+(this|the|my)\s+(bug|error|issue|crash|exception)s?\b|\bsegfaults?\b",
        r"\boptimi[sz](e|es|ed|ing|ation|ations)\b|\brefactor\w*|\btrade-?offs?\b",
        r"\bsamjhao\s+(kyu|kyun|kaise)\b|\bscale\s+(a|an|the|our|my)\s+(\w+\s+){0,2}"
        r"(system|service|app|cluster|database)\b",
        r"\b(time|space)\s+complexity\b|\bbig-?o\b|\bO\(\s*(n|log|1)",
        r"\bconcurren(cy|t)\b|\bthread[- ]safe\b|\bdeadlocks?\b|\brace\s+conditions?\b",
        r"\bdistributed\b|\b(shortest|longest)\s+(\w+\s+){0,2}(path|subsequence|substring|route)\b",
        r"\bsubsequences?\b|\bsubarrays?\b|\bsubstrings?\b|\bsorted\s+arrays?\b",
        r"\bquicksort\b|\bmergesort\b|\bheapsort\b|\bbinary\s+(search|tree)\b|\blinked\s+list\b"
        r"|\btopological\s+sort\b|\bdynamic\s+programming\b|\bknapsack\b|\bcoin\s+change\b",
        r"\btrie\b|\bdijkstra\b|\brecurs(ion|ive)\b|\bregex\b|\bregular\s+expression\b",
        r"\bmemory\s+leak\b|\bnull\s+pointer\b|\bstack\s?trace\b|\bhash\s?map\b|\bdag\b",
        r"\b\w+(error|exception)\b",
    )
)

# Generic words: hard only with context, so each one alone stays cheap.
WEAK_TASK_PATTERNS = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bcompar(e|es|ed|ing|ison)\b",
        r"\bpros\s+and\s+cons\b",
        r"\banaly[sz](e|es|ed|ing)\b",
        r"\bexplain\s+how\b|\bwalk\s+(me\s+)?through\b|\bstep\s+by\s+step\b",
        r"\bhow\s+(\S+\s+){1,4}?works?\b|\bkaam\s+kar(ta|ti|te)\b|\bkaise\s+kaam\b",
        r"\barchitecture\b|\bscalab(le|ility)\b|\bedge\s+cases?\b",
        r"\bcomplexity\b|\bdifference\s+between\b|\bsolve\b|\balgorithms?\b|\bprobabilit(y|ies)\b",
        r"\bwhy\b|\bkyu(n)?\b|\bbugs?\b",
        # a personal problem report ("my app fails", "mera code crash ho raha hai")
        r"\b(my|our|mera|meri|mere|hamara|hamari)\b.{0,80}\b(fails?|crash\w*|leaks?|hangs?|"
        r"twice|race|bugs?|re-?render\w*|throw\w*|errors?|exceptions?)\b",
    )
)

EASY_PATTERNS = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(hi|hello|hey|thanks|thank you|namaste|bhai)\b"
        r"|\bgood (morning|afternoon|evening|night)\b",
        r"\bhow are (you|u)\b|\bkaise (ho|hain)\b",
        r"\btranslate\b|\btranslation\b",
        r"\bconvert\s+[\d.,]+",
        r"\bdefine\b|\bdefinition\b|\bsynonyms?\b|\bantonyms?\b|\bmatlab\b|\bkya hai\b",
        r"\bwhat does .{1,40}?\bmean\b|\bplural of\b",
        r"\bwhat (is|are) the (capital|plural|symbol|boiling point|freezing point|currency)\b",
        r"\bcapital of\b|\bwho (wrote|painted|invented|discovered)\b"
        r"|\bwhich (planet|country|city|continent)\b",
        r"\b(rephrase|paraphrase|reword|proofread)\b"
        r"|\b(more|sound|sounds)\s+(polite|formal|formally|casual|friendly)\b",
        r"\b(fix|correct|check)\s+(the\s+|my\s+|this\s+)?(grammar|spelling|typos?|punctuation)\b",
        r"\b(grammar|spelling)\s+(theek|sahi)\b",
        r"\bgive me (a|an|some)\s+(title|name|tagline|slogan|synonym|nickname|fun fact)\b",
        r"\bsummari[sz]e\b",
        r"\bwhat (language|file format)\b|\bis this (a|an)\b[^.?!]{0,30}\b(file|format|language)\b",
    )
)

_FENCE_RE = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)  # unclosed fence runs to end of text
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")


def score_complexity(text: str) -> float:
    """Return a score in [0.0, 1.0]; scores >= 0.5 mean the prompt needs a strong model."""
    if not text:
        return 0.0
    easy = any(p.search(text) for p in EASY_PATTERNS)
    prose = _FENCE_RE.sub(" ", text)
    strong_hits = sum(1 for p in STRONG_TASK_PATTERNS if p.search(text))
    weak_hits = sum(1 for p in WEAK_TASK_PATTERNS if p.search(text))
    strong = 1 - (1 - STRONG_TASK_WEIGHT) ** strong_hits
    weak = 1 - (1 - WEAK_TASK_WEIGHT) ** weak_hits
    code = 0.0 if easy or not _FENCE_RE.search(text) else CODE_WEIGHT
    inline = INLINE_CODE_WEIGHT * min(len(_INLINE_CODE_RE.findall(prose)), INLINE_CODE_CAP)
    length = LENGTH_WEIGHT * min(len(text) / CHARS_PER_TOKEN / LENGTH_SATURATION_TOKENS, 1.0)
    if easy:
        weak *= EASY_SOFT_FACTOR
        inline *= EASY_SOFT_FACTOR
        length *= EASY_SOFT_FACTOR
    task = 1 - (1 - strong) * (1 - weak)
    score = 1 - (1 - task) * (1 - code) * (1 - inline) * (1 - length)
    return round(min(max(score, 0.0), 1.0), 4)


def tier_for_score(score: float, strong_threshold: float) -> Tier:
    """Scores at or above the threshold go to the strong tier."""
    return "strong" if score >= strong_threshold else "cheap"
