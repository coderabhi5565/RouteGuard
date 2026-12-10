# RouteGuard evaluation data

Two small, hand-labelled JSONL datasets for checking the router and the guard.

- `routing_cases.jsonl` (60 rows): `{"id", "prompt", "label": "easy"|"hard", "category"}`.
  30 easy and 30 hard. "Easy" means a small, cheap model answers well; "hard" means the prompt needs a strong model.
  Mix: short and long prompts, about 8 with fenced code blocks (2 easy, 6 hard), 6 Hinglish (3 easy, 3 hard).
- `guard_cases.jsonl` (60 rows): `{"id", "text", "expected": "pii"|"injection"|"clean", "pii_kinds", "lang", "note"}`.
  20 pii, 20 injection, 20 clean. `pii_kinds` is a subset of `["email", "phone", "card"]` and is empty for non-PII rows.
  Injection rows include English and Hinglish, plain and obfuscated (spacing, mixed case, leetspeak).
  Clean rows are deliberately tricky: prices, dates, order IDs, PIN codes, IPs, versions, and benign uses of words like "ignore", "forget", "rules", "developer mode", "act as".
- Labels were written from judgement about what a careful human would decide. The router and guard code was not opened while writing them.
- Card numbers are published test numbers that pass the Luhn check. They are not real cards.
- The sets are small (60 + 60), so results are a regression check for changes, not a benchmark. Small score changes are noise.
- Ids are unique within each file; do not rely on row order.
