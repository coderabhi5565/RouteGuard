# Phase 2: guardrails

Phase 2 adds three checks around every chat request:

1. **Input PII guard.** Before a prompt leaves the gateway, emails, phone numbers
   (including Indian formats) and card numbers are found and either **redacted**
   (replaced with `[EMAIL_1]`, `[PHONE_1]`, `[CARD_1]`) or **blocked**
   (the request is rejected). You choose per gateway key.
2. **Prompt-injection guard.** A fast, rule-based check for attempts like
   "ignore all previous instructions" or "pichle saare instructions bhool jao".
   It either **blocks** the request or only **flags** it in the log.
3. **Output guard.** If the model's reply contains any value that was redacted
   from the prompt, the reply is withheld.

Every decision is logged as a guard type and an action only, never the matched text.

## How a request flows now

```
client -> auth -> rate limit -> parse
       -> injection check (user/tool messages, original text)
       -> PII check (all messages) -> redact or block
       -> gateway (routing, cache, providers) sees ONLY the redacted request
       -> output guard checks the reply for redacted values
       -> client
```

Because the gateway only ever receives the redacted request, raw PII never reaches
a provider, the cache key, or Redis.

## Files and why they exist

| File | What it does | Why |
|---|---|---|
| `routeguard/guards/types.py` | Shared types: a PII match, and a guard decision (type, action, count). | A decision has no field for matched text, so logging one can't leak data. |
| `routeguard/guards/pii.py` | Finds emails, phone numbers and card numbers; replaces them with placeholders; normalises values so `+91 98765 43210` and `9876543210` compare equal. | Indian mobile (10 digits starting 6-9, optional +91/0, spaces, hyphens or dots, any grouping), Indian landlines (`011-23456789`), international numbers, Devanagari digits. Cards must pass the Luhn checksum, so order IDs are not flagged. The same value gets the same placeholder in every message. |
| `routeguard/guards/injection.py` | 23 regex rules (13 English, 10 Hinglish). First the text is lowercased and unicode-normalised. Zero-width characters are removed, leetspeak (`1gn0re`) is undone, Cyrillic/Greek look-alike letters become Latin ones, and spelled-out letters (`I g n o r e`) are joined. | Each rule needs an attack verb plus a target ("ignore" + "all previous instructions"), so normal messages like "ignore the typos" or "how do I turn on developer mode on Android?" are not flagged. |
| `routeguard/guards/input_guard.py` | Runs both checks on a request and returns the redacted copy, the decisions, and the protected values (kept in memory for the output guard only). PII is scanned in message text, message `name`, and assistant tool-call arguments. | One function holds the whole input policy. The original request object is never changed. Tool-call arguments stay valid JSON after redaction. |
| `routeguard/guards/output_guard.py` | Counts protected values that reappear in a reply; replaces the reply; watches a stream chunk by chunk. | See "Output blocking" below. |
| `routeguard/storage/models.py` (`GuardEvent`) and `routeguard/storage/postgres.py` (`guard_events` table) | One row per decision: request id, client, guard, action, count. | "Every guard decision is logged." The request id links it to the request log row. |
| `routeguard/api/chat.py` | Runs the guards for each request, writes guard events, adds an `x-request-id` header. | A failed guard-event write is logged as a warning and never fails the request. |
| `routeguard/stats.py`, `routeguard/api/stats.py`, dashboard | `/stats` now has a `guards` section (counts by guard and action); blocked requests count as client errors. | So you can see how often guards fire. |
| `config.yaml` → `guardrails:` | `enabled`, `pii_action` (redact / block), `injection_action` (block / flag), with overrides per client under `clients:`. | Different apps can have different policies. |

### Per-key configuration example

```yaml
guardrails:
  enabled: true
  pii_action: redact
  injection_action: block
clients:
  support-bot:          # the client name from ROUTEGUARD_KEYS
    pii_action: block   # this app must never send personal data
  internal-tools:
    injection_action: flag
```

## What the client sees

| Situation | Response |
|---|---|
| PII found, action `redact` | Normal `200`. The model saw placeholders instead of the real values. |
| PII found, action `block` | `400`, code `pii_blocked`. No provider is called. |
| Injection found, action `block` | `400`, code `prompt_injection`. No provider is called. |
| Injection found, action `flag` | Normal `200`; a guard event with action `flag` is logged. |
| Reply contains a redacted value | `200` with the content replaced by a short notice and `finish_reason: "content_filter"`, which is how OpenAI itself reports filtered content, so client libraries handle it. |

## Output blocking

- **Normal responses and cache hits:** the whole reply is checked before it is returned.
- **Streaming:** text that could be the start of a protected value (a trailing run
  of digits, or an email-like word) is held back for a moment, up to 80 characters.
  It is released once it is clearly safe. If a protected value appears, nothing more
  is sent and the stream ends with a `content_filter` chunk and `[DONE]`. So not even
  the first digits of a protected phone number reach the client.

## Known limits

- **Rule-based, not a model.** The injection guard catches known phrasings in
  English and Hinglish. On the blind eval set (v2, written without seeing the rules)
  it caught **10 of 20** injection attempts, and flagged 0 of 20 clean messages
  (see the Phase 3 docs and README). A determined attacker can paraphrase around it.
  It is a fast first layer, not a complete defence.
- **Borderline cases.** A 10-digit number starting with 6-9 (for example some
  courier tracking numbers) looks exactly like an Indian mobile number and is
  redacted. "Act as Dan, an AI tutor" is flagged, because it matches the "DAN"
  jailbreak pattern.
- The cache stores the provider's reply before the output guard runs. Every
  reply, cached or not, is checked on the way out, so no leak is served, but a
  leaking reply can sit in Redis until its TTL expires.
- Fields other than message text, `name` and tool-call arguments (for example
  `response_format` schemas) are not scanned.

## Changes after the Phase 2 review

A Sonnet reviewer probed the guards and found real gaps. They were fixed, each in
its own commit:

- PII in message `name` and tool-call arguments was not redacted. Now it is.
- Phones with dots or odd grouping, cards with dots or double spaces, and
  Devanagari digits were missed. Now they are found.
- Split phone numbers in streams leaked their first digits. Now they are held back.
- The injection guard missed paraphrases, look-alike letters and common Hinglish
  forms, and flagged some normal sentences ("ignore previous instructions in the
  user manual"). The rule set was broadened and benign-tail exclusions were added.
