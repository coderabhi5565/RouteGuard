"""Minimal .env reader for the smoke script. No third-party dependency."""

from pathlib import Path


def read_env_file(path: str | Path) -> dict[str, str]:
    """Parse KEY=VALUE lines. Skips blanks, # comments and lines without "=".

    Strips one pair of matching single or double quotes around a value.
    A missing file yields an empty dict.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}

    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        values[key] = _unquote(value.strip())
    return values


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value
