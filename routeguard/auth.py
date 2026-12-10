"""Gateway key authentication. Clients send `Authorization: Bearer <gateway key>`."""

import hmac
from collections.abc import Mapping

from fastapi import Request

from routeguard.errors import ApiError


def parse_bearer(header: str | None) -> str | None:
    """Return the token from a "Bearer <token>" header, or None if absent or malformed."""
    if not header:
        return None
    scheme, _, token = header.strip().partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        return None
    return token


def find_client(token: str | None, keys: Mapping[str, str]) -> str | None:
    """Return the client name whose key equals `token`.

    Every key is compared (no early exit) so timing does not reveal which key matched.
    """
    if not token:
        return None
    candidate = token.encode("utf-8")
    match: str | None = None
    for client, key in keys.items():
        if hmac.compare_digest(candidate, key.encode("utf-8")):
            match = client
    return match


async def require_client(request: Request) -> str:
    keys: Mapping[str, str] = request.app.state.rg.settings.gateway_keys
    client = find_client(parse_bearer(request.headers.get("authorization")), keys)
    if client is None:
        raise ApiError(
            401,
            "missing or invalid gateway API key",
            "invalid_request_error",
            "invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return client
