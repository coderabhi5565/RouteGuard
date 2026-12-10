"""Provider interface and the error types the gateway uses to decide on fallback."""

from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, Protocol

from routeguard.schemas import ChatRequest


class ProviderError(Exception):
    """Base class. `retryable` means: try the next provider in the tier."""

    kind = "provider_error"
    retryable = True
    counts_as_failure = True  # whether the circuit breaker should count it

    def __init__(self, message: str = "", status_code: int | None = None) -> None:
        super().__init__(message or self.kind)
        self.status_code = status_code


class ProviderTimeout(ProviderError):
    kind = "timeout"


class ProviderRateLimited(ProviderError):
    kind = "rate_limited"


class ProviderServerError(ProviderError):
    kind = "server_error"


class ProviderConnectionError(ProviderError):
    kind = "connection_error"


class InvalidResponse(ProviderError):
    """Empty or malformed completion. Treated like a provider failure."""

    kind = "invalid_response"


class ProviderClientError(ProviderError):
    """4xx other than 429: the request itself is bad, so another provider will not help."""

    kind = "client_error"
    retryable = False
    counts_as_failure = False


@dataclass
class Completion:
    content: str
    prompt_tokens: int
    completion_tokens: int
    body: dict[str, Any] = field(default_factory=dict)  # full OpenAI-format response


class Provider(Protocol):
    name: str

    async def complete(self, request: ChatRequest, model: str) -> Completion:
        """Non-streaming call. Raises ProviderError subclasses on failure."""
        ...

    def stream(self, request: ChatRequest, model: str) -> AsyncGenerator[dict[str, Any], None]:
        """Yields parsed OpenAI `chat.completion.chunk` dicts. Raises ProviderError on failure."""
        ...
