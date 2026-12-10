"""OpenAI-compatible request types. Unknown fields are kept so they pass through to providers."""

from typing import Any

from pydantic import BaseModel, ConfigDict

# Request fields that change the completion. All of them go into the cache key.
SAMPLING_FIELDS = (
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "n",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "response_format",
    "tools",
    "tool_choice",
)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[ChatMessage]
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stream: bool = False

    def sampling_params(self) -> dict[str, Any]:
        data = self.model_dump(exclude_none=True)
        return {k: data[k] for k in SAMPLING_FIELDS if k in data}

    def prompt_text(self) -> str:
        """All message text joined, used by the complexity scorer. Never logged."""
        parts: list[str] = []
        for m in self.messages:
            if isinstance(m.content, str):
                parts.append(m.content)
            elif isinstance(m.content, list):
                parts.extend(p.get("text", "") for p in m.content if isinstance(p, dict))
        return "\n".join(parts)

    def provider_payload(self, model: str) -> dict[str, Any]:
        """Body to send upstream: the client's request with the model swapped for the real one."""
        body = self.model_dump(exclude_none=True)
        body["model"] = model
        return body
