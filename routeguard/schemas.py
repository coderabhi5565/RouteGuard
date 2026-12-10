"""OpenAI-compatible request types. Unknown fields are kept so they pass through to providers."""

from typing import Any

from pydantic import BaseModel, ConfigDict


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
