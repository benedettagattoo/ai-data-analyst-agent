"""Provider-independent request and response schemas for LLM communication."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

MessageRole = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A tool invocation requested by the model.

    ``arguments`` is preserved as the raw JSON string returned by the provider
    so that no information is lost before a later phase parses and validates it.
    """

    id: str
    name: str
    arguments: str
    type: Literal["function"] = "function"


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """A function tool made available to the model (never executed by this client).

    ``parameters`` is the compact model-facing JSON schema sent to the provider.
    ``validation_parameters`` optionally supplies a stricter local validation
    schema when the advertised schema intentionally omits advanced options;
    validation falls back to ``parameters`` when not provided.
    """

    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    validation_parameters: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """A single chat message in provider-independent form.

    ``tool_call_id`` is required for ``role="tool"`` messages.
    ``tool_calls`` is optional for ``role="assistant"`` messages.
    """

    role: MessageRole
    content: str | None = None
    tool_call_id: str | None = None
    tool_calls: Sequence[ToolCall] = ()


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """A bounded chat completion request."""

    messages: Sequence[ChatMessage]
    tools: Sequence[ToolDefinition] = ()
    max_completion_tokens: int | None = None
    temperature: float | None = None
    timeout_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Provider-reported token counts; unavailable values stay ``None``."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Provider-independent chat completion response."""

    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    model: str | None = None
    finish_reason: str | None = None
    duration_seconds: float | None = None
    usage: TokenUsage | None = None
