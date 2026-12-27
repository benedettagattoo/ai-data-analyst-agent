"""Provider-independent interface for LLM communication."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .schemas import LLMRequest, LLMResponse


@runtime_checkable
class LLMClient(Protocol):
    """A single, bounded chat completion call.

    Implementations must not execute tools, keep conversation memory, stream
    responses, or send application data (such as dataset contents) unless the
    caller explicitly includes it in ``request.messages``.
    """

    def complete(self, request: LLMRequest) -> LLMResponse: ...
