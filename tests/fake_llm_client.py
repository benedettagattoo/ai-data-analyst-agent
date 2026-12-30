"""Deterministic, offline scripted LLM client for Phase 3 orchestration tests.

Implements the provider-independent ``LLMClient`` protocol without any network
access, credentials or ``.env`` reads. Every test supplies the exact sequence of
responses or controlled exceptions the agent should see.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from src.ai.schemas import LLMRequest, LLMResponse, TokenUsage, ToolCall


@dataclass(frozen=True, slots=True)
class ScriptedStep:
    response: LLMResponse | None = None
    error: BaseException | None = None
    delay_seconds: float = 0.0


def usage(
    prompt_tokens: int | None = 12,
    completion_tokens: int | None = 6,
    total_tokens: int | None = 18,
) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def tool_call(call_id: str, name: str, arguments: str | dict[str, Any]) -> ToolCall:
    raw = arguments if isinstance(arguments, str) else _dumps(arguments)
    return ToolCall(id=call_id, name=name, arguments=raw)


def _dumps(arguments: dict[str, Any]) -> str:
    import json

    return json.dumps(arguments, allow_nan=False, separators=(",", ":"))


def tool_response(
    *calls: ToolCall,
    content: str | None = None,
    finish_reason: str = "tool_calls",
    usage_value: TokenUsage | None = usage(),
) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=tuple(calls),
        finish_reason=finish_reason,
        usage=usage_value,
        duration_seconds=0.001,
    )


def text_response(
    content: str,
    *,
    finish_reason: str = "stop",
    usage_value: TokenUsage | None = usage(),
) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=(),
        finish_reason=finish_reason,
        usage=usage_value,
        duration_seconds=0.001,
    )


class FakeLLMClient:
    """Scripted LLMClient that records every request and never touches the network."""

    def __init__(self, steps: Sequence[LLMResponse | BaseException | ScriptedStep]) -> None:
        self._steps: list[ScriptedStep] = [
            step
            if isinstance(step, ScriptedStep)
            else ScriptedStep(error=step)
            if isinstance(step, BaseException)
            else ScriptedStep(response=step)
            for step in steps
        ]
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._steps:
            raise AssertionError("Unexpected LLM call: scripted responses are exhausted.")
        step = self._steps.pop(0)
        if step.delay_seconds:
            time.sleep(step.delay_seconds)
        if step.error is not None:
            raise step.error
        if not isinstance(step.response, LLMResponse):
            raise AssertionError("Scripted step must contain an LLMResponse or an exception.")
        return step.response

    @property
    def call_count(self) -> int:
        return len(self.requests)
