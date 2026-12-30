"""Typed configuration, execution trace and result schemas for Phase 3 agent runs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from .guardrails import (
    TERMINATION_REASONS,
    validate_config_consistency,
    validate_config_value,
)
from .schemas import TokenUsage
from .tool_schemas import _json_safe, compact_json, sanitize_text

TerminationReason = Literal[
    "completed",
    "max_llm_calls",
    "max_tool_calls",
    "sql_limit",
    "chart_limit",
    "tool_error_limit",
    "repeated_tool_call",
    "timeout",
    "provider_error",
    "rate_limit",
    "authentication",
    "invalid_response",
    "invalid_request",
    "conversation_limit",
]

StepType = Literal[
    "llm_call", "tool_call", "duplicate_recovery", "final_answer", "guardrail"
]

__all__ = [
    "TERMINATION_REASONS",
    "AgentConfig",
    "AgentError",
    "AgentResult",
    "AgentStep",
    "StepType",
    "TerminationReason",
    "TokenUsageSummary",
]


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Trusted, application-controlled limits for one agent instance.

    All fields are validated against hard bounds on construction. These limits
    are never read from user messages, model output, tool arguments or ``.env``.
    """

    max_llm_calls: int = 6
    max_tool_calls: int = 8
    max_sql_calls: int = 3
    max_chart_calls: int = 2
    max_consecutive_tool_errors: int = 2
    max_completion_tokens_per_call: int = 1024
    max_tool_calls_per_response: int = 4
    overall_timeout_seconds: float = 60.0
    provider_timeout_seconds: float = 30.0
    max_question_characters: int = 4000
    max_final_answer_characters: int = 16000
    max_tool_result_characters: int = 8192
    max_messages: int = 24
    max_conversation_characters: int = 96000

    def __post_init__(self) -> None:
        for name in type(self).__dataclass_fields__:
            value = validate_config_value(name, getattr(self, name))
            object.__setattr__(self, name, value)
        validate_config_consistency(self)

    def to_dict(self) -> dict[str, Any]:
        """Return a strictly JSON-compatible metadata snapshot of the limits."""
        return {name: getattr(self, name) for name in type(self).__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class AgentError:
    """Structured, credential-free and path-free error metadata."""

    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "code", sanitize_text(self.code, max_length=64).upper())
        object.__setattr__(self, "message", sanitize_text(self.message))
        object.__setattr__(self, "details", _json_safe(dict(self.details)))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


@dataclass(frozen=True, slots=True)
class TokenUsageSummary:
    """Sum of provider-reported token counts; unreported fields remain ``None``."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    reported_calls: int = 0

    @classmethod
    def from_usages(cls, usages: Sequence[TokenUsage | None]) -> TokenUsageSummary:
        prompt_total: int | None = None
        completion_total: int | None = None
        total_total: int | None = None
        reported = 0
        for usage in usages:
            if usage is None:
                continue
            values = (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens)
            if any(value is not None for value in values):
                reported += 1
            if (
                isinstance(usage.prompt_tokens, int)
                and not isinstance(usage.prompt_tokens, bool)
                and usage.prompt_tokens >= 0
            ):
                prompt_total = (prompt_total or 0) + usage.prompt_tokens
            if (
                isinstance(usage.completion_tokens, int)
                and not isinstance(usage.completion_tokens, bool)
                and usage.completion_tokens >= 0
            ):
                completion_total = (completion_total or 0) + usage.completion_tokens
            if (
                isinstance(usage.total_tokens, int)
                and not isinstance(usage.total_tokens, bool)
                and usage.total_tokens >= 0
            ):
                total_total = (total_total or 0) + usage.total_tokens
        return cls(
            prompt_tokens=prompt_total,
            completion_tokens=completion_total,
            total_tokens=total_total,
            reported_calls=reported,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "reported_calls": self.reported_calls,
        }


@dataclass(frozen=True, slots=True)
class AgentStep:
    """One structured, user-friendly execution trace entry.

    Never contains private model reasoning, hidden chain-of-thought, raw tool
    payloads, credentials or full dataset/figure objects.
    """

    step_number: int
    step_type: StepType
    label: str
    success: bool
    duration_seconds: float = 0.0
    tool_name: str | None = None
    error_code: str | None = None
    usage: TokenUsage | None = None
    artifact_refs: dict[str, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    recovery_info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        usage = None
        if self.usage is not None:
            usage = {
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
                "total_tokens": self.usage.total_tokens,
            }
        return {
            "step_number": int(self.step_number),
            "step_type": str(self.step_type),
            "label": sanitize_text(self.label, max_length=160),
            "success": bool(self.success),
            "duration_seconds": round(max(0.0, float(self.duration_seconds)), 6),
            "tool_name": sanitize_text(self.tool_name, max_length=128) if self.tool_name else None,
            "error_code": sanitize_text(self.error_code, max_length=64).upper() if self.error_code else None,
            "usage": usage,
            "artifact_refs": _json_safe(dict(self.artifact_refs)),
            "warnings": [
                sanitize_text(warning, max_length=400) for warning in self.warnings[:24]
            ],
            "recovery_info": _json_safe(dict(self.recovery_info)),
        }


@dataclass(frozen=True, slots=True)
class AgentResult:
    """Complete, strictly JSON-serializable outcome of one ``DataAnalystAgent.run``."""

    success: bool
    final_answer: str | None
    termination_reason: TerminationReason
    error: AgentError | None = None
    steps: tuple[AgentStep, ...] = ()
    executed_sql: tuple[str, ...] = ()
    sql_result_refs: tuple[str, ...] = ()
    chart_refs: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    llm_call_count: int = 0
    tool_call_count: int = 0
    sql_call_count: int = 0
    chart_call_count: int = 0
    duplicate_recoveries: int = 0
    token_usage: TokenUsageSummary = field(default_factory=TokenUsageSummary)
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "final_answer": self.final_answer,
            "termination_reason": self.termination_reason,
            "error": self.error.to_dict() if self.error is not None else None,
            "steps": [step.to_dict() for step in self.steps],
            "executed_sql": list(self.executed_sql),
            "sql_result_refs": list(self.sql_result_refs),
            "chart_refs": list(self.chart_refs),
            "warnings": [sanitize_text(text, max_length=400) for text in self.warnings[:24]],
            "llm_call_count": int(self.llm_call_count),
            "tool_call_count": int(self.tool_call_count),
            "sql_call_count": int(self.sql_call_count),
            "chart_call_count": int(self.chart_call_count),
            "duplicate_recoveries": int(self.duplicate_recoveries),
            "token_usage": self.token_usage.to_dict(),
            "duration_seconds": round(max(0.0, float(self.duration_seconds)), 6),
        }

    def to_json(self) -> str:
        """Serialize the result with strict JSON (``allow_nan=False``)."""
        return compact_json(self.to_dict())
