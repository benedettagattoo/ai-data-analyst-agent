"""Trusted guardrails for bounded, observable agent execution.

All limits in this module come from application-controlled ``AgentConfig`` and
are never derived from user messages, model output or tool arguments. Dataset
values, column names, SQL previews and tool results are untrusted data.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .context import AnalysisContext
from .exceptions import (
    AIAuthenticationError,
    AIClientError,
    AIMalformedResponseError,
    AIRateLimitError,
    AITimeoutError,
)
from .schemas import ChatMessage, LLMResponse, ToolCall
from .tool_schemas import (
    MAX_TOOL_CALL_ID_LENGTH,
    ToolError,
    compact_json,
    sanitize_text,
)

TERMINATION_REASONS = frozenset(
    {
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
    }
)

VALID_FINISH_REASONS = frozenset({"stop", "tool_calls"})
VALID_TOOL_CALL_TYPES = frozenset({"function"})

SQL_TOOL_NAME = "execute_sql"
CHART_TOOL_NAME = "create_chart"

# Hard upper/lower bounds for every trusted configuration value.
CONFIG_BOUNDS: dict[str, tuple[int | float, int | float]] = {
    "max_llm_calls": (1, 20),
    "max_tool_calls": (1, 40),
    "max_sql_calls": (1, 20),
    "max_chart_calls": (1, 10),
    "max_consecutive_tool_errors": (1, 10),
    "max_completion_tokens_per_call": (1, 4096),
    "max_tool_calls_per_response": (1, 16),
    "overall_timeout_seconds": (1.0, 300.0),
    "provider_timeout_seconds": (0.1, 120.0),
    "max_question_characters": (1, 20_000),
    "max_final_answer_characters": (1, 100_000),
    "max_tool_result_characters": (256, 32_768),
    "max_messages": (4, 100),
    "max_conversation_characters": (1024, 500_000),
}

_INT_FIELDS = frozenset(
    {
        "max_llm_calls",
        "max_tool_calls",
        "max_sql_calls",
        "max_chart_calls",
        "max_consecutive_tool_errors",
        "max_completion_tokens_per_call",
        "max_tool_calls_per_response",
        "max_question_characters",
        "max_final_answer_characters",
        "max_tool_result_characters",
        "max_messages",
        "max_conversation_characters",
    }
)

MIN_PROVIDER_TIMEOUT_SECONDS = 0.05
MAX_DUPLICATE_RECOVERIES = 1


class GuardrailViolation(Exception):
    """Controlled stop condition raised by local guardrails."""

    def __init__(
        self,
        reason: str,
        code: str,
        message: str,
        *,
        warning: str | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.code = sanitize_text(code, max_length=64).upper()
        self.message = sanitize_text(message)
        self.warning = sanitize_text(warning) if warning is not None else None


def validate_config_value(name: str, value: Any) -> int | float:
    """Validate one trusted ``AgentConfig`` field against its hard bounds."""
    low, high = CONFIG_BOUNDS[name]
    if name in _INT_FIELDS:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer between {low} and {high}.")
        if not (low <= value <= high):
            raise ValueError(f"{name} must be between {low} and {high}.")
        return value
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (low <= value <= high)
    ):
        raise ValueError(f"{name} must be a finite number between {low} and {high}.")
    return float(value)


def validate_config_consistency(config: Any) -> None:
    """Reject contradictory trusted configurations.

    ``provider_timeout_seconds`` may exceed ``overall_timeout_seconds`` because
    the effective provider timeout is always clamped to the remaining run time.
    """
    if config.max_tool_result_characters > config.max_conversation_characters:
        raise ValueError("max_tool_result_characters cannot exceed max_conversation_characters.")
    if config.max_final_answer_characters > config.max_conversation_characters:
        raise ValueError("max_final_answer_characters cannot exceed max_conversation_characters.")


def validate_question(question: Any, config: Any) -> str:
    """Validate the user question without interpreting it as configuration."""
    if not isinstance(question, str):
        raise GuardrailViolation(
            "invalid_request", "INVALID_QUESTION", "A non-empty text question is required."
        )
    if "\x00" in question or any(ord(char) < 32 and char not in "\n\t\r" for char in question):
        raise GuardrailViolation(
            "invalid_request", "INVALID_QUESTION", "The question contains unsupported control characters."
        )
    cleaned = question.strip()
    if not cleaned:
        raise GuardrailViolation(
            "invalid_request", "EMPTY_QUESTION", "Enter a question before starting an analysis."
        )
    if len(cleaned) > config.max_question_characters:
        raise GuardrailViolation(
            "invalid_request",
            "QUESTION_TOO_LONG",
            f"The question exceeds the {config.max_question_characters}-character limit.",
        )
    return cleaned


def validate_context(context: Any) -> None:
    """Confirm trusted application code supplied a real ``AnalysisContext``."""
    if not isinstance(context, AnalysisContext):
        raise GuardrailViolation(
            "invalid_request", "INVALID_CONTEXT", "A valid analysis context is required."
        )


def validate_tool_calls(raw_calls: Any) -> tuple[ToolCall, ...]:
    """Validate provider tool calls and reject duplicate IDs within one batch."""
    if raw_calls is None:
        return ()
    if isinstance(raw_calls, (str, bytes, Mapping)) or not isinstance(raw_calls, Sequence):
        raise GuardrailViolation(
            "invalid_response", "MALFORMED_TOOL_CALLS", "The provider returned malformed tool calls."
        )
    calls: list[ToolCall] = []
    seen: set[str] = set()
    for item in raw_calls:
        if (
            not isinstance(item, ToolCall)
            or not isinstance(item.id, str)
            or not item.id
            or len(item.id) > MAX_TOOL_CALL_ID_LENGTH
            or not isinstance(item.name, str)
            or not item.name
            or len(item.name) > 128
            or not isinstance(item.arguments, str)
            or item.type not in VALID_TOOL_CALL_TYPES
        ):
            raise GuardrailViolation(
                "invalid_response", "MALFORMED_TOOL_CALLS", "The provider returned a malformed tool call."
            )
        if item.id in seen:
            raise GuardrailViolation(
                "invalid_response",
                "DUPLICATE_TOOL_CALL_ID",
                "The provider returned duplicate tool call identifiers.",
            )
        seen.add(item.id)
        calls.append(item)
    return tuple(calls)


def validate_llm_response(response: Any, config: Any) -> tuple[ToolCall, ...]:
    """Validate an ``LLMResponse``; return its validated tool calls, if any."""
    if not isinstance(response, LLMResponse):
        raise GuardrailViolation(
            "invalid_response", "MALFORMED_RESPONSE", "The provider returned an invalid response object."
        )
    if response.finish_reason not in VALID_FINISH_REASONS:
        if response.finish_reason in ("length", "max_tokens"):
            raise GuardrailViolation(
                "invalid_response",
                "INCOMPLETE_RESPONSE",
                "The model response reached the token limit before finishing.",
            )
        raise GuardrailViolation(
            "invalid_response",
            "INCOMPLETE_RESPONSE",
            "The provider did not return a completed response.",
        )
    calls = validate_tool_calls(response.tool_calls)
    if calls:
        return calls
    if not isinstance(response.content, str) or not response.content.strip():
        raise GuardrailViolation(
            "invalid_response", "EMPTY_RESPONSE", "The model returned an empty final answer."
        )
    if len(response.content) > config.max_final_answer_characters:
        raise GuardrailViolation(
            "invalid_response",
            "FINAL_ANSWER_TOO_LONG",
            "The model's final answer exceeded the configured length limit.",
        )
    return ()


def validate_response_usage(response: Any) -> tuple[Any | None, ...]:
    """Return provider-reported token fields only; never invent values."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return (None, None, None)
    result = []
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, name, None)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            result.append(value)
        else:
            result.append(None)
    return tuple(result)


def context_identity(context: AnalysisContext) -> str:
    """Return a stable identity for one run's trusted analysis context."""
    return "|".join(
        [
            str(id(context)),
            str(context.dataset_id or ""),
            str(id(context.dataset)),
            str(getattr(context, "scope_generation", 0)),
        ]
    )


def canonical_tool_signature(tool_call: ToolCall, context: AnalysisContext, registry: Any) -> str:
    """Build a context-aware digest of one tool request for duplicate detection.

    Argument key order and whitespace are normalized. Context identity includes
    the context instance, its DataFrame identity, dataset_id and scope generation;
    explicit ``sql_result_id`` arguments are part of the canonical digest, so
    charts from earlier stored results remain recoverable after later queries.
    """
    try:
        parsed = registry.validate_arguments(tool_call.name, tool_call.arguments)
        canonical = compact_json(_sorted_json(parsed))
    except (ToolError, ValueError, TypeError):
        canonical = " ".join(tool_call.arguments.split())
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return hashlib.sha256(
        "|".join([tool_call.name, digest, context_identity(context)]).encode("utf-8")
    ).hexdigest()


def _sorted_json(value: Any) -> Any:
    """Recursively sort JSON object keys for order-independent request digests."""
    if isinstance(value, dict):
        return {str(key): _sorted_json(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted_json(item) for item in value]
    return value


def validate_conversation_size(messages: Sequence[ChatMessage], config: Any) -> None:
    """Enforce bounded conversation growth without dropping ordered messages."""
    if len(messages) > config.max_messages:
        raise GuardrailViolation(
            "conversation_limit",
            "MAX_MESSAGES",
            f"The conversation reached the {config.max_messages}-message limit.",
            warning="Conversation message limit reached; the run stopped before another model call.",
        )
    total = 0
    for message in messages:
        content = message.content or ""
        if message.role == "tool" and len(content) > config.max_tool_result_characters:
            raise GuardrailViolation(
                "conversation_limit",
                "TOOL_OUTPUT_TOO_LARGE",
                "A tool output exceeded the configured conversation limit.",
                warning="A tool response was too large to include in the bounded conversation.",
            )
        total += len(content) + sum(len(tc.name) + len(tc.arguments) for tc in message.tool_calls)
    if total > config.max_conversation_characters:
        raise GuardrailViolation(
            "conversation_limit",
            "MAX_CONVERSATION_SIZE",
            "The conversation reached the configured character budget.",
            warning="Conversation size limit reached; the run stopped before another model call.",
        )


def map_client_error(exc: Exception) -> tuple[str, str, str]:
    """Map a provider exception to ``(termination_reason, error_code, safe_message)``."""
    if isinstance(exc, AIRateLimitError):
        message = sanitize_text(str(exc)) or "The provider rate limit or free-tier quota was reached."
        retry_after = getattr(exc, "retry_after_seconds", None)
        if (
            isinstance(retry_after, (int, float))
            and not isinstance(retry_after, bool)
            and 0 <= retry_after <= 86400
            and "retry after" not in message.lower()
        ):
            message += f" Retry after {retry_after:g} seconds."
        return ("rate_limit", "RATE_LIMIT", message)
    if isinstance(exc, AIAuthenticationError):
        return (
            "authentication",
            "AUTHENTICATION",
            sanitize_text(str(exc)) or "Provider authentication failed.",
        )
    if isinstance(exc, AITimeoutError):
        return (
            "timeout",
            "PROVIDER_TIMEOUT",
            sanitize_text(str(exc)) or "The provider request timed out.",
        )
    if isinstance(exc, AIMalformedResponseError):
        return (
            "invalid_response",
            "MALFORMED_RESPONSE",
            sanitize_text(str(exc)) or "The provider returned a malformed response.",
        )
    if isinstance(exc, AIClientError):
        return (
            "provider_error",
            exc.code or "PROVIDER_ERROR",
            sanitize_text(str(exc)) or "The language model provider could not complete the request.",
        )
    return (
        "provider_error",
        "PROVIDER_ERROR",
        "The language model provider could not complete the request.",
    )


def client_error_details(exc: Exception) -> dict[str, Any]:
    """Return safe, bounded provider metadata (never raw exception text)."""
    if not isinstance(exc, AIRateLimitError):
        return {}
    retry_after = getattr(exc, "retry_after_seconds", None)
    if (
        isinstance(retry_after, (int, float))
        and not isinstance(retry_after, bool)
        and 0 <= retry_after <= 86400
    ):
        return {"retry_after_seconds": round(float(retry_after), 3)}
    return {}


@dataclass(slots=True)
class RunBudget:
    """Run-local counters, deadline and duplicate-request tracking."""

    config: Any
    deadline: float

    llm_calls: int = 0
    tool_calls: int = 0
    sql_calls: int = 0
    chart_calls: int = 0
    consecutive_tool_errors: int = 0
    duplicate_recoveries: int = 0
    seen_signatures: set[str] = field(default_factory=set)
    seen_tool_call_ids: set[str] = field(default_factory=set)

    def can_recover_duplicate(self) -> bool:
        return self.duplicate_recoveries < MAX_DUPLICATE_RECOVERIES

    def remaining_seconds(self, now: float) -> float:
        return max(0.0, self.deadline - now)

    def check_deadline(self, now: float) -> None:
        if now >= self.deadline:
            raise GuardrailViolation(
                "timeout",
                "RUN_TIMEOUT",
                "The analysis exceeded its overall time limit.",
                warning="Overall time limit reached; the run stopped before the next call.",
            )

    def reserve_llm_call(self, now: float) -> float:
        self.check_deadline(now)
        if self.llm_calls >= self.config.max_llm_calls:
            raise GuardrailViolation(
                "max_llm_calls",
                "MAX_LLM_CALLS",
                "The analysis reached the maximum number of model calls.",
                warning="Model call limit reached; no final answer was produced.",
            )
        remaining = self.remaining_seconds(now)
        if remaining < MIN_PROVIDER_TIMEOUT_SECONDS:
            raise GuardrailViolation(
                "timeout",
                "RUN_TIMEOUT",
                "The analysis exceeded its overall time limit.",
                warning="Overall time limit reached; the run stopped before calling the model.",
            )
        self.llm_calls += 1
        return min(self.config.provider_timeout_seconds, remaining)

    def check_tool_batch(
        self,
        calls: Sequence[ToolCall],
        now: float,
    ) -> None:
        """Pre-check a whole batch before dispatching any call from it."""
        self.check_deadline(now)
        if not calls:
            return
        for call in calls:
            if call.id in self.seen_tool_call_ids:
                raise GuardrailViolation(
                    "invalid_response",
                    "DUPLICATE_TOOL_CALL_ID",
                    "The provider reused a tool call identifier.",
                )
        effective_per_response = min(
            self.config.max_tool_calls_per_response, self.config.max_tool_calls
        )
        if len(calls) > effective_per_response:
            raise GuardrailViolation(
                "max_tool_calls",
                "TOOL_BATCH_TOO_LARGE",
                "The provider requested too many tool calls in a single response.",
                warning=f"Rejected a batch of {len(calls)} tool calls without executing any of them.",
            )
        if self.tool_calls + len(calls) > self.config.max_tool_calls:
            raise GuardrailViolation(
                "max_tool_calls",
                "MAX_TOOL_CALLS",
                "The analysis reached the maximum number of tool calls.",
                warning="Tool call limit reached; no calls from this batch were executed.",
            )
        sql_count = sum(1 for call in calls if call.name == SQL_TOOL_NAME)
        chart_count = sum(1 for call in calls if call.name == CHART_TOOL_NAME)
        if self.sql_calls + sql_count > self.config.max_sql_calls:
            raise GuardrailViolation(
                "sql_limit",
                "SQL_LIMIT",
                "The analysis reached the maximum number of SQL executions.",
                warning="SQL execution limit reached; no calls from this batch were executed.",
            )
        if self.chart_calls + chart_count > self.config.max_chart_calls:
            raise GuardrailViolation(
                "chart_limit",
                "CHART_LIMIT",
                "The analysis reached the maximum number of chart generations.",
                warning="Chart generation limit reached; no calls from this batch were executed.",
            )
        self.seen_tool_call_ids.update(call.id for call in calls)

    def reserve_tool_call(
        self,
        call: ToolCall,
        signature: str,
        now: float,
    ) -> None:
        """Check per-call deadlines and duplicate requests, then count the attempt."""
        self.check_deadline(now)
        if signature in self.seen_signatures:
            raise GuardrailViolation(
                "repeated_tool_call",
                "REPEATED_TOOL_CALL",
                "The model repeated an identical tool request on the same context.",
                warning="Blocked a repeated identical tool request.",
            )
        self.seen_signatures.add(signature)
        self.tool_calls += 1
        if call.name == SQL_TOOL_NAME:
            self.sql_calls += 1
        elif call.name == CHART_TOOL_NAME:
            self.chart_calls += 1

    def record_tool_outcome(self, success: bool) -> None:
        if success:
            self.consecutive_tool_errors = 0
        else:
            self.consecutive_tool_errors += 1
        if self.consecutive_tool_errors > self.config.max_consecutive_tool_errors:
            raise GuardrailViolation(
                "tool_error_limit",
                "TOOL_ERROR_LIMIT",
                "Too many consecutive tool errors occurred in this run.",
                warning="Consecutive tool error limit reached; no more tool calls were attempted.",
            )
