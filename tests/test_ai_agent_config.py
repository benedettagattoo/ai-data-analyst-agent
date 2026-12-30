"""Unit tests for trusted Phase 3 ``AgentConfig`` validation."""

from __future__ import annotations

import json

import pytest

from src.ai.agent_schemas import TERMINATION_REASONS, AgentConfig, AgentError, AgentResult
from src.ai.guardrails import CONFIG_BOUNDS

DEFAULTS = {
    "max_llm_calls": 6,
    "max_tool_calls": 8,
    "max_sql_calls": 3,
    "max_chart_calls": 2,
    "max_consecutive_tool_errors": 2,
    "max_completion_tokens_per_call": 1024,
    "overall_timeout_seconds": 60.0,
    "max_question_characters": 4000,
}


def test_default_config_matches_expected_limits() -> None:
    config = AgentConfig()
    for name, expected in DEFAULTS.items():
        assert getattr(config, name) == expected
    assert config.provider_timeout_seconds <= config.overall_timeout_seconds
    assert config.max_tool_calls_per_response <= config.max_tool_calls
    assert config.max_messages >= 4
    assert config.max_conversation_characters >= config.max_tool_result_characters


def test_config_is_immutable_and_strict_json_serializable() -> None:
    config = AgentConfig(max_llm_calls=3, overall_timeout_seconds=12.5)
    with pytest.raises(Exception):
        config.max_llm_calls = 99  # type: ignore[misc]
    payload = config.to_dict()
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    assert payload["overall_timeout_seconds"] == 12.5


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_llm_calls", 0),
        ("max_llm_calls", -1),
        ("max_llm_calls", True),
        ("max_llm_calls", 1.5),
        ("max_llm_calls", "6"),
        ("max_llm_calls", CONFIG_BOUNDS["max_llm_calls"][1] + 1),
        ("max_tool_calls", False),
        ("max_tool_calls", 0),
        ("max_sql_calls", True),
        ("max_chart_calls", 0),
        ("max_consecutive_tool_errors", 0),
        ("max_consecutive_tool_errors", True),
        ("max_completion_tokens_per_call", 4097),
        ("max_completion_tokens_per_call", True),
        ("max_tool_calls_per_response", 0),
        ("max_question_characters", 0),
        ("max_question_characters", True),
        ("max_tool_result_characters", 255),
        ("max_messages", 3),
        ("overall_timeout_seconds", 0),
        ("overall_timeout_seconds", -1.0),
        ("overall_timeout_seconds", True),
        ("overall_timeout_seconds", float("nan")),
        ("overall_timeout_seconds", float("inf")),
        ("overall_timeout_seconds", float("-inf")),
        ("overall_timeout_seconds", 301.0),
        ("provider_timeout_seconds", float("nan")),
        ("provider_timeout_seconds", float("inf")),
        ("provider_timeout_seconds", 121.0),
    ],
)
def test_invalid_config_values_are_rejected(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        AgentConfig(**{field: value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_tool_result_characters": 200_000, "max_conversation_characters": 96_000},
        {"max_final_answer_characters": 200_000, "max_conversation_characters": 96_000},
    ],
)
def test_conflicting_configurations_are_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        AgentConfig(**kwargs)  # type: ignore[arg-type]


def test_tight_tool_budget_is_allowed_and_derived_batch_cap_applies() -> None:
    config = AgentConfig(max_tool_calls=1)
    assert config.max_tool_calls == 1
    assert config.max_consecutive_tool_errors == 2


def test_termination_reasons_and_error_sanitization() -> None:
    assert {
        "completed",
        "max_llm_calls",
        "max_tool_calls",
        "sql_limit",
        "chart_limit",
        "repeated_tool_call",
        "tool_error_limit",
        "timeout",
        "provider_error",
        "invalid_response",
        "invalid_request",
    } <= set(TERMINATION_REASONS)

    error = AgentError(
        "provider_error",
        "Leaked gsk_live_secret_value_123456 at /Users/benedetta/.env",
        {"path": "/Users/benedetta/.env", "bad": float("nan")},
    )
    assert "gsk_live_secret_value_123456" not in error.to_dict()["message"]
    assert "/Users/benedetta" not in error.to_dict()["message"]
    assert "[REDACTED]" in error.to_dict()["message"]
    assert "[PATH]" in error.to_dict()["message"]
    assert error.to_dict()["details"]["bad"] is None

    result = AgentResult(success=False, final_answer=None, termination_reason="invalid_request", error=error)
    assert json.loads(result.to_json(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
