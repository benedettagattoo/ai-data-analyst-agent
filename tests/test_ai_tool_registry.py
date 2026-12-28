"""Unit tests for the allowlist tool registry, argument validation and results."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.ai import (
    DEFAULT_MODEL_OUTPUT_BUDGET_BYTES,
    MAX_ARGUMENT_PAYLOAD_BYTES,
    AnalysisContext,
    ChatMessage,
    GroqClient,
    GroqConfig,
    LLMRequest,
    ToolCall,
    ToolDefinition,
    ToolError,
    ToolExecutionData,
    ToolRegistry,
    ToolResult,
    build_default_registry,
)
from src.ai.tool_schemas import compact_json

EXPECTED_TOOL_NAMES = (
    "get_dataset_schema",
    "get_dataset_profile",
    "execute_sql",
    "create_chart",
)


@pytest.fixture
def context() -> AnalysisContext:
    return AnalysisContext(
        pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", None]}),
        dataset_id="unit_df",
    )


def call(name: str, arguments: str, call_id: str = "call-1") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


def test_default_registry_definitions_and_lookup() -> None:
    registry = build_default_registry()
    assert tuple(definition.name for definition in registry.definitions()) == EXPECTED_TOOL_NAMES
    assert len(registry) == 4
    for name in EXPECTED_TOOL_NAMES:
        assert name in registry
        definition = registry.get(name)
        assert isinstance(definition, ToolDefinition)
        assert definition.parameters["type"] == "object"
        assert definition.parameters["additionalProperties"] is False
        # Exact ToolDefinition objects are returned (not copies).
        assert definition in registry.definitions()
    assert registry.get("not_a_tool") is None
    assert "not_a_tool" not in registry


def test_definitions_are_compatible_with_llm_client_without_api_calls() -> None:
    registry = build_default_registry()
    fake_sdk = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: kwargs))
    )
    client = GroqClient(GroqConfig(api_key="gsk_fake_credentials_only"), client=fake_sdk)
    request = LLMRequest(
        messages=[ChatMessage(role="user", content="Inspect the data")],
        tools=registry.definitions(),
        max_completion_tokens=128,
    )
    kwargs = client._build_request_kwargs(request)
    assert [tool["function"]["name"] for tool in kwargs["tools"]] == list(EXPECTED_TOOL_NAMES)
    assert all(tool["type"] == "function" for tool in kwargs["tools"])


def test_duplicate_and_invalid_registrations_are_rejected() -> None:
    registry = build_default_registry()
    with pytest.raises(ValueError, match="already registered"):
        registry.register(ToolDefinition(name="execute_sql"), lambda args, ctx: ToolExecutionData())
    with pytest.raises(ValueError, match="Tool names"):
        registry.register(ToolDefinition(name="Bad-Name"), lambda args, ctx: ToolExecutionData())
    with pytest.raises(ValueError, match="object JSON schema"):
        registry.register(
            ToolDefinition(name="custom_tool", parameters={"type": "string"}),
            lambda args, ctx: ToolExecutionData(),
        )
    with pytest.raises(TypeError, match="callable"):
        registry.register(
            ToolDefinition(name="custom_tool", parameters={"type": "object", "properties": {}}),
            None,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("name", "arguments", "expected_code"),
    [
        ("unknown_tool", "{}", "UNKNOWN_TOOL"),
        ("__import__", '{"name":"os"}', "UNKNOWN_TOOL"),
        ("get_dataset_schema", "{bad json", "MALFORMED_JSON"),
        ("get_dataset_schema", "{} {}", "MALFORMED_JSON"),
        ("get_dataset_schema", "[]", "INVALID_ARGUMENTS"),
        ("get_dataset_schema", '{"context": "injected"}', "UNEXPECTED_ARGUMENT"),
        ("get_dataset_profile", '{"columns": "a"}', "INVALID_ARGUMENT_TYPE"),
        ("get_dataset_profile", '{"columns": [1]}', "INVALID_ARGUMENT_TYPE"),
        ("get_dataset_profile", '{"unknown": 1}', "UNEXPECTED_ARGUMENT"),
        ("execute_sql", "{}", "MISSING_ARGUMENT"),
        ("execute_sql", '{"sql": 42}', "INVALID_ARGUMENT_TYPE"),
        ("execute_sql", '{"sql": "SELECT 1", "limit": 5}', "UNEXPECTED_ARGUMENT"),
        ("execute_sql", '{"sql": "SELECT 1", "extra": NaN}', "MALFORMED_JSON"),
        ("execute_sql", '{"sql": "SELECT 1", "extra": -Infinity}', "MALFORMED_JSON"),
        ("execute_sql", '{"sql": "SELECT 1", "extra": 1e400}', "INVALID_ARGUMENT_VALUE"),
        ("execute_sql", '{"sql": "' + "x" * (MAX_ARGUMENT_PAYLOAD_BYTES + 1) + '"}', "ARGUMENT_TOO_LARGE"),
        ("create_chart", '{"source": "bogus", "chart_spec": {"chart_type": "bar"}}', "INVALID_ARGUMENT_VALUE"),
        ("create_chart", '{"source": "original_dataset", "chart_spec": {"chart_type": "bar", "bad_field": 1}}', "UNEXPECTED_ARGUMENT"),
        ("create_chart", '{"source": "original_dataset", "chart_spec": {"chart_type": "unknown"}}', "INVALID_ARGUMENT_VALUE"),
        ("create_chart", '{"source": "original_dataset", "chart_spec": {"chart_type": "bar", "aggregation": "mean"}}', None),
    ],
)
def test_argument_validation(
    context: AnalysisContext,
    name: str,
    arguments: str,
    expected_code: str | None,
) -> None:
    registry = build_default_registry()
    if expected_code is not None:
        with pytest.raises(ToolError) as exc_info:
            registry.validate_arguments(name, arguments)
        assert exc_info.value.code == expected_code
        result = registry.execute(call(name, arguments, call_id="call-err"), context)
        assert result.tool_call_id == "call-err"
        assert result.success is False
        assert result.error is not None
        assert result.error["code"] == expected_code
    else:
        assert isinstance(registry.validate_arguments(name, arguments), dict)


def test_deeply_nested_arguments_are_rejected(context: AnalysisContext) -> None:
    registry = build_default_registry()
    nested = "[" * 20 + "1" + "]" * 20
    arguments = '{"source": "original_dataset", "chart_spec": {"chart_type": "bar", "filters": ' + nested + "}}"
    result = registry.execute(call("create_chart", arguments), context)
    assert result.success is False
    assert result.error is not None
    assert result.error["code"] in {"INVALID_ARGUMENTS", "INVALID_ARGUMENT_TYPE", "ARGUMENT_TOO_LARGE"}


def test_tool_call_id_propagation_and_controlled_internal_errors(context: AnalysisContext) -> None:
    registry = ToolRegistry()

    def failing_handler(args: dict, ctx: AnalysisContext) -> ToolExecutionData:
        raise RuntimeError("/Users/secret/.env gsk_live_secret_value_123456 traceback details")

    registry.register(
        ToolDefinition(
            name="failing_tool",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
        ),
        failing_handler,
    )
    result = registry.execute(call("failing_tool", "{}", call_id="call-secret"), context)
    assert result.tool_call_id == "call-secret"
    assert result.tool_name == "failing_tool"
    assert result.success is False
    assert result.error is not None
    assert result.error["code"] == "INTERNAL_ERROR"
    assert result.error["message"] == "Tool execution failed."
    assert "gsk_live_secret_value_123456" not in result.to_json()
    assert "/Users/secret" not in result.to_json()

    unknown = registry.execute(call("nonexistent", "{}", call_id="call-unknown"), context)
    assert unknown.tool_call_id == "call-unknown"
    assert unknown.error is not None
    assert unknown.error["code"] == "UNKNOWN_TOOL"


def test_tool_result_strict_json_and_chat_message() -> None:
    result = ToolResult(
        tool_call_id="call-json",
        tool_name="execute_sql",
        success=True,
        data={"value": float("nan"), "inf": float("inf"), "decimal": None, "count": 10**18},
        warnings=("Everything is fine",),
        duration=0.125,
    )
    payload = result.to_dict()
    assert payload["data"]["value"] is None
    assert payload["data"]["inf"] is None
    assert payload["data"]["count"] == 10**18
    assert "NaN" not in result.to_json()
    assert "Infinity" not in result.to_json()
    json.loads(result.to_json(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

    message = result.to_chat_message()
    assert isinstance(message, ChatMessage)
    assert message.role == "tool"
    assert message.tool_call_id == "call-json"
    assert json.loads(message.content or "")["tool_call_id"] == "call-json"


def test_tool_result_budget_enforcement_is_deterministic_and_explicit() -> None:
    result = ToolResult(
        tool_call_id="call-budget",
        tool_name="execute_sql",
        success=True,
        data={
            "result_id": "sql-1",
            "preview_rows": [{"col": "x" * 50} for _ in range(100)],
            "executed_sql": "SELECT " + "a" * 4000,
            "columns": [f"c{i}" for i in range(50)],
        },
        warnings=[f"warning {i}" for i in range(30)],
        artifact_refs={"result_id": "sql-1"},
        output_budget_bytes=1024,
    )
    first = result.to_dict()
    second = result.to_dict()
    assert first == second
    assert first["tool_call_id"] == "call-budget"
    assert first["tool_name"] == "execute_sql"
    assert first["success"] is True
    assert first["truncated"] is True
    assert first["warnings"] and "truncated" in first["warnings"][0].lower()
    assert first["omitted"]
    assert set(first) >= {
        "tool_call_id", "tool_name", "success", "data", "error", "warnings", "duration", "truncated", "omitted",
    }
    assert len(result.to_json().encode("utf-8")) <= DEFAULT_MODEL_OUTPUT_BUDGET_BYTES
    assert len(result.to_json(max_bytes=1024).encode("utf-8")) <= 1024
    assert len(result.to_json(max_bytes=400).encode("utf-8")) <= 400
    assert compact_json(first) == result.to_json()
    json.loads(result.to_json(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_registry_without_credentials_or_network(isolated_ai_env, context: AnalysisContext) -> None:
    registry = build_default_registry()
    result = registry.execute(call("get_dataset_schema", "{}"), context)
    assert result.success is True
    assert result.error is None
