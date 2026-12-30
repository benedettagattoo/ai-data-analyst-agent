"""Regression tests for bounded duplicate-request recovery in Phase 3.

The first real Groq run repeated an identical successful benchmark SQL query
with a new tool-call ID and was stopped with ``repeated_tool_call`` instead of
reusing the available result. These tests reproduce and guard that behavior.
"""

from __future__ import annotations

import json
import socket
from typing import Any

import pandas as pd
import pytest

from src.ai import AnalysisContext, DataAnalystAgent, ToolCall, build_default_registry
from src.ai.agent_schemas import AgentConfig
from src.ai.groq_client import _build_messages
from src.ai.tool_schemas import TRUNCATION_WARNING
from src.data_loader import get_dataset_metadata, get_descriptive_statistics, load_csv
from src.ui.sample_data import SAMPLE_DATASET_PATH
from tests.fake_llm_client import (
    FakeLLMClient,
    text_response,
    tool_call,
    tool_response,
    usage,
)

pytestmark = pytest.mark.usefixtures("isolated_ai_env")

QUESTION = (
    "Which country generated the highest total revenue? Calculate total revenue for each "
    "country, rank them in descending order and explain the results."
)

BENCHMARK_SQL = (
    "SELECT country, SUM(revenue) AS total_revenue "
    "FROM dataset GROUP BY country ORDER BY total_revenue DESC"
)
AVERAGE_SQL = (
    "SELECT country, AVG(revenue) AS avg_revenue "
    "FROM dataset GROUP BY country ORDER BY avg_revenue DESC"
)
CHART_ARGS = {
    "source": "sql_result",
    "sql_result_id": "sql-1",
    "chart_spec": {
        "chart_type": "bar",
        "x": "country",
        "y": "total_revenue",
        "aggregation": "none",
    },
}

EXPECTED_BARS = [
    ("Spain", 330436.69),
    ("Germany", 329473.99),
    ("France", 307680.02),
    ("Italy", 305690.11),
    ("Netherlands", 286901.48),
]

FINAL_ANSWER = (
    "Spain generated the highest total revenue (330436.69), followed by Germany "
    "(329473.99), France (307680.02), Italy (305690.11) and Netherlands (286901.48)."
)


@pytest.fixture
def ecommerce_context() -> AnalysisContext:
    df = load_csv(SAMPLE_DATASET_PATH)
    return AnalysisContext(
        df,
        dataset_id="ecommerce_sales_sample",
        dataset_metadata=get_dataset_metadata(df, source_name="ecommerce_sales_sample.csv"),
        descriptive_statistics=get_descriptive_statistics(df),
    )


def make_registry_and_spy(**registry_kwargs: Any) -> tuple[Any, list[ToolCall]]:
    registry = build_default_registry(**registry_kwargs)
    calls: list[ToolCall] = []
    real_execute = registry.execute

    def spy_execute(call: ToolCall, context: AnalysisContext) -> Any:
        assert isinstance(context, AnalysisContext)
        calls.append(call)
        return real_execute(call, context)

    registry.execute = spy_execute  # type: ignore[method-assign]
    return registry, calls


def strict_json(payload: Any) -> Any:
    text = json.dumps(payload, allow_nan=False)
    return json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_identical_successful_sql_is_recovered_once_and_answered(
    ecommerce_context: AnalysisContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduce the real Groq failure end-to-end with real SQL and scripted LLM."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    def blocked_connect(self: socket.socket, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("Network access is disabled in offline recovery tests.")

    monkeypatch.setattr(socket.socket, "connect", blocked_connect)

    original = ecommerce_context.dataset.copy(deep=True)
    registry, executed = make_registry_and_spy()
    client = FakeLLMClient(
        [
            tool_response(
                tool_call("call-schema", "get_dataset_schema", {}),
                usage_value=usage(100, 10, 110),
            ),
            tool_response(
                tool_call("call-sql-1", "execute_sql", {"sql": BENCHMARK_SQL}),
                usage_value=usage(200, 20, 220),
            ),
            tool_response(
                tool_call("call-sql-2", "execute_sql", {"sql": BENCHMARK_SQL}),
                usage_value=usage(300, 25, 325),
            ),
            text_response(FINAL_ANSWER, usage_value=usage(400, 50, 450)),
        ]
    )
    agent = DataAnalystAgent(client, registry, AgentConfig())

    result = agent.run(QUESTION, ecommerce_context)

    # Recovery and final answer instead of an abrupt repeated_tool_call stop.
    assert result.success is True
    assert result.termination_reason == "completed"
    assert result.final_answer == FINAL_ANSWER
    assert result.error is None
    assert result.duplicate_recoveries == 1
    assert result.llm_call_count == 4
    assert result.tool_call_count == 2  # schema + one SQL execution
    assert result.sql_call_count == 1
    assert result.executed_sql == (BENCHMARK_SQL,)
    assert result.sql_result_refs == ("sql-1",)
    assert result.chart_refs == ()
    assert client.call_count == 4

    # Actual underlying tool executions: no duplicate SQL execution.
    assert [call.id for call in executed] == ["call-schema", "call-sql-1"]
    assert [call.name for call in executed] == ["get_dataset_schema", "execute_sql"]
    assert len([call for call in executed if call.name == "execute_sql"]) == 1

    # Distinct step types for real executions vs. cached reuse.
    assert [step.step_type for step in result.steps] == [
        "llm_call",
        "tool_call",
        "llm_call",
        "tool_call",
        "llm_call",
        "duplicate_recovery",
        "llm_call",
        "final_answer",
    ]
    recovery = result.steps[5]
    assert recovery.label == "Reused existing tool result"
    assert recovery.success is True
    assert recovery.tool_name == "execute_sql"
    assert recovery.artifact_refs == {"result_id": "sql-1"}
    assert recovery.recovery_info == {
        "reused": True,
        "original_result_id": "sql-1",
        "original_tool_call_id": "call-sql-1",
        "new_tool_call_id": "call-sql-2",
        "incomplete": False,
    }

    # New tool-call ID propagation with the original SQL result identifier.
    fourth_request = client.requests[3]
    assert [m.role for m in fourth_request.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "user",
    ]
    assert [tc.id for tc in fourth_request.messages[4].tool_calls] == ["call-sql-1"]
    assert fourth_request.messages[5].tool_call_id == "call-sql-1"
    assert [tc.id for tc in fourth_request.messages[6].tool_calls] == ["call-sql-2"]
    recovered_message = fourth_request.messages[7]
    assert recovered_message.tool_call_id == "call-sql-2"
    recovered_payload = json.loads(recovered_message.content or "{}")
    assert recovered_payload["tool_call_id"] == "call-sql-2"
    assert recovered_payload["success"] is True
    assert recovered_payload["data"]["result_id"] == "sql-1"
    assert recovered_payload["data"]["executed_sql"] == BENCHMARK_SQL
    assert recovered_payload["data"]["reuse_notice"]["reused"] is True
    assert "reused" in recovered_payload["data"]["reuse_notice"]["message"].lower()
    assert "answer from available evidence" in recovered_payload["data"]["reuse_notice"]["message"].lower()
    assert len(recovered_payload["data"]["preview_rows"]) == 5

    # All five country totals reach the model in both the original and reused tool messages.
    for tool_message in (fourth_request.messages[5], recovered_message):
        rows = json.loads(tool_message.content or "{}")["data"]["preview_rows"]
        assert [(row["country"], round(row["total_revenue"], 2)) for row in rows] == EXPECTED_BARS
    provider_payload = _build_messages(fourth_request.messages)
    assert provider_payload[7]["tool_call_id"] == "call-sql-2"
    assert "330436.69" not in json.dumps(provider_payload)  # raw float precision, not rounded
    assert "330436.68999999994" in provider_payload[7]["content"]

    # Provider-validated Groq serialization of the exact message sequence.
    assert len([m for m in provider_payload if m["role"] == "tool"]) == 3
    assert [m["tool_call_id"] for m in provider_payload if m["role"] == "tool"] == [
        "call-schema",
        "call-sql-1",
        "call-sql-2",
    ]

    # Dataset immutability and accurate token accounting.
    pd.testing.assert_frame_equal(ecommerce_context.dataset, original)
    assert result.token_usage.prompt_tokens == 100 + 200 + 300 + 400
    assert result.token_usage.completion_tokens == 10 + 20 + 25 + 50
    assert result.token_usage.total_tokens == 110 + 220 + 325 + 450
    assert result.token_usage.reported_calls == 4
    assert [step.usage.total_tokens for step in result.steps if step.step_type == "llm_call"] == [
        110,
        220,
        325,
        450,
    ]
    assert strict_json(result.to_dict()) == strict_json(json.loads(result.to_json()))


def test_bounded_tool_free_finalization_after_recovery(ecommerce_context: AnalysisContext) -> None:
    """A continued repeat after recovery gets one tool-free finalization opportunity."""
    registry, executed = make_registry_and_spy()
    repeat_call = tool_call("call-sql-3", "execute_sql", {"sql": BENCHMARK_SQL})
    client = FakeLLMClient(
        [
            tool_response(tool_call("call-sql-1", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("call-sql-2", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(repeat_call),
            text_response(FINAL_ANSWER, usage_value=usage(50, 30, 80)),
        ]
    )
    agent = DataAnalystAgent(client, registry, AgentConfig())
    result = agent.run(QUESTION, ecommerce_context)

    assert result.success is True
    assert result.termination_reason == "completed"
    assert result.final_answer == FINAL_ANSWER
    assert result.duplicate_recoveries == 1
    assert result.sql_call_count == 1
    assert len(executed) == 1
    assert client.call_count == 4
    assert client.requests[3].tools == ()
    assert "without calling any tools" in client.requests[3].messages[-1].content
    rejection = client.requests[3].messages[8]
    assert rejection.role == "tool" and rejection.tool_call_id == "call-sql-3"
    assert json.loads(rejection.content or "{}")["error"]["code"] == "DUPLICATE_RECOVERY_LIMIT"
    assert result.token_usage.reported_calls == 4


def test_repeated_requests_beyond_recovery_limit_terminate_safely(
    ecommerce_context: AnalysisContext,
) -> None:
    """If the model still requests tools in the tool-free pass, stop cleanly."""
    registry, executed = make_registry_and_spy()
    client = FakeLLMClient(
        [
            tool_response(tool_call("call-sql-1", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("call-sql-2", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("call-sql-3", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("call-sql-4", "execute_sql", {"sql": BENCHMARK_SQL})),
        ]
    )
    agent = DataAnalystAgent(client, registry, AgentConfig())
    result = agent.run(QUESTION, ecommerce_context)

    assert result.success is False
    assert result.termination_reason == "repeated_tool_call"
    assert result.final_answer is None
    assert result.error is not None and result.error.code == "REPEATED_TOOL_CALL"
    assert result.duplicate_recoveries == 1
    assert result.sql_call_count == 1
    assert len(executed) == 1
    assert client.requests[3].tools == ()
    assert any("repeated_tool_call" in warning for warning in result.warnings)


def test_failed_tool_results_are_not_reused_as_successes(
    ecommerce_context: AnalysisContext,
) -> None:
    bad_sql = "SELECT nonexistent_column FROM dataset"
    registry, executed = make_registry_and_spy()
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "execute_sql", {"sql": bad_sql})),
            tool_response(tool_call("c2", "execute_sql", {"sql": bad_sql})),
        ]
    )
    agent = DataAnalystAgent(client, registry, AgentConfig())
    result = agent.run("Run the query.", ecommerce_context)

    assert result.success is False
    assert result.termination_reason == "repeated_tool_call"
    assert result.duplicate_recoveries == 0
    assert result.sql_call_count == 1
    assert len(executed) == 1
    assert not any(step.step_type == "duplicate_recovery" for step in result.steps)
    assert result.final_answer is None


def test_earlier_sql_result_remains_recoverable_after_later_query(
    ecommerce_context: AnalysisContext,
) -> None:
    registry, executed = make_registry_and_spy()
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("c2", "execute_sql", {"sql": AVERAGE_SQL})),
            tool_response(tool_call("c3", "execute_sql", {"sql": BENCHMARK_SQL})),
            text_response("Reused the earlier sql-1 result alongside sql-2."),
        ]
    )
    agent = DataAnalystAgent(client, registry, AgentConfig())
    result = agent.run(QUESTION, ecommerce_context)

    assert result.success is True
    assert result.termination_reason == "completed"
    assert result.duplicate_recoveries == 1
    assert result.sql_call_count == 2
    assert len(executed) == 2
    assert result.sql_result_refs == ("sql-1", "sql-2")
    assert result.warnings == ()
    assert result.final_answer == "Reused the earlier sql-1 result alongside sql-2."


def test_chart_from_earlier_sql_result_is_recoverable(
    ecommerce_context: AnalysisContext,
) -> None:
    registry, executed = make_registry_and_spy()
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("c2", "create_chart", CHART_ARGS)),
            tool_response(tool_call("c3", "execute_sql", {"sql": AVERAGE_SQL})),
            tool_response(tool_call("c4", "create_chart", CHART_ARGS)),
            text_response("Reused the valid chart derived from sql-1."),
        ]
    )
    agent = DataAnalystAgent(client, registry, AgentConfig())
    result = agent.run("Chart it and then recompute.", ecommerce_context)

    assert result.success is True
    assert result.duplicate_recoveries == 1
    assert result.chart_call_count == 1
    assert result.chart_refs == ("chart-1",)
    assert result.sql_call_count == 2
    assert len([call for call in executed if call.name == "create_chart"]) == 1
    assert not any(step.tool_name == "create_chart" and not step.success for step in result.steps)


def test_independent_analysis_sessions_do_not_share_recovery_cache() -> None:
    first_df = load_csv(SAMPLE_DATASET_PATH)
    second_df = load_csv(SAMPLE_DATASET_PATH)
    first_ctx = AnalysisContext(first_df, dataset_id="session_one")
    second_ctx = AnalysisContext(second_df, dataset_id="session_two")
    registry, executed = make_registry_and_spy()

    def steps(prefix: str) -> list[Any]:
        return [
            tool_response(tool_call(f"{prefix}-1", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call(f"{prefix}-2", "execute_sql", {"sql": BENCHMARK_SQL})),
            text_response(FINAL_ANSWER),
        ]

    client = FakeLLMClient(steps("run1") + steps("run2"))
    agent = DataAnalystAgent(client, registry, AgentConfig())

    first = agent.run(QUESTION, first_ctx)
    second = agent.run(QUESTION, second_ctx)

    assert first.success is True and second.success is True
    assert first.duplicate_recoveries == 1
    assert second.duplicate_recoveries == 1
    assert first.sql_call_count == 1 and second.sql_call_count == 1
    assert len(executed) == 2  # one real SQL execution per independent session
    first_info = first.steps[3].recovery_info
    second_info = second.steps[3].recovery_info
    assert first_info["original_tool_call_id"] == "run1-1"
    assert second_info["original_tool_call_id"] == "run2-1"
    assert first_info["original_result_id"] == "sql-1"
    assert second_info["original_result_id"] == "sql-1"
    assert client.requests[0].tools == client.requests[3].tools


def test_context_change_allows_new_execution_of_same_arguments(
    ecommerce_context: AnalysisContext,
) -> None:
    registry, executed = make_registry_and_spy()
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "execute_sql", {"sql": BENCHMARK_SQL})),
            text_response(FINAL_ANSWER),
            tool_response(tool_call("c2", "execute_sql", {"sql": BENCHMARK_SQL})),
            text_response(FINAL_ANSWER),
        ]
    )
    agent = DataAnalystAgent(client, registry, AgentConfig())
    fresh_context = AnalysisContext(ecommerce_context.dataset.copy(deep=True), dataset_id="new_df")

    first = agent.run(QUESTION, ecommerce_context)
    second = agent.run(QUESTION, fresh_context)

    assert first.success is True and second.success is True
    assert first.duplicate_recoveries == 0 and second.duplicate_recoveries == 0
    assert first.sql_call_count == 1 and second.sql_call_count == 1
    assert len(executed) == 2


def test_truncated_result_warnings_are_preserved_on_recovery(
    ecommerce_context: AnalysisContext,
) -> None:
    registry, executed = make_registry_and_spy(output_budget_bytes=900)
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("c2", "execute_sql", {"sql": BENCHMARK_SQL})),
            text_response("Partial preview only; totals may be incomplete."),
        ]
    )
    agent = DataAnalystAgent(client, registry, AgentConfig())
    result = agent.run(QUESTION, ecommerce_context)

    assert result.success is True
    assert result.duplicate_recoveries == 1
    assert result.sql_call_count == 1
    assert len(executed) == 1
    recovery_step = result.steps[3]
    assert recovery_step.recovery_info["incomplete"] is True
    assert recovery_step.recovery_info["original_result_id"] == "sql-1"
    recovered = json.loads(client.requests[2].messages[5].content or "{}")
    assert recovered["tool_call_id"] == "c2"
    assert recovered["truncated"] is True
    assert recovered["omitted"]
    assert TRUNCATION_WARNING in recovered["warnings"]
    assert any("incomplete/truncated preview" in warning.lower() for warning in recovery_step.warnings)
    assert recovered["data"]["result_id"] == "sql-1"
    assert recovered["data"]["result_complete"] is False
    assert recovered["data"]["unseen_result_rows"] is None
    assert recovered["data"]["completeness_status"] == "serialization_truncated"
    assert "reused" in recovery_step.recovery_info
    assert "reused" in (client.requests[2].messages[6].content or "").lower()


def test_budget_enforcement_never_drops_canonical_truncation_warning() -> None:
    from src.ai.tool_schemas import ToolResult

    result = ToolResult(
        tool_call_id="c1",
        tool_name="execute_sql",
        success=True,
        data={"result_id": "sql-1", "preview_rows": [{"country": "Spain", "total_revenue": 330436.69}]},
        warnings=("Custom warning.", TRUNCATION_WARNING),
        truncated=True,
        omitted=("data.preview_rows",),
        artifact_refs={"result_id": "sql-1"},
        output_budget_bytes=400,
    )
    payload = json.loads(result.to_json())
    assert payload["truncated"] is True
    assert TRUNCATION_WARNING in payload["warnings"]
    assert len(result.to_json().encode("utf-8")) <= 400


def test_chart_generation_after_sql_reuse(
    ecommerce_context: AnalysisContext,
) -> None:
    registry, executed = make_registry_and_spy()
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("c2", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("c3", "create_chart", CHART_ARGS)),
            text_response("Spain leads; the bar chart shows all five country totals."),
        ]
    )
    agent = DataAnalystAgent(client, registry, AgentConfig())
    result = agent.run("Show a bar chart of total revenue by country.", ecommerce_context)

    assert result.success is True
    assert result.duplicate_recoveries == 1
    assert result.sql_call_count == 1
    assert result.chart_call_count == 1
    assert result.sql_result_refs == ("sql-1",)
    assert result.chart_refs == ("chart-1",)
    assert len([call for call in executed if call.name == "execute_sql"]) == 1
    assert len([call for call in executed if call.name == "create_chart"]) == 1
    recovery = next(s for s in result.steps if s.step_type == "duplicate_recovery")
    assert recovery.tool_name == "execute_sql"
    assert recovery.recovery_info["original_tool_call_id"] == "c1"
    assert recovery.recovery_info["new_tool_call_id"] == "c2"
    chart = ecommerce_context.get_chart_artifact("chart-1")
    assert chart is not None
    assert chart.source_id == "sql-1"
    assert list(chart.figure.data[0].x) == [country for country, _ in EXPECTED_BARS]


def test_identical_successful_chart_request_is_recovered_once(
    ecommerce_context: AnalysisContext,
) -> None:
    registry, executed = make_registry_and_spy()
    chart_args_str = json.dumps(CHART_ARGS, separators=(",", ":"))
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("c2", "create_chart", chart_args_str)),
            tool_response(tool_call("c3", "create_chart", chart_args_str)),
            text_response("The bar chart from sql-1 is ready."),
        ]
    )
    agent = DataAnalystAgent(client, registry, AgentConfig())
    result = agent.run("Show a bar chart.", ecommerce_context)

    assert result.success is True
    assert result.duplicate_recoveries == 1
    assert result.sql_call_count == 1
    assert result.chart_call_count == 1
    assert result.chart_refs == ("chart-1",)
    assert len([call for call in executed if call.name == "create_chart"]) == 1
    recovery = next(s for s in result.steps if s.step_type == "duplicate_recovery")
    assert recovery.tool_name == "create_chart"
    assert recovery.artifact_refs == {"chart_id": "chart-1", "result_id": "sql-1"}
    assert recovery.recovery_info["original_tool_call_id"] == "c2"
    assert recovery.recovery_info["new_tool_call_id"] == "c3"
    recovered_message = client.requests[3].messages[7]
    assert recovered_message.tool_call_id == "c3"
    recovered = json.loads(recovered_message.content or "{}")
    assert recovered["data"]["chart_id"] == "chart-1"
    assert recovered["data"]["reuse_notice"]["original_result_id"] == "sql-1"


def test_duplicate_tool_call_ids_remain_invalid_after_successful_execution(
    ecommerce_context: AnalysisContext,
) -> None:
    registry, executed = make_registry_and_spy()
    client = FakeLLMClient(
        [
            tool_response(tool_call("same-id", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("same-id", "execute_sql", {"sql": BENCHMARK_SQL})),
        ]
    )
    agent = DataAnalystAgent(client, registry, AgentConfig())
    result = agent.run(QUESTION, ecommerce_context)

    assert result.success is False
    assert result.termination_reason == "invalid_response"
    assert result.error is not None and result.error.code == "DUPLICATE_TOOL_CALL_ID"
    assert result.duplicate_recoveries == 0
    assert result.sql_call_count == 1
    assert len(executed) == 1

    batch_client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(
                tool_call("dup", "execute_sql", {"sql": AVERAGE_SQL}),
                tool_call("dup", "get_dataset_schema", {}),
            ),
        ]
    )
    batch_agent = DataAnalystAgent(batch_client, build_default_registry(), AgentConfig())
    batch_result = batch_agent.run(QUESTION, ecommerce_context)
    assert batch_result.termination_reason == "invalid_response"
    assert batch_result.error is not None and batch_result.error.code == "DUPLICATE_TOOL_CALL_ID"
    assert batch_result.duplicate_recoveries == 0


def test_llm_budget_exhaustion_during_recovery(ecommerce_context: AnalysisContext) -> None:
    registry, executed = make_registry_and_spy()
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("c2", "execute_sql", {"sql": BENCHMARK_SQL})),
            text_response("Never reached."),
        ]
    )
    agent = DataAnalystAgent(client, registry, AgentConfig(max_llm_calls=2))
    result = agent.run(QUESTION, ecommerce_context)

    assert result.success is False
    assert result.termination_reason == "max_llm_calls"
    assert result.final_answer is None
    assert result.duplicate_recoveries == 1
    assert result.sql_call_count == 1
    assert len(executed) == 1
    assert result.llm_call_count == 2
    assert client.call_count == 2


def test_llm_budget_exhaustion_during_tool_free_finalization(
    ecommerce_context: AnalysisContext,
) -> None:
    registry, executed = make_registry_and_spy()
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("c2", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("c3", "execute_sql", {"sql": BENCHMARK_SQL})),
        ]
    )
    agent = DataAnalystAgent(client, registry, AgentConfig(max_llm_calls=3))
    result = agent.run(QUESTION, ecommerce_context)

    assert result.success is False
    assert result.termination_reason == "max_llm_calls"
    assert result.final_answer is None
    assert result.duplicate_recoveries == 1
    assert result.sql_call_count == 1
    assert len(executed) == 1
    assert result.llm_call_count == 3
