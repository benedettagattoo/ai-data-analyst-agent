"""End-to-end Phase 3 verification on the sample ecommerce dataset.

This test verifies *scripted orchestration* through real analytical tools with
only the LLM simulated. It is not a real model intelligence or answer-quality
evaluation: every model response is produced offline by a deterministic client.
"""

from __future__ import annotations

import json
import socket
from typing import Any

import pandas as pd
import pytest

from src.ai import AnalysisContext, DataAnalystAgent, ToolCall, build_default_registry
from src.ai.agent_schemas import AgentConfig
from src.data_loader import get_dataset_metadata, get_descriptive_statistics, load_csv
from src.ui.sample_data import SAMPLE_DATASET_PATH
from tests.fake_llm_client import FakeLLMClient, text_response, tool_call, tool_response, usage

pytestmark = pytest.mark.usefixtures("isolated_ai_env")

QUESTION = (
    "Which country generated the highest revenue? "
    "Show me a bar chart and explain the differences."
)

SQL_QUERY = (
    "SELECT\n    country,\n    ROUND(SUM(revenue), 2) AS total_revenue\n"
    "FROM dataset\nGROUP BY country\nORDER BY total_revenue DESC"
)

EXPECTED_BARS = [
    ("Spain", 330436.69),
    ("Germany", 329473.99),
    ("France", 307680.02),
    ("Italy", 305690.11),
    ("Netherlands", 286901.48),
]

FINAL_ANSWER = (
    "Spain generated the highest revenue (330,436.69 EUR), narrowly ahead of Germany "
    "(329,473.99 EUR), followed by France (307,680.02 EUR), Italy (305,690.11 EUR), and "
    "the Netherlands (286,901.48 EUR). The bar chart was generated from the stored SQL "
    "result. Observed totals reflect 25 exact duplicate rows and cancelled orders with "
    "0.00 recognized revenue; these differences do not establish causal drivers."
)


class EcommerceWorkflowClient(FakeLLMClient):
    """Deterministic scripted model driven only by the observable tool results."""

    def __init__(self) -> None:
        super().__init__([])

    def complete(self, request: Any) -> Any:
        self.requests.append(request)
        tool_messages = [m for m in request.messages if m.role == "tool"]
        count = len(tool_messages)

        if count == 0:
            return tool_response(
                tool_call("call-schema", "get_dataset_schema", {}),
                usage_value=usage(120, 14, 134),
            )
        if count == 1:
            return tool_response(
                tool_call("call-sql", "execute_sql", {"sql": SQL_QUERY}),
                usage_value=usage(220, 48, 268),
            )
        if count == 2:
            sql_payload = json.loads(tool_messages[-1].content or "{}")
            assert sql_payload["data"]["executed_sql"] == SQL_QUERY
            assert sql_payload["data"]["preview_rows"] == [
                {"country": country, "total_revenue": revenue}
                for country, revenue in EXPECTED_BARS
            ]
            result_id = sql_payload["data"]["result_id"]
            return tool_response(
                tool_call(
                    "call-chart",
                    "create_chart",
                    {
                        "source": "sql_result",
                        "sql_result_id": result_id,
                        "chart_spec": {
                            "chart_type": "bar",
                            "x": "country",
                            "y": "total_revenue",
                            "aggregation": "none",
                        },
                    },
                ),
                usage_value=usage(320, 52, 372),
            )
        if count == 3:
            return text_response(FINAL_ANSWER, usage_value=usage(410, 96, 506))
        raise AssertionError("Scripted workflow expected exactly four model calls.")


def test_phase3_scripted_e2e_ecommerce_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    # Hard guarantee: no real credentials, no .env reads and no network calls.
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    def blocked_connect(self: socket.socket, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("Network access is disabled in Phase 3 E2E verification.")

    monkeypatch.setattr(socket.socket, "connect", blocked_connect)

    df = load_csv(SAMPLE_DATASET_PATH)
    original = df.copy(deep=True)
    context = AnalysisContext(
        df,
        dataset_id="ecommerce_sales_sample",
        dataset_metadata=get_dataset_metadata(df, source_name="ecommerce_sales_sample.csv"),
        descriptive_statistics=get_descriptive_statistics(df),
    )
    registry = build_default_registry()
    registry_calls: list[ToolCall] = []
    real_execute = registry.execute

    def spy_execute(tool_call_obj: ToolCall, ctx: AnalysisContext) -> Any:
        assert ctx is context, "Every tool dispatch must use the trusted AnalysisContext."
        registry_calls.append(tool_call_obj)
        return real_execute(tool_call_obj, ctx)

    monkeypatch.setattr(registry, "execute", spy_execute)

    client = EcommerceWorkflowClient()
    agent = DataAnalystAgent(client, registry, AgentConfig())
    result = agent.run(QUESTION, context)

    # Orchestration completed through the expected four-step sequence.
    assert result.success is True
    assert result.termination_reason == "completed"
    assert result.error is None
    assert result.final_answer == FINAL_ANSWER
    assert result.llm_call_count == 4
    assert result.tool_call_count == 3
    assert result.sql_call_count == 1
    assert result.chart_call_count == 1
    assert client.call_count == 4

    tool_steps = [step for step in result.steps if step.step_type == "tool_call"]
    assert [step.tool_name for step in tool_steps] == [
        "get_dataset_schema",
        "execute_sql",
        "create_chart",
    ]
    assert [step.label for step in tool_steps] == [
        "Inspected dataset schema",
        "Executed SQL query",
        "Generated bar chart",
    ]
    assert result.steps[-1].label == "Prepared final answer"

    # All tool dispatches went through the registry with preserved identifiers.
    assert [call.id for call in registry_calls] == ["call-schema", "call-sql", "call-chart"]
    assert [call.name for call in registry_calls] == [
        "get_dataset_schema",
        "execute_sql",
        "create_chart",
    ]
    assert json.loads(registry_calls[1].arguments) == {"sql": SQL_QUERY}

    # Benchmark SQL results and chart bars.
    assert result.executed_sql == (SQL_QUERY,)
    assert len(result.sql_result_refs) == 1
    result_id = result.sql_result_refs[0]
    assert result.sql_result_refs == (context.sql_result_id,)
    stored_result = context.get_sql_result(result_id)
    assert stored_result.dataframe is not None
    assert list(stored_result.dataframe["country"])[:2] == ["Spain", "Germany"]
    assert list(stored_result.dataframe["total_revenue"])[:2] == [330436.69, 329473.99]

    assert len(result.chart_refs) == 1
    chart_id = result.chart_refs[0]
    artifact = context.get_chart_artifact(chart_id)
    assert artifact is not None
    assert artifact.source == "sql_result"
    assert artifact.source_id == result_id
    assert list(artifact.figure.data[0].x) == [country for country, _ in EXPECTED_BARS]
    assert list(artifact.figure.data[0].y) == [revenue for _, revenue in EXPECTED_BARS]
    assert len(artifact.figure.data[0].x) == 5
    assert tool_steps[2].artifact_refs == {"chart_id": chart_id, "result_id": result_id}

    # Dataset immutability and provider-independent token accounting.
    pd.testing.assert_frame_equal(context.dataset, original)
    assert df.shape == (5000, 16)
    assert result.token_usage.prompt_tokens == 120 + 220 + 320 + 410
    assert result.token_usage.completion_tokens == 14 + 48 + 52 + 96
    assert result.token_usage.total_tokens == 134 + 268 + 372 + 506
    assert result.token_usage.reported_calls == 4

    # Strict JSON metadata without duplicating frames or figures.
    serialized = result.to_json()
    parsed = json.loads(serialized, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert parsed["success"] is True
    assert parsed["sql_result_refs"] == [result_id]
    assert parsed["chart_refs"] == [chart_id]
    assert "figure" not in serialized
    assert "prepared" not in serialized
