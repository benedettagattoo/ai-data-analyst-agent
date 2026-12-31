"""Offline tests for token-efficient, evidence-preserving agent requests."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from src.ai import (
    AIRateLimitError,
    AnalysisContext,
    DataAnalystAgent,
    build_default_registry,
)
from src.ai.agent_schemas import AgentConfig
from src.ai.context_optimization import compact_tool_message
from src.ai.groq_client import _build_messages
from src.data_loader import get_dataset_metadata, get_descriptive_statistics, load_csv
from src.ui.sample_data import SAMPLE_DATASET_PATH
from tests.fake_llm_client import FakeLLMClient, text_response, tool_call, tool_response

pytestmark = pytest.mark.usefixtures("isolated_ai_env")

ANNUAL_SQL = (
    "SELECT CAST(SUBSTR(order_date, 1, 4) AS INTEGER) AS year, "
    "ROUND(SUM(revenue), 2) AS total_revenue "
    "FROM dataset GROUP BY year ORDER BY year"
)
MONTHLY_SQL = (
    "SELECT SUBSTR(order_date, 1, 7) AS month, "
    "ROUND(SUM(revenue), 2) AS monthly_revenue "
    "FROM dataset GROUP BY month ORDER BY month"
)
CHART_ARGS = {
    "source": "sql_result",
    "sql_result_id": "sql-2",
    "chart_spec": {
        "chart_type": "line",
        "x": "month",
        "y": "monthly_revenue",
        "aggregation": "none",
        "sort": "none",
    },
}


@pytest.fixture
def ecommerce_context() -> AnalysisContext:
    df = load_csv(SAMPLE_DATASET_PATH)
    return AnalysisContext(
        df,
        dataset_id="ecommerce_sample",
        dataset_metadata=get_dataset_metadata(df, source_name="ecommerce_sales_sample.csv"),
        descriptive_statistics=get_descriptive_statistics(df),
    )


def _assert_valid_message_ordering(request: Any) -> None:
    messages = list(request.messages)
    assert messages[0].role == "system"
    assert messages[1].role == "user"
    call_ids: list[str] = []
    tool_ids: list[str] = []
    for message in messages:
        if message.role == "assistant" and message.tool_calls:
            call_ids.extend(call.id for call in message.tool_calls)
        elif message.role == "tool":
            assert message.tool_call_id
            tool_ids.append(message.tool_call_id)
    assert call_ids == tool_ids
    provider_messages = _build_messages(messages)
    assert all(isinstance(item, dict) for item in provider_messages)


def _tool_json(request: Any, index: int) -> dict[str, Any]:
    messages = [message for message in request.messages if message.role == "tool"]
    return json.loads(messages[index].content or "{}")


def test_dynamic_tool_selection_drops_one_shot_inspection_after_success(
    ecommerce_context: AnalysisContext,
) -> None:
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "get_dataset_schema", {})),
            tool_response(tool_call("c2", "execute_sql", {"sql": ANNUAL_SQL})),
            text_response("Revenue declined slightly."),
        ]
    )
    result = DataAnalystAgent(client, build_default_registry(), AgentConfig()).run(
        "Compare 2024 and 2025 revenue.", ecommerce_context
    )
    assert result.success is True
    assert [d.name for d in client.requests[0].tools] == [
        "get_dataset_schema",
        "get_dataset_profile",
        "execute_sql",
        "create_chart",
    ]
    assert [d.name for d in client.requests[1].tools] == [
        "get_dataset_profile",
        "execute_sql",
        "create_chart",
    ]
    assert [d.name for d in client.requests[2].tools] == [
        "get_dataset_profile",
        "execute_sql",
        "create_chart",
    ]
    for request in client.requests:
        _assert_valid_message_ordering(request)


def test_failed_inspection_tool_remains_advertised(ecommerce_context: AnalysisContext) -> None:
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "get_dataset_schema", {"columns": ["revenue"]})),
            tool_response(tool_call("c2", "get_dataset_schema", {})),
            text_response("Done."),
        ]
    )
    result = DataAnalystAgent(client, build_default_registry(), AgentConfig()).run(
        "Inspect the schema.", ecommerce_context
    )
    assert result.success is True
    assert "get_dataset_schema" in [d.name for d in client.requests[1].tools]
    assert "get_dataset_profile" in [d.name for d in client.requests[1].tools]
    assert "get_dataset_schema" not in [d.name for d in client.requests[2].tools]


def test_final_answer_only_request_uses_no_tool_definitions() -> None:
    df = pd.DataFrame({"country": ["Spain", "France"], "revenue": [10, 20]})
    context = AnalysisContext(df, dataset_id="unit_sales")
    sql = "SELECT country, SUM(revenue) AS total_revenue FROM dataset GROUP BY country"
    steps: list[Any] = [
        tool_response(tool_call("c1", "execute_sql", {"sql": sql})),
        tool_response(tool_call("c2", "execute_sql", {"sql": sql})),
        tool_response(tool_call("c3", "execute_sql", {"sql": sql})),
        text_response("Spain 10, France 20."),
    ]
    client = FakeLLMClient(steps)
    config = AgentConfig(max_llm_calls=6)
    result = DataAnalystAgent(client, build_default_registry(), config).run(
        "Total revenue by country.", context
    )
    assert result.success is True
    assert result.duplicate_recoveries >= 1
    assert client.requests[-1].tools == ()
    _assert_valid_message_ordering(client.requests[-1])


def test_compact_tool_messages_preserve_evidence_and_metadata(
    ecommerce_context: AnalysisContext,
) -> None:
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "get_dataset_schema", {})),
            tool_response(tool_call("c2", "execute_sql", {"sql": ANNUAL_SQL})),
            tool_response(tool_call("c3", "execute_sql", {"sql": MONTHLY_SQL})),
            tool_response(tool_call("c4", "create_chart", CHART_ARGS)),
            AIRateLimitError("Provider quota exceeded."),
        ]
    )
    result = DataAnalystAgent(client, build_default_registry(), AgentConfig()).run(
        "Compare annual revenue and chart monthly revenue.", ecommerce_context
    )
    assert result.termination_reason == "rate_limit"
    assert result.sql_result_refs == ("sql-1", "sql-2")
    assert result.chart_refs == ("chart-1",)
    assert result.sql_call_count == 2
    assert result.chart_call_count == 1

    for request in client.requests:
        _assert_valid_message_ordering(request)

    schema = _tool_json(client.requests[1], 0)
    assert schema["tool_call_id"] == "c1"
    assert schema["data"]["column_names"] == list(ecommerce_context.dataset.columns)
    assert schema["data"]["column_types"]["revenue"] == "DOUBLE"
    assert "column_details" not in schema["data"]
    assert "duration" not in schema
    assert schema["truncated"] is False

    annual = _tool_json(client.requests[2], 1)
    assert annual["tool_call_id"] == "c2"
    annual_rows = annual["data"]["preview_rows"]
    assert annual_rows == [
        {"year": 2024, "total_revenue": 782899.04},
        {"year": 2025, "total_revenue": 777283.25},
    ]
    assert annual["data"]["result_complete"] is True
    assert annual["data"]["unseen_result_rows"] == 0
    assert annual["data"]["completeness_statement"]
    assert annual["data"]["dataset_quality"] == {
        "duplicate_rows": 25,
        "duplicates_removed": False,
        "duplicate_impact_on_query": "unknown",
    }
    assert "execution_duration_seconds" not in annual["data"]

    monthly = _tool_json(client.requests[3], 2)
    assert monthly["tool_call_id"] == "c3"
    assert monthly["data"]["returned_row_count"] == 24
    assert monthly["data"]["preview_limit"] == 20
    assert len(monthly["data"]["preview_rows"]) == 20
    assert monthly["data"]["preview_rows"][0]["month"] == "2024-01"
    assert monthly["data"]["preview_truncated"] is True
    assert monthly["data"]["result_complete"] is False
    assert monthly["data"]["unseen_result_rows"] == 4
    assert "preview-truncated" in monthly["data"]["completeness_statement"].lower()
    assert "dataset_quality" not in monthly["data"]
    assert "dataset_rows" not in monthly["data"]
    # The full 24-row frame remains in the local context and UI history.
    assert len(ecommerce_context.get_sql_result("sql-2").dataframe) == 24

    chart = _tool_json(client.requests[4], 3)
    assert chart["tool_call_id"] == "c4"
    assert chart["data"]["source"] == "sql_result"
    assert chart["data"]["source_id"] == "sql-2"
    assert chart["data"]["resolved_config"]["chart_type"] == "line"
    assert chart["data"]["resolved_config"]["plotted_row_count"] == 24
    assert "warnings" in chart
    # No truncation occurred, so the redundant all-false block is omitted.
    assert "truncation" not in chart["data"]

    # No full DataFrame, Plotly figure or HTML is ever serialized to the model.
    all_payloads = "\n".join(
        message.content or ""
        for request in client.requests
        for message in request.messages
        if message.role == "tool"
    )
    assert "plotly" not in all_payloads.lower()
    assert "<html" not in all_payloads.lower()


def test_compact_tool_message_strictly_shortens_standard_payload() -> None:
    frame = pd.DataFrame({"month": [f"2024-{m:02d}" for m in range(1, 13)], "revenue": [100.25] * 12})
    registry = build_default_registry()
    call = tool_call("c-compact", "execute_sql", {"sql": "SELECT * FROM dataset"})
    tool_result = registry.execute(call, AnalysisContext(frame, dataset_id="compact"))
    assert tool_result.success is True
    full = tool_result.to_json()
    compact = compact_tool_message(tool_result.to_dict())
    assert len(compact) < len(full)
    assert json.loads(compact)["data"]["preview_rows"] == json.loads(full)["data"]["preview_rows"]
