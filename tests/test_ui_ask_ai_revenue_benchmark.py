"""Offline end-to-end benchmark of the annual/monthly revenue workflow."""

from __future__ import annotations

import json
from typing import Any

from src.ai import AIRateLimitError
from src.ai.groq_client import _build_messages, _serialize_tool_definition
from src.ui import ai_service as service
from src.ui import ai_state as state
from tests.ask_ai_helpers import click_button, history_entries, make_app, submit_question
from tests.fake_llm_client import FakeLLMClient, text_response, tool_call, tool_response

REVENUE_QUESTION = (
    "How did total revenue evolve between 2024 and 2025?\n"
    "Calculate total revenue for each year and the\n"
    "year-over-year percentage growth.\n"
    "Create a line chart showing monthly revenue over\n"
    "the two years and summarize the main findings."
)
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
LINE_CHART_ARGS = {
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
INTERPRETATION = (
    "Total revenue was 782899.04 in 2024 and 777283.25 in 2025, a year-over-year "
    "decline of about 0.72%. Monthly revenue is shown for all 24 months from "
    "2024-01 through 2025-12."
)
EXPECTED_MONTHS = [f"{year}-{month:02d}" for year in (2024, 2025) for month in range(1, 13)]


def _estimated_request_chars(request: Any) -> dict[str, int]:
    messages = _build_messages(request.messages)
    tools = [_serialize_tool_definition(definition) for definition in request.tools]
    parts = {
        "system": sum(len(json.dumps(message, separators=(",", ":"))) for message in messages if message["role"] == "system"),
        "user": sum(len(json.dumps(message, separators=(",", ":"))) for message in messages if message["role"] == "user"),
        "assistant_tool_calls": sum(len(json.dumps(message, separators=(",", ":"))) for message in messages if message["role"] == "assistant"),
        "tool": sum(len(json.dumps(message, separators=(",", ":"))) for message in messages if message["role"] == "tool"),
        "tools": sum(len(json.dumps(tool, separators=(",", ":"))) for tool in tools),
    }
    parts["total"] = sum(parts.values())
    return parts


class BenchmarkFactory:
    """Script initial rate-limited analysis and one tool-free recovery."""

    def __init__(self) -> None:
        self.clients: list[FakeLLMClient] = []

    def __call__(self) -> FakeLLMClient:
        if not self.clients:
            steps: list[Any] = [
                tool_response(tool_call("c1", "get_dataset_schema", {})),
                tool_response(tool_call("c2", "execute_sql", {"sql": ANNUAL_SQL})),
                tool_response(tool_call("c3", "execute_sql", {"sql": MONTHLY_SQL})),
                tool_response(tool_call("c4", "create_chart", LINE_CHART_ARGS)),
                AIRateLimitError("Provider rate limit or free-tier quota exceeded."),
            ]
        else:
            steps = [text_response(INTERPRETATION)]
        client = FakeLLMClient(steps)
        client.model = "benchmark-scripted-model"
        self.clients.append(client)
        return client


def test_annual_monthly_revenue_benchmark_with_recovery() -> None:
    factory = BenchmarkFactory()
    app = make_app(client_factory=factory)
    submit_question(app, REVENUE_QUESTION)
    entry = history_entries(app)[0]

    assert entry["termination_reason"] == "rate_limit"
    assert state.RATE_LIMIT_PARTIAL_MESSAGE in [item.value for item in app.error]
    assert entry["metrics"]["llm_calls"] == 5
    assert entry["metrics"]["tool_calls"] == 4
    assert entry["metrics"]["sql_executions"] == 2
    assert entry["metrics"]["charts_generated"] == 1
    assert entry["charts"][0]["config"]["chart_type"] == "line"
    assert entry["charts"][0]["config"]["source_id"] == "sql-2"
    assert entry["charts"][0]["config"]["plotted_row_count"] == 24
    assert len(app.get("plotly_chart")) == 1

    click_button(app, "Generate interpretation")
    recovered = history_entries(app)[0]
    assert len(factory.clients) == 2
    assert factory.clients[0].call_count == 5
    assert factory.clients[1].call_count == 1
    assert factory.clients[1].requests[0].tools == ()
    assert recovered["interpretation_recovered"] is True
    assert recovered["final_answer"] == INTERPRETATION
    assert recovered["metrics"]["recovery_llm_calls"] == 1
    assert recovered["metrics"]["cumulative_llm_calls"] == 6
    assert recovered["metrics"]["sql_executions"] == 2
    assert recovered["metrics"]["charts_generated"] == 1

    # Exact local numerical evidence and preserved artifacts.
    assert len(recovered["sql_results"]) == 2
    annual = recovered["sql_results"][0]["dataframe"]
    assert annual.to_dict("records") == [
        {"year": 2024, "total_revenue": 782899.04},
        {"year": 2025, "total_revenue": 777283.25},
    ]
    yoy = (777283.25 - 782899.04) / 782899.04 * 100
    assert -0.73 < yoy < -0.71
    monthly = recovered["sql_results"][1]["dataframe"]
    assert len(monthly) == 24
    assert list(monthly["month"]) == EXPECTED_MONTHS
    assert monthly["monthly_revenue"].tolist()[0] == 55037.29
    assert monthly["monthly_revenue"].tolist()[-1] == 73112.62
    assert recovered["executed_sql"] == [ANNUAL_SQL, MONTHLY_SQL]

    # Recovery evidence contains all 24 monthly observations, compactly.
    evidence_json, limitations = service.build_recovery_evidence(recovered)
    evidence = json.loads(evidence_json)
    assert limitations == []
    assert [row[0] for row in evidence["sql_results"][1]["rows"]] == EXPECTED_MONTHS
    assert len(evidence["sql_results"][1]["rows"]) == 24
    assert evidence["charts"][0]["source_id"] == "sql-2"

    # Token-efficiency proxy: serialized request characters (not exact token counts).
    initial = [_estimated_request_chars(request) for request in factory.clients[0].requests]
    recovery_request = _estimated_request_chars(factory.clients[1].requests[0])
    assert sum(item["tools"] for item in initial) > 0
    assert recovery_request["tools"] == 0
    assert initial[-1]["total"] < 13000
    assert recovery_request["total"] < initial[-1]["total"]
