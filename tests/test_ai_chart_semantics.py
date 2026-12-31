"""Strict analytical chart semantics for AI-generated charts.

Covers the real profit-margin regression: an omitted metric/aggregation must
never silently become five alphabetical ``count_rows`` bars equal to 1.
"""

from __future__ import annotations

import json

import pytest

from src.ai import AnalysisContext, ToolCall, build_default_registry
from src.ai.agent import AgentConfig, DataAnalystAgent
from src.ai.groq_client import _serialize_tool_definition
from src.data_loader import load_csv
from src.ui.sample_data import SAMPLE_DATASET_PATH
from tests.fake_llm_client import FakeLLMClient, text_response, tool_call, tool_response

BENCHMARK_MARGIN_SQL = (
    "SELECT country, SUM(profit) AS total_profit, SUM(revenue) AS total_revenue, "
    "CASE WHEN SUM(revenue) = 0 THEN NULL ELSE SUM(profit) / SUM(revenue) END AS profit_margin "
    "FROM dataset GROUP BY country ORDER BY profit_margin DESC"
)
BENCHMARK_CHART_ARGS = {
    "source": "sql_result",
    "sql_result_id": "sql-1",
    "chart_spec": {
        "chart_type": "bar",
        "x": "country",
        "y": "profit_margin",
        "aggregation": "none",
        "sort": "y_desc",
        "value_format": {"kind": "percentage", "precision": 2},
    },
}
EXPECTED_COUNTRIES = ["Italy", "France", "Netherlands", "Germany", "Spain"]
EXPECTED_FRACTIONS = [
    0.34272407439023767,
    0.34072634940676405,
    0.33814726225880765,
    0.3377186162707404,
    0.33739279981287745,
]
EXPECTED_LABELS = ["34.27%", "34.07%", "33.81%", "33.77%", "33.74%"]


@pytest.fixture
def context() -> AnalysisContext:
    return AnalysisContext(load_csv(SAMPLE_DATASET_PATH), dataset_id="ecommerce_sample")


def execute_sql(context: AnalysisContext, sql: str = BENCHMARK_MARGIN_SQL) -> str:
    registry = build_default_registry()
    result = registry.execute(ToolCall("c-sql", "execute_sql", json.dumps({"sql": sql})), context)
    assert result.success is True, result.error
    return str(result.to_dict()["data"]["result_id"])


def create_chart(context: AnalysisContext, **chart_args: object) -> object:
    registry = build_default_registry()
    return registry.execute(
        ToolCall("c-chart", "create_chart", json.dumps(chart_args)), context
    )


def test_missing_metric_and_aggregation_are_recoverable_errors(context: AnalysisContext) -> None:
    execute_sql(context)
    title = "Profit Margin by Country (Total Profit / Total Revenue)"

    ambiguous = create_chart(
        context,
        source="sql_result",
        sql_result_id="sql-1",
        chart_spec={"chart_type": "bar", "x": "country", "title": title},
    )
    assert ambiguous.success is False
    assert ambiguous.error is not None
    assert ambiguous.error["code"] == "AMBIGUOUS_CHART_METRIC"
    message = ambiguous.error["message"]
    assert "'profit_margin'" in message
    assert "explicit" in message and "aggregation" in message
    assert "count_rows" in message
    assert context.chart_artifacts == {}

    missing_agg = create_chart(
        context,
        source="sql_result",
        sql_result_id="sql-1",
        chart_spec={"chart_type": "bar", "x": "country", "y": "profit_margin", "title": title},
    )
    assert missing_agg.success is False
    assert missing_agg.error is not None
    assert missing_agg.error["code"] == "MISSING_CHART_METRIC"
    assert "aggregation" in missing_agg.error["message"]

    for chart_type in ("line", "donut"):
        missing = create_chart(
            context,
            source="sql_result",
            sql_result_id="sql-1",
            chart_spec={"chart_type": chart_type, "x": "country", "title": title},
        )
        assert missing.success is False
        assert missing.error is not None
        assert missing.error["code"] in {"MISSING_CHART_METRIC", "AMBIGUOUS_CHART_METRIC"}


def test_explicit_count_rows_is_preserved(context: AnalysisContext) -> None:
    execute_sql(context)
    result = create_chart(
        context,
        source="sql_result",
        sql_result_id="sql-1",
        chart_spec={
            "chart_type": "bar",
            "x": "country",
            "aggregation": "count_rows",
            "sort": "none",
        },
    )
    assert result.success is True, result.error
    data = result.to_dict()["data"]
    assert data["resolved_config"]["aggregation"] == "count_rows"
    assert data["resolved_config"]["y"] is None
    assert data["preparation_warnings"] == []
    artifact = context.get_chart_artifact(data["chart_id"])
    assert artifact is not None
    assert list(artifact.figure.data[0].x) == sorted(EXPECTED_COUNTRIES)
    assert list(artifact.figure.data[0].y) == [1, 1, 1, 1, 1]
    assert artifact.figure.layout.yaxis.title.text == "Rows"


def test_explicit_raw_metric_produces_benchmark_bars_and_metadata(context: AnalysisContext) -> None:
    execute_sql(context)
    result = create_chart(context, **BENCHMARK_CHART_ARGS)
    assert result.success is True, result.error
    data = result.to_dict()["data"]
    assert data["chart_type"] == "bar"
    assert data["plotted_row_count"] == 5
    assert data["preparation_warnings"] == []
    assert data["resolved_config"] == {
        "chart_type": "bar",
        "source": "sql_result",
        "source_id": "sql-1",
        "x": "country",
        "y": "profit_margin",
        "aggregation": "none",
        "sort": "y_desc",
        "value_format": {"kind": "percentage", "precision": 2},
        "plotted_row_count": 5,
    }
    artifact = context.get_chart_artifact(data["chart_id"])
    assert artifact is not None
    assert artifact.spec.aggregation == "none"
    assert artifact.spec.y == "profit_margin"
    assert list(artifact.figure.data[0].x) == EXPECTED_COUNTRIES
    assert list(artifact.figure.data[0].y) == pytest.approx(EXPECTED_FRACTIONS, abs=1e-9)
    assert list(artifact.figure.data[0].text) == EXPECTED_LABELS
    assert artifact.figure.layout.yaxis.title.text == "Profit Margin"


def test_fraction_percentage_and_percentage_points_are_distinct(context: AnalysisContext) -> None:
    execute_sql(context)
    fraction = create_chart(context, **BENCHMARK_CHART_ARGS)
    assert fraction.success is True
    fraction_artifact = context.get_chart_artifact(fraction.to_dict()["data"]["chart_id"])
    assert fraction_artifact is not None
    assert list(fraction_artifact.figure.data[0].text) == EXPECTED_LABELS
    assert fraction_artifact.figure.data[0].y[0] == pytest.approx(0.3427, abs=1e-4)

    scaled_sql = (
        "SELECT country, SUM(profit) AS total_profit, SUM(revenue) AS total_revenue, "
        "CASE WHEN SUM(revenue) = 0 THEN NULL ELSE (SUM(profit) / SUM(revenue)) * 100 END "
        "AS profit_margin_pct FROM dataset GROUP BY country ORDER BY profit_margin_pct DESC"
    )
    execute_sql(context, scaled_sql)
    scaled = create_chart(
        context,
        source="sql_result",
        sql_result_id="sql-2",
        chart_spec={
            "chart_type": "bar",
            "x": "country",
            "y": "profit_margin_pct",
            "aggregation": "none",
            "sort": "y_desc",
            "value_format": {"kind": "percentage_points", "precision": 2},
        },
    )
    assert scaled.success is True, scaled.error
    scaled_artifact = context.get_chart_artifact(scaled.to_dict()["data"]["chart_id"])
    assert scaled_artifact is not None
    assert list(scaled_artifact.figure.data[0].text) == EXPECTED_LABELS
    assert scaled_artifact.figure.data[0].y[0] == pytest.approx(34.2724, abs=1e-4)


def test_sort_none_preserves_sql_row_order_and_y_desc_re_ranks(context: AnalysisContext) -> None:
    # Deliberately non-alphabetical, non-ranked SQL row order.
    sql = (
        "SELECT country, SUM(profit) AS total_profit, SUM(revenue) AS total_revenue, "
        "CASE WHEN SUM(revenue) = 0 THEN NULL ELSE SUM(profit) / SUM(revenue) END AS profit_margin "
        "FROM dataset GROUP BY country ORDER BY country DESC"
    )
    execute_sql(context, sql)
    preserved = create_chart(
        context,
        source="sql_result",
        sql_result_id="sql-1",
        chart_spec={
            "chart_type": "bar",
            "x": "country",
            "y": "profit_margin",
            "aggregation": "none",
            "sort": "none",
            "value_format": {"kind": "percentage", "precision": 2},
        },
    )
    assert preserved.success is True, preserved.error
    assert preserved.to_dict()["data"]["resolved_config"]["sort"] == "none"
    artifact = context.get_chart_artifact(preserved.to_dict()["data"]["chart_id"])
    assert artifact is not None
    assert list(artifact.figure.data[0].x) == sorted(EXPECTED_COUNTRIES, reverse=True)
    assert list(artifact.figure.data[0].text) != EXPECTED_LABELS

    ranked = create_chart(context, **{**BENCHMARK_CHART_ARGS, "sql_result_id": "sql-1"})
    assert ranked.success is True, ranked.error
    ranked_artifact = context.get_chart_artifact(ranked.to_dict()["data"]["chart_id"])
    assert ranked_artifact is not None
    assert list(ranked_artifact.figure.data[0].x) == EXPECTED_COUNTRIES
    assert list(ranked_artifact.figure.data[0].text) == EXPECTED_LABELS


def test_compact_schema_advertises_required_chart_fields_and_format_semantics() -> None:
    registry = build_default_registry()
    definition = registry.get("create_chart")
    assert definition is not None
    serialized = json.dumps(_serialize_tool_definition(definition), separators=(",", ":"))
    assert len(serialized) < 2200
    spec_schema = definition.parameters["properties"]["chart_spec"]
    assert set(spec_schema["required"]) == {"chart_type", "x", "y", "aggregation"}
    assert "sort" in spec_schema["properties"]
    assert "value_format" in spec_schema["properties"]
    assert "percentage=fraction" in serialized
    assert "percentage_points=already" in serialized
    assert '"sql_result_id"' in serialized
    assert '"source"' in serialized
    assert definition.validation_parameters is not None
    assert definition.validation_parameters["properties"]["chart_spec"]["required"] == ["chart_type"]


def test_agent_recovers_from_invalid_chart_request(context: AnalysisContext) -> None:
    execute_sql(context)
    client = FakeLLMClient([
        tool_response(tool_call("c1", "get_dataset_schema", {})),
        tool_response(tool_call("c2", "execute_sql", {"sql": BENCHMARK_MARGIN_SQL})),
        tool_response(
            tool_call(
                "c3",
                "create_chart",
                {
                    "source": "sql_result",
                    "sql_result_id": "sql-1",
                    "chart_spec": {
                        "chart_type": "bar",
                        "x": "country",
                        "title": "Profit Margin by Country",
                    },
                },
            )
        ),
        tool_response(tool_call("c4", "create_chart", BENCHMARK_CHART_ARGS)),
        text_response("Italy has the highest profit margin at 34.27%."),
    ])
    result = DataAnalystAgent(client, build_default_registry(), AgentConfig()).run(
        "Rank countries by profit margin and show a bar chart.", context
    )
    assert result.success is True
    assert result.chart_refs == ("chart-1",)
    chart_steps = [step for step in result.steps if step.tool_name == "create_chart"]
    assert [step.success for step in chart_steps] == [False, True]
    assert chart_steps[0].error_code == "AMBIGUOUS_CHART_METRIC"
    assert chart_steps[0].success is False
    assert chart_steps[1].success is True
    tool_messages = [m.content for m in client.requests[-1].messages if m.role == "tool"]
    assert "AMBIGUOUS_CHART_METRIC" in (tool_messages[-2] or "")
    assert '"resolved_config"' in (tool_messages[-1] or "")
    assert '"aggregation":"none"' in (tool_messages[-1] or "")
    artifact = context.get_chart_artifact("chart-1")
    assert artifact is not None
    assert list(artifact.figure.data[0].x) == EXPECTED_COUNTRIES
    assert list(artifact.figure.data[0].text) == EXPECTED_LABELS
