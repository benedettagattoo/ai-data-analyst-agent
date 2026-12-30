"""Regression tests for artifact reference finalization in the agent loop.

A real successful workflow (schema -> SQL -> SQL-derived chart -> answer) emitted
"Omitted 1 stale artifact reference(s) invalidated during this run." even though
the SQL result and chart were both valid. These tests reproduce that workflow and
verify deduplication of valid references while preserving genuine invalidation.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.ai import AnalysisContext, DataAnalystAgent, ToolCall, build_default_registry
from src.ai.agent_schemas import AgentConfig
from src.data_loader import get_dataset_metadata, get_descriptive_statistics, load_csv
from src.ui.sample_data import SAMPLE_DATASET_PATH
from tests.fake_llm_client import FakeLLMClient, text_response, tool_call, tool_response

pytestmark = pytest.mark.usefixtures("isolated_ai_env")

MARGIN_SQL = (
    "SELECT\n"
    "    country,\n"
    "    SUM(profit) AS total_profit,\n"
    "    SUM(revenue) AS total_revenue,\n"
    "    CASE\n"
    "        WHEN SUM(revenue) = 0 THEN NULL\n"
    "        ELSE (SUM(profit) / SUM(revenue)) * 100\n"
    "    END AS profit_margin_pct\n"
    "FROM dataset\n"
    "GROUP BY country\n"
    "ORDER BY profit_margin_pct DESC"
)

CHART_ARGS = {
    "source": "sql_result",
    "sql_result_id": "sql-1",
    "chart_spec": {
        "chart_type": "bar",
        "x": "country",
        "y": "profit_margin_pct",
        "aggregation": "none",
    },
}

FINAL_ANSWER = (
    "Italy has the highest profit margin at 34.27%, followed by France at 34.07%, "
    "Netherlands at 33.81%, Germany at 33.77% and Spain at 33.74%."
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


def make_spy_registry(**kwargs: Any) -> tuple[Any, list[ToolCall]]:
    registry = build_default_registry(**kwargs)
    calls: list[ToolCall] = []
    real_execute = registry.execute

    def spy_execute(call: ToolCall, context: AnalysisContext) -> Any:
        calls.append(call)
        return real_execute(call, context)

    registry.execute = spy_execute  # type: ignore[method-assign]
    return registry, calls


def test_real_workflow_has_no_spurious_stale_artifact_warning(
    ecommerce_context: AnalysisContext,
) -> None:
    """Reproduce the real agent workflow with one SQL execution and one chart."""
    registry, calls = make_spy_registry()
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "get_dataset_schema", {})),
            tool_response(tool_call("c2", "execute_sql", {"sql": MARGIN_SQL})),
            tool_response(tool_call("c3", "create_chart", CHART_ARGS)),
            text_response(FINAL_ANSWER),
        ]
    )
    result = DataAnalystAgent(client, registry, AgentConfig()).run(
        "Rank countries by profit margin and show a bar chart.",
        ecommerce_context,
    )

    assert result.success is True
    assert result.termination_reason == "completed"
    assert result.sql_call_count == 1
    assert result.chart_call_count == 1
    assert len(calls) == 3
    assert [call.name for call in calls] == ["get_dataset_schema", "execute_sql", "create_chart"]
    assert result.sql_result_refs == ("sql-1",)
    assert result.chart_refs == ("chart-1",)
    assert not any("stale artifact" in warning for warning in result.warnings)
    assert result.warnings == ()

    sql_step = next(step for step in result.steps if step.tool_name == "execute_sql")
    chart_step = next(step for step in result.steps if step.tool_name == "create_chart")
    assert sql_step.artifact_refs == {"result_id": "sql-1"}
    assert chart_step.artifact_refs == {"chart_id": "chart-1", "result_id": "sql-1"}


def test_duplicate_valid_sql_refs_across_multiple_charts_do_not_warn(
    ecommerce_context: AnalysisContext,
) -> None:
    """Repeated references to still-valid artifacts are counted only once."""
    registry, _ = make_spy_registry()
    line_chart_args = {
        "source": "sql_result",
        "sql_result_id": "sql-1",
        "chart_spec": {
            "chart_type": "line",
            "x": "country",
            "y": "profit_margin_pct",
            "aggregation": "none",
        },
    }
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "get_dataset_schema", {})),
            tool_response(tool_call("c2", "execute_sql", {"sql": MARGIN_SQL})),
            tool_response(tool_call("c3", "create_chart", CHART_ARGS)),
            tool_response(tool_call("c4", "create_chart", line_chart_args)),
            text_response(FINAL_ANSWER),
        ]
    )
    result = DataAnalystAgent(client, registry, AgentConfig()).run(
        "Rank countries by profit margin and show bar and line charts.",
        ecommerce_context,
    )

    assert result.success is True
    assert result.sql_call_count == 1
    assert result.chart_call_count == 2
    assert result.sql_result_refs == ("sql-1",)
    assert result.chart_refs == ("chart-1", "chart-2")
    assert result.warnings == ()
    chart_steps = [step for step in result.steps if step.tool_name == "create_chart"]
    assert [step.artifact_refs for step in chart_steps] == [
        {"chart_id": "chart-1", "result_id": "sql-1"},
        {"chart_id": "chart-2", "result_id": "sql-1"},
    ]


def test_genuine_stale_sql_reference_still_warns(
    ecommerce_context: AnalysisContext,
) -> None:
    """An evicted SQL result must be dropped and reported."""
    ecommerce_context.max_sql_results = 1
    registry, _ = make_spy_registry()
    second_sql = (
        "SELECT country, SUM(revenue) AS total_revenue FROM dataset "
        "GROUP BY country ORDER BY total_revenue DESC"
    )
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "get_dataset_schema", {})),
            tool_response(tool_call("c2", "execute_sql", {"sql": MARGIN_SQL})),
            tool_response(tool_call("c3", "execute_sql", {"sql": second_sql})),
            text_response("Second query returned revenue by country."),
        ]
    )
    result = DataAnalystAgent(client, registry, AgentConfig()).run(
        "Compute margins and then revenues by country.",
        ecommerce_context,
    )

    assert result.success is True
    assert result.sql_call_count == 2
    assert result.sql_result_refs == ("sql-2",)
    assert result.warnings == (
        "Omitted 1 stale artifact reference(s) invalidated during this run.",
    )
    sql_steps = [step for step in result.steps if step.tool_name == "execute_sql"]
    assert [step.artifact_refs for step in sql_steps] == [
        {},
        {"result_id": "sql-2"},
    ]


def test_genuine_stale_chart_reference_still_warns(
    ecommerce_context: AnalysisContext,
) -> None:
    """An evicted chart artifact must be dropped and reported."""
    ecommerce_context.max_chart_artifacts = 1
    registry, _ = make_spy_registry()
    first_chart = {
        "source": "original_dataset",
        "chart_spec": {
            "chart_type": "bar",
            "x": "country",
            "y": "profit",
            "aggregation": "sum",
        },
    }
    second_chart = {
        "source": "original_dataset",
        "chart_spec": {
            "chart_type": "bar",
            "x": "category",
            "y": "revenue",
            "aggregation": "sum",
        },
    }
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "get_dataset_schema", {})),
            tool_response(tool_call("c2", "create_chart", first_chart)),
            tool_response(tool_call("c3", "create_chart", second_chart)),
            text_response("Created two charts."),
        ]
    )
    result = DataAnalystAgent(client, registry, AgentConfig()).run(
        "Compare profit by country and revenue by category.",
        ecommerce_context,
    )

    assert result.success is True
    assert result.chart_call_count == 2
    assert result.chart_refs == ("chart-2",)
    assert result.warnings == (
        "Omitted 1 stale artifact reference(s) invalidated during this run.",
    )
    chart_steps = [step for step in result.steps if step.tool_name == "create_chart"]
    assert [step.artifact_refs for step in chart_steps] == [
        {},
        {"chart_id": "chart-2"},
    ]


def test_margin_sql_e2e_chart_labels_match_raw_percentage_points(
    ecommerce_context: AnalysisContext,
) -> None:
    """End-to-end offline margin workflow with explicit percentage-points format."""
    registry, _ = make_spy_registry()
    args = {
        **CHART_ARGS,
        "chart_spec": {
            **CHART_ARGS["chart_spec"],
            "value_format": {"kind": "percentage_points", "precision": 2},
        },
    }
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "get_dataset_schema", {})),
            tool_response(tool_call("c2", "execute_sql", {"sql": MARGIN_SQL})),
            tool_response(tool_call("c3", "create_chart", args)),
            text_response(FINAL_ANSWER),
        ]
    )
    result = DataAnalystAgent(client, registry, AgentConfig()).run(
        "Rank countries by profit margin and show a bar chart.",
        ecommerce_context,
    )

    assert result.success is True
    assert result.llm_call_count == 4
    assert result.sql_call_count == 1
    assert result.chart_call_count == 1
    assert result.sql_result_refs == ("sql-1",)
    assert result.chart_refs == ("chart-1",)
    assert result.warnings == ()

    sql_df = ecommerce_context.sql_result.dataframe
    assert sql_df is not None
    expected_countries = ["Italy", "France", "Netherlands", "Germany", "Spain"]
    expected_margins = [34.272407, 34.072635, 33.814726, 33.771862, 33.739280]
    assert sql_df["country"].tolist() == expected_countries
    assert sql_df["profit_margin_pct"].tolist() == pytest.approx(expected_margins, abs=1e-6)

    artifact = ecommerce_context.get_chart_artifact("chart-1")
    assert artifact is not None
    fig = artifact.figure
    assert fig.layout.title.text == "Profit Margin (%) by Country"
    assert fig.layout.xaxis.title.text == "Country"
    assert fig.layout.yaxis.title.text == "Profit Margin (%)"
    assert fig.layout.yaxis.tickformat == ",.2f"
    assert fig.layout.yaxis.ticksuffix == "%"
    trace = fig.data[0]
    assert list(trace.x) == expected_countries
    assert list(trace.y) == pytest.approx(expected_margins, abs=1e-6)
    assert list(trace.text) == ["34.27%", "34.07%", "33.81%", "33.77%", "33.74%"]
    assert "Profit Margin (%): %{customdata[3]}" in trace.hovertemplate
    assert [row[3] for row in trace.customdata] == list(trace.text)
    assert artifact.prepared.data["profit_margin_pct"].tolist() == pytest.approx(
        expected_margins, abs=1e-6
    )
