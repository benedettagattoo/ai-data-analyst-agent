"""Offline regressions for bounded multi-result SQL storage in AnalysisContext.

Reproduces the real multi-query failure: an unrelated second execute_sql
invalidated sql-1 before create_chart referenced it, producing
STALE_SQL_RESULT and wasting the run's remaining provider quota.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.ai import AnalysisContext, DataAnalystAgent, ToolCall, build_default_registry
from src.ai.agent_schemas import AgentConfig
from src.ai.exceptions import AIRateLimitError
from src.data_loader import get_dataset_metadata, get_descriptive_statistics, load_csv
from src.sql_engine import SqlQueryRequest, execute_query
from src.ui.sample_data import SAMPLE_DATASET_PATH
from tests.fake_llm_client import FakeLLMClient, text_response, tool_call, tool_response

pytestmark = pytest.mark.usefixtures("isolated_ai_env")

MARGIN_SQL = (
    "SELECT country,\n"
    "       SUM(profit) AS total_profit,\n"
    "       SUM(revenue) AS total_revenue,\n"
    "       CASE WHEN SUM(revenue) = 0 THEN NULL\n"
    "       ELSE SUM(profit) / SUM(revenue) * 100\n"
    "       END AS profit_margin_pct\n"
    "FROM dataset\n"
    "GROUP BY country\n"
    "ORDER BY profit_margin_pct DESC"
)

COUNT_SQL = "SELECT COUNT(DISTINCT country) AS country_count FROM dataset"

CHART_ARGS = {
    "source": "sql_result",
    "sql_result_id": "sql-1",
    "chart_spec": {
        "chart_type": "bar",
        "x": "country",
        "y": "profit_margin_pct",
        "aggregation": "none",
        "value_format": {"kind": "percentage_points", "precision": 2},
    },
}

FINAL_ANSWER = (
    "Italy has the highest profit margin at 34.27% and Spain the lowest at 33.74%; "
    "there are 5 distinct countries."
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


def test_reported_multi_query_failure_repro_and_fix(
    ecommerce_context: AnalysisContext,
) -> None:
    """schema -> margin SQL -> count SQL -> chart from sql-1 -> final answer."""
    original_df = ecommerce_context.dataset.copy(deep=True)
    registry, calls = make_spy_registry()
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "get_dataset_schema", {})),
            tool_response(tool_call("c2", "execute_sql", {"sql": MARGIN_SQL})),
            tool_response(tool_call("c3", "execute_sql", {"sql": COUNT_SQL})),
            tool_response(tool_call("c4", "create_chart", CHART_ARGS)),
            text_response(FINAL_ANSWER),
        ]
    )
    result = DataAnalystAgent(client, registry, AgentConfig()).run(
        "Calculate profit margins by country, count countries, and show a bar chart.",
        ecommerce_context,
    )

    assert result.success is True
    assert result.termination_reason == "completed"
    assert result.final_answer == FINAL_ANSWER
    assert result.llm_call_count == 5
    assert result.sql_call_count == 2
    assert result.chart_call_count == 1
    assert [call.name for call in calls] == [
        "get_dataset_schema",
        "execute_sql",
        "execute_sql",
        "create_chart",
    ]
    assert result.sql_result_refs == ("sql-1", "sql-2")
    assert result.chart_refs == ("chart-1",)
    assert result.warnings == ()

    sql_1 = ecommerce_context.get_sql_result("sql-1")
    sql_2 = ecommerce_context.get_sql_result("sql-2")
    assert sql_1.dataframe is not None
    assert sql_2.dataframe is not None
    assert sql_1.dataframe["country"].tolist() == [
        "Italy",
        "France",
        "Netherlands",
        "Germany",
        "Spain",
    ]
    assert sql_2.dataframe["country_count"].tolist() == [5]

    artifact = ecommerce_context.get_chart_artifact("chart-1")
    assert artifact is not None
    assert artifact.source_id == "sql-1"
    fig = artifact.figure
    trace = fig.data[0]
    assert len(trace.x) == 5
    assert list(trace.x)[0] == "Italy"
    assert list(trace.x)[-1] == "Spain"
    assert list(trace.text) == ["34.27%", "34.07%", "33.81%", "33.77%", "33.74%"]
    assert fig.layout.yaxis.tickformat == ",.2f"
    assert fig.layout.yaxis.ticksuffix == "%"
    assert list(trace.y)[0] == pytest.approx(34.272407, abs=1e-5)
    assert list(trace.y)[-1] == pytest.approx(33.739280, abs=1e-5)

    chart_step = next(step for step in result.steps if step.tool_name == "create_chart")
    assert chart_step.success is True
    assert chart_step.artifact_refs == {"chart_id": "chart-1", "result_id": "sql-1"}
    assert ecommerce_context.dataset.equals(original_df)


def test_rate_limit_after_successful_tools_preserves_partial_artifacts(
    ecommerce_context: AnalysisContext,
) -> None:
    """A provider rate limit after valid tool calls keeps SQL/chart artifacts."""
    registry, calls = make_spy_registry()
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "get_dataset_schema", {})),
            tool_response(tool_call("c2", "execute_sql", {"sql": MARGIN_SQL})),
            tool_response(tool_call("c3", "execute_sql", {"sql": COUNT_SQL})),
            tool_response(tool_call("c4", "create_chart", CHART_ARGS)),
            AIRateLimitError(
                "Groq rate limit or free-tier quota exceeded. Wait before making another request."
            ),
        ]
    )
    result = DataAnalystAgent(client, registry, AgentConfig()).run(
        "Calculate profit margins by country, count countries, and show a bar chart.",
        ecommerce_context,
    )

    assert result.success is False
    assert result.termination_reason == "rate_limit"
    assert result.error is not None
    assert result.error.code == "RATE_LIMIT"
    assert result.final_answer is None
    assert result.sql_call_count == 2
    assert result.chart_call_count == 1
    assert len(calls) == 4
    assert result.sql_result_refs == ("sql-1", "sql-2")
    assert result.chart_refs == ("chart-1",)
    assert not any("stale artifact" in warning for warning in result.warnings)
    assert ecommerce_context.get_sql_result("sql-1").dataframe is not None
    assert ecommerce_context.get_chart_artifact("chart-1") is not None


def test_direct_context_multiple_results() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    context = AnalysisContext(df, dataset_id="sample")
    first = execute_query(df, SqlQueryRequest(sql=MARGIN_SQL))
    second = execute_query(df, SqlQueryRequest(sql=COUNT_SQL))
    id_1 = context.record_sql_result(first)
    id_2 = context.record_sql_result(second)

    assert id_1 == "sql-1"
    assert id_2 == "sql-2"
    assert context.get_sql_result("sql-1").dataframe is not None
    assert context.get_sql_result("sql-2").dataframe["country_count"].tolist() == [5]
    assert context.sql_result_id == "sql-2"
    assert context.sql_result is second
    assert context.get_sql_result("sql-1").dataframe is first.dataframe  # No DataFrame copy.
    assert context.sql_result_bytes > 0

    with pytest.raises(Exception) as unknown:
        context.get_sql_result("sql-999")
    assert unknown.value.code == "STALE_SQL_RESULT"
    assert context.sql_result_id == "sql-2"  # Never silently substitute the latest result.


def test_independent_contexts_and_dataset_reset() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    first = AnalysisContext(df, dataset_id="first")
    second = AnalysisContext(df, dataset_id="second")
    registry = build_default_registry()

    r1 = registry.execute(ToolCall("c1", "execute_sql", json.dumps({"sql": MARGIN_SQL})), first)
    r2 = registry.execute(ToolCall("c2", "execute_sql", json.dumps({"sql": COUNT_SQL})), second)
    assert r1.success is True and r2.success is True
    assert first.sql_result_ids == ("sql-1",)
    assert second.sql_result_ids == ("sql-1",)
    assert first.get_sql_result("sql-1").dataframe["country"].tolist()[0] == "Italy"
    assert second.get_sql_result("sql-1").dataframe["country_count"].tolist() == [5]
    with pytest.raises(Exception) as unknown:
        first.get_sql_result("sql-2")
    assert unknown.value.code == "STALE_SQL_RESULT"

    chart = registry.execute(
        ToolCall(
            "c3",
            "create_chart",
            json.dumps({**CHART_ARGS, "sql_result_id": "sql-1"}),
        ),
        first,
    )
    assert chart.success is True
    assert first.chart_count == 1
    assert second.chart_count == 0

    first.reset_dataset(df, dataset_id="first-reset")
    assert first.sql_result_ids == ()
    assert first.sql_result is None
    assert first.sql_result_id is None
    assert first.chart_count == 0
    assert first.scope_generation == 1
    assert second.sql_result_ids == ("sql-1",)
    assert second.chart_count == 0


def test_eviction_by_result_count_and_orphan_chart_cleanup() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    context = AnalysisContext(df, dataset_id="sample", max_sql_results=2)
    registry = build_default_registry()

    r1 = registry.execute(ToolCall("c1", "execute_sql", json.dumps({"sql": MARGIN_SQL})), context)
    assert r1.success is True
    chart_from_first = registry.execute(
        ToolCall("c2", "create_chart", json.dumps(CHART_ARGS)), context
    )
    assert chart_from_first.success is True
    assert context.get_chart_artifact("chart-1") is not None

    second = registry.execute(
        ToolCall(
            "c3",
            "execute_sql",
            json.dumps({"sql": "SELECT country, SUM(profit) AS total_profit FROM dataset GROUP BY country"}),
        ),
        context,
    )
    assert second.success is True
    chart_from_second = registry.execute(
        ToolCall(
            "c4",
            "create_chart",
            json.dumps({
                "source": "sql_result",
                "sql_result_id": "sql-2",
                "chart_spec": {
                    "chart_type": "bar",
                    "x": "country",
                    "y": "total_profit",
                    "aggregation": "none",
                },
            }),
        ),
        context,
    )
    assert chart_from_second.success is True
    assert context.sql_result_ids == ("sql-1", "sql-2")

    third = registry.execute(
        ToolCall("c5", "execute_sql", json.dumps({"sql": "SELECT SUM(profit) AS total_profit FROM dataset"})),
        context,
    )
    assert third.success is True
    assert context.sql_result_ids == ("sql-2", "sql-3")
    assert context.sql_result_id == "sql-3"
    assert any("Evicted oldest stored SQL result sql-1" in warning for warning in third.warnings)
    assert any(
        "Removed chart artifacts derived from evicted SQL results: chart-1" in w
        for w in third.warnings
    )
    assert context.get_chart_artifact("chart-1") is None
    assert context.get_chart_artifact("chart-2") is not None
    with pytest.raises(Exception) as evicted:
        context.get_sql_result("sql-1")
    assert evicted.value.code == "STALE_SQL_RESULT"


def test_eviction_by_memory_budget() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    tiny_result = execute_query(df, SqlQueryRequest(sql=COUNT_SQL))
    wide_result = execute_query(df, SqlQueryRequest(sql=MARGIN_SQL))
    small_size = int(tiny_result.dataframe.memory_usage(deep=True).sum())
    budget = small_size * 3
    context = AnalysisContext(df, dataset_id="sample", max_sql_result_bytes=budget)
    warnings: list[str] = []

    for result in (tiny_result, wide_result, tiny_result, tiny_result):
        context.record_sql_result(result, warnings=warnings)

    assert 0 < context.sql_result_bytes <= budget
    assert len(context.sql_results) <= context.max_sql_results
    assert any("Evicted oldest stored SQL result" in w for w in warnings)

    single = AnalysisContext(df, dataset_id="single", max_sql_result_bytes=small_size // 2)
    single_warnings: list[str] = []
    first_id = single.record_sql_result(wide_result, warnings=single_warnings)
    assert single.sql_result_ids == (first_id,)
    assert any("exceeds the" in w for w in single_warnings)


def test_failed_sql_and_chart_preserve_prior_results() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    context = AnalysisContext(df, dataset_id="sample")
    registry = build_default_registry()
    first = registry.execute(ToolCall("c1", "execute_sql", json.dumps({"sql": MARGIN_SQL})), context)
    chart = registry.execute(ToolCall("c2", "create_chart", json.dumps(CHART_ARGS)), context)
    failed = registry.execute(
        ToolCall("c3", "execute_sql", json.dumps({"sql": "SELECT * FROM nonexistent_table"})),
        context,
    )
    assert first.success is True and chart.success is True and failed.success is False
    assert context.sql_result_ids == ("sql-1",)
    assert context.chart_count == 1
    assert context.get_chart_artifact("chart-1") is not None


def test_duplicate_recovery_with_multiple_stored_results(
    ecommerce_context: AnalysisContext,
) -> None:
    registry, _ = make_spy_registry()
    client = FakeLLMClient([
        tool_response(tool_call("c1", "execute_sql", {"sql": MARGIN_SQL})),
        tool_response(tool_call("c2", "execute_sql", {"sql": COUNT_SQL})),
        tool_response(
            tool_call("c3", "create_chart", CHART_ARGS),
            tool_call("c4", "create_chart", CHART_ARGS),
        ),
        text_response("Recovered chart from sql-1 while sql-2 remains available."),
    ])
    result = DataAnalystAgent(client, registry, AgentConfig()).run(
        "Show margins from sql-1 and count countries.", ecommerce_context
    )

    assert result.success is True
    assert result.duplicate_recoveries == 1
    assert result.sql_result_refs == ("sql-1", "sql-2")
    assert result.chart_refs == ("chart-1",)
    assert result.chart_call_count == 1
    assert result.warnings == ()
    recovery = next(step for step in result.steps if step.step_type == "duplicate_recovery")
    assert recovery.recovery_info["reused"] is True
    assert recovery.recovery_info["original_tool_call_id"] == "c3"
    assert recovery.recovery_info["new_tool_call_id"] == "c4"


def test_artifact_finalization_with_multiple_results_and_eviction(
    ecommerce_context: AnalysisContext,
) -> None:
    ecommerce_context.max_sql_results = 1
    registry, _ = make_spy_registry()
    client = FakeLLMClient([
        tool_response(tool_call("c1", "execute_sql", {"sql": MARGIN_SQL})),
        tool_response(tool_call("c2", "execute_sql", {"sql": COUNT_SQL})),
        tool_response(tool_call("c3", "create_chart", CHART_ARGS)),
        text_response("Final answer."),
    ])
    result = DataAnalystAgent(client, registry, AgentConfig()).run(
        "Compute margins then count countries.", ecommerce_context
    )

    assert result.success is True
    assert result.sql_result_refs == ("sql-2",)
    assert result.chart_refs == ()
    assert any("stale artifact" in warning for warning in result.warnings)
    assert ecommerce_context.get_chart_artifact("chart-1") is None


def test_rate_limit_retry_after_metadata_and_no_raw_provider_message(
    ecommerce_context: AnalysisContext,
) -> None:
    import httpx
    from groq import RateLimitError

    from src.ai.exceptions import AIRateLimitError
    from src.ai.groq_client import _translate_error
    from src.ai.guardrails import client_error_details, map_client_error

    response = httpx.Response(
        429,
        headers={"retry-after": "12"},
        request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
    )
    sdk_error = RateLimitError("secret internal body gsk_live_abcdef123456", response=response, body=None)
    translated = _translate_error(sdk_error, "gsk_live_abcdef123456")
    assert isinstance(translated, AIRateLimitError)
    assert translated.retry_after_seconds == 12
    assert "gsk_live_abcdef123456" not in str(translated)
    reason, code, message = map_client_error(translated)
    assert (reason, code) == ("rate_limit", "RATE_LIMIT")
    assert "Retry after 12 seconds." in message
    assert client_error_details(translated) == {"retry_after_seconds": 12}
    assert client_error_details(ValueError("ordinary analytical failure")) == {}

    registry, _ = make_spy_registry()
    client = FakeLLMClient([
        tool_response(tool_call("c1", "execute_sql", {"sql": MARGIN_SQL})),
        tool_response(tool_call("c2", "execute_sql", {"sql": COUNT_SQL})),
        tool_response(tool_call("c3", "create_chart", CHART_ARGS)),
        AIRateLimitError("Provider quota exceeded", retry_after_seconds=12),
    ])
    result = DataAnalystAgent(client, registry, AgentConfig()).run(
        "Show margins by country.", ecommerce_context
    )
    assert result.termination_reason == "rate_limit"
    assert result.error is not None
    assert result.error.code == "RATE_LIMIT"
    assert result.error.details == {"retry_after_seconds": 12}
    assert "Retry after 12 seconds." in result.error.message
    assert result.sql_result_refs == ("sql-1", "sql-2")
    assert result.chart_refs == ("chart-1",)
    assert client.call_count == 4  # No automatic retry.


def test_compact_tool_schema_retains_full_chart_validation() -> None:
    import json as _json

    from src.ai.groq_client import _serialize_tool_definition

    registry = build_default_registry()
    chart_def = registry.get("create_chart")
    assert chart_def is not None
    serialized = _json.dumps(_serialize_tool_definition(chart_def), separators=(",", ":"))
    assert len(serialized) < 2200  # Compact advertised schema.
    assert set(chart_def.parameters["properties"]["chart_spec"]["properties"]) <= {
        "chart_type", "x", "y", "color", "aggregation", "title", "sort", "top_n",
        "value_format", "x_format", "y_format",
    }
    assert chart_def.validation_parameters is not None  # Full ChartSpec validation retained.

    df = load_csv(SAMPLE_DATASET_PATH)
    context = AnalysisContext(df, dataset_id="sample")
    registry.execute(ToolCall("c1", "execute_sql", _json.dumps({"sql": MARGIN_SQL})), context)
    advanced = {
        "source": "sql_result",
        "sql_result_id": "sql-1",
        "chart_spec": {
            "chart_type": "bar",
            "x": "country",
            "y": "profit_margin_pct",
            "aggregation": "none",
            "sort": "y_desc",
            "value_format": {"kind": "percentage_points", "precision": 2},
            "filters": [{"column": "country", "kind": "category_include", "values": ["Italy", "Spain"]}],
        },
    }
    ok = registry.execute(ToolCall("c2", "create_chart", _json.dumps(advanced)), context)
    assert ok.success is True
    bad = registry.execute(
        ToolCall(
            "c3",
            "create_chart",
            _json.dumps({**advanced, "chart_spec": {**advanced["chart_spec"], "sort": "invalid"}}),
        ),
        context,
    )
    assert bad.success is False
    assert bad.error is not None and bad.error["code"] == "INVALID_ARGUMENT_VALUE"
