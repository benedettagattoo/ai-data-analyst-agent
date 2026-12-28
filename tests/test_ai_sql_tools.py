"""Unit/integration tests for the deterministic SQL tool and result lifecycle."""

from __future__ import annotations

import json
from decimal import Decimal

import pandas as pd
import pytest

from src.ai import (
    AI_SQL_MAX_ROWS,
    AI_SQL_PREVIEW_ROWS,
    AI_SQL_TIMEOUT_SECONDS,
    AnalysisContext,
    ToolCall,
    build_default_registry,
)
from src.data_loader import load_csv
from src.sql_engine import execute_query
from src.ui.sample_data import SAMPLE_DATASET_PATH

COUNTRY_QUERY = (
    "SELECT\n    country,\n    ROUND(SUM(revenue), 2) AS total_revenue\n"
    "FROM dataset\nGROUP BY country\nORDER BY total_revenue DESC"
)


@pytest.fixture
def sample_context() -> AnalysisContext:
    return AnalysisContext(load_csv(SAMPLE_DATASET_PATH), dataset_id="ecommerce_sample")


def call(name: str, arguments: str, call_id: str = "call-1") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


def test_execute_sql_uses_engine_defaults_and_stores_full_result(sample_context: AnalysisContext) -> None:
    registry = build_default_registry()
    assert registry.config.sql_max_rows == AI_SQL_MAX_ROWS == 100
    assert registry.config.sql_timeout_seconds == AI_SQL_TIMEOUT_SECONDS == 5.0
    assert registry.config.sql_preview_rows == AI_SQL_PREVIEW_ROWS == 20

    result = registry.execute(call("execute_sql", json.dumps({"sql": COUNTRY_QUERY}), "call-sql"), sample_context)
    assert result.success is True
    assert result.tool_call_id == "call-sql"
    data = result.to_dict()["data"]
    assert data["executed_sql"] == COUNTRY_QUERY
    assert data["result_id"] == "sql-1"
    assert data["returned_row_count"] == 5
    assert data["columns"] == ["country", "total_revenue"]
    assert data["preview_row_count"] == 5
    assert data["preview_truncated"] is False
    assert data["engine_truncated"] is False
    assert data["execution_duration_seconds"] >= 0
    assert result.artifact_refs == {"result_id": "sql-1"}
    assert sample_context.sql_result_id == "sql-1"
    assert len(sample_context.sql_result.dataframe) == 5
    assert result.to_dict()["warnings"] == []
    assert json.loads(result.to_json(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_sql_preview_limit_and_engine_truncation_are_reported(sample_context: AnalysisContext) -> None:
    registry = build_default_registry(sql_max_rows=30, sql_preview_rows=10)
    query = "SELECT order_id, country, revenue FROM dataset ORDER BY order_id"
    result = registry.execute(call("execute_sql", json.dumps({"sql": query})), sample_context)
    assert result.success is True
    data = result.to_dict()["data"]
    assert data["returned_row_count"] == 30
    assert data["preview_row_count"] == 10
    assert data["preview_truncated"] is True
    assert data["engine_truncated"] is True
    assert data["limit_applied"] == 30
    assert len(sample_context.sql_result.dataframe) == 30
    assert any("truncated" in warning.lower() for warning in result.warnings)
    assert "rows_beyond_preview_limit" in data["omitted_information"]


def test_sql_errors_invalidate_stale_result_and_charts(sample_context: AnalysisContext) -> None:
    registry = build_default_registry()
    first = registry.execute(call("execute_sql", json.dumps({"sql": COUNTRY_QUERY}), "call-1"), sample_context)
    assert first.success is True
    result_id = first.to_dict()["data"]["result_id"]
    chart = registry.execute(
        call(
            "create_chart",
            json.dumps({
                "source": "sql_result",
                "sql_result_id": result_id,
                "chart_spec": {"chart_type": "bar", "x": "country", "y": "total_revenue", "aggregation": "none"},
            }),
            "call-chart",
        ),
        sample_context,
    )
    assert chart.success is True
    assert len(sample_context.chart_artifacts) == 1

    failed = registry.execute(call("execute_sql", '{"sql": "SELECT * FROM nonexistent_table"}', "call-bad"), sample_context)
    assert failed.success is False
    assert failed.tool_call_id == "call-bad"
    assert failed.error is not None
    assert isinstance(failed.error["code"], str)
    assert failed.error["message"]
    assert sample_context.sql_result is None
    assert sample_context.sql_result_id is None
    assert len(sample_context.chart_artifacts) == 0
    assert failed.to_dict()["data"] == {}
    assert "Traceback" not in failed.to_json()
    assert "/Users/" not in failed.to_json()

    stale = registry.execute(
        call(
            "create_chart",
            json.dumps({
                "source": "sql_result",
                "sql_result_id": result_id,
                "chart_spec": {"chart_type": "bar", "x": "country", "y": "total_revenue", "aggregation": "none"},
            }),
            "call-stale",
        ),
        sample_context,
    )
    assert stale.success is False
    assert stale.error is not None
    assert stale.error["code"] == "STALE_SQL_RESULT"


def test_successful_replacement_invalidates_old_sql_result_id(sample_context: AnalysisContext) -> None:
    registry = build_default_registry()
    first = registry.execute(call("execute_sql", json.dumps({"sql": COUNTRY_QUERY})), sample_context)
    old_id = first.to_dict()["data"]["result_id"]
    second = registry.execute(call("execute_sql", '{"sql": "SELECT COUNT(*) AS n FROM dataset"}'), sample_context)
    assert second.success is True
    new_id = second.to_dict()["data"]["result_id"]
    assert new_id != old_id
    assert sample_context.sql_result_id == new_id
    stale = registry.execute(
        call(
            "create_chart",
            json.dumps({
                "source": "sql_result",
                "sql_result_id": old_id,
                "chart_spec": {"chart_type": "bar", "x": "country", "y": "total_revenue", "aggregation": "none"},
            }),
        ),
        sample_context,
    )
    assert stale.success is False
    assert stale.error is not None
    assert stale.error["code"] == "STALE_SQL_RESULT"


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "   ",
        "DROP TABLE dataset",
        "UPDATE dataset SET revenue = 0",
        "SELECT * FROM '/etc/passwd'",
        "SELECT * FROM dataset; DROP TABLE dataset",
        "NOT VALID SQL",
    ],
)
def test_disallowed_or_invalid_sql_is_rejected(sample_context: AnalysisContext, sql: str) -> None:
    registry = build_default_registry()
    result = registry.execute(call("execute_sql", json.dumps({"sql": sql}), "call-reject"), sample_context)
    assert result.success is False
    assert result.tool_call_id == "call-reject"
    assert result.error is not None
    assert result.error["code"]
    assert sample_context.sql_result is None


def test_decimal_and_large_integer_precision_preserved_internally_and_json_safe() -> None:
    df = pd.DataFrame({
        "category": ["a", "a", "b"],
        "amount": [Decimal("12345678901234567890.12345678"), Decimal("0.00000001"), Decimal("99999999999999999999.99")],
        "big_int": [10**18, 10**18 + 1, 10**18 + 2],
    })
    context = AnalysisContext(df)
    result = build_default_registry().execute(
        call("execute_sql", json.dumps({"sql": "SELECT category, SUM(amount) AS total, MAX(big_int) AS big FROM dataset GROUP BY category ORDER BY category"})),
        context,
    )
    assert result.success is True
    data = result.to_dict()["data"]
    assert data["preview_rows"][0]["total"] == "12345678901234567890.12345679"
    assert data["preview_rows"][1]["total"] == "99999999999999999999.99000000"
    assert data["preview_rows"][0]["big"] == 10**18 + 1
    stored = context.sql_result.dataframe
    assert stored["total"].iloc[0] == Decimal("12345678901234567890.12345679")
    assert int(stored["big"].iloc[0]) == 10**18 + 1
    json.loads(result.to_json(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_nullable_integers_and_nulls_are_json_safe() -> None:
    df = pd.DataFrame({
        "group": ["a", "b", "c"],
        "value": pd.array([10**17, None, 3], dtype="Int64"),
        "note": ["ok", None, "fine"],
    })
    context = AnalysisContext(df)
    result = build_default_registry().execute(
        call("execute_sql", json.dumps({"sql": 'SELECT "group", value, note FROM dataset ORDER BY "group"'})),
        context,
    )
    assert result.success is True
    rows = result.to_dict()["data"]["preview_rows"]
    assert rows[0]["value"] == 10**17
    assert rows[1]["value"] is None
    assert rows[1]["note"] is None
    json.loads(result.to_json(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_execute_sql_routes_through_public_engine(sample_context: AnalysisContext, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ai.tools import sql_tools

    calls: list[object] = []

    def spy(df: pd.DataFrame, request, *, table_name: str = "dataset"):
        calls.append((df, request.sql, request.max_rows, request.timeout_seconds, table_name))
        return execute_query(df, request, table_name=table_name)

    monkeypatch.setattr(sql_tools, "execute_query", spy)
    result = build_default_registry().execute(call("execute_sql", '{"sql": "SELECT 1 AS ok"}'), sample_context)
    assert result.success is True
    assert len(calls) == 1
    assert calls[0][2] == AI_SQL_MAX_ROWS
    assert calls[0][3] == AI_SQL_TIMEOUT_SECONDS
    assert calls[0][4] == "dataset"


def test_execute_sql_does_not_mutate_dataset(sample_context: AnalysisContext) -> None:
    before = sample_context.dataset.copy(deep=True)
    registry = build_default_registry()
    for query in (COUNTRY_QUERY, "SELECT * FROM dataset WHERE revenue > 100", "DROP TABLE dataset"):
        registry.execute(call("execute_sql", json.dumps({"sql": query})), sample_context)
    pd.testing.assert_frame_equal(sample_context.dataset, before)
    assert sample_context.dataset.shape == (5000, 16)
