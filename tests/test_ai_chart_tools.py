"""Integration tests for deterministic chart generation from dataset and SQL results."""

from __future__ import annotations

import json
from decimal import Decimal

import pandas as pd
import plotly.graph_objects as go
import pytest

from src.ai import AnalysisContext, ToolCall, build_default_registry
from src.data_loader import load_csv
from src.ui.sample_data import SAMPLE_DATASET_PATH

COUNTRY_QUERY = (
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


@pytest.fixture
def sample_context() -> AnalysisContext:
    return AnalysisContext(load_csv(SAMPLE_DATASET_PATH), dataset_id="ecommerce_sample")


def call(name: str, arguments: str, call_id: str = "call-1") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


def sql_chart_args(result_id: str, **spec_overrides) -> str:
    spec = {"chart_type": "bar", "x": "country", "y": "total_revenue", "aggregation": "none"}
    spec.update(spec_overrides)
    return json.dumps({
        "source": "sql_result",
        "sql_result_id": result_id,
        "chart_spec": spec,
    })


def test_chart_from_sql_result_exact_bars_and_compact_metadata(sample_context: AnalysisContext) -> None:
    registry = build_default_registry()
    sql_result = registry.execute(call("execute_sql", json.dumps({"sql": COUNTRY_QUERY}), "call-sql"), sample_context)
    assert sql_result.success is True
    result_id = sql_result.to_dict()["data"]["result_id"]

    chart_result = registry.execute(call("create_chart", sql_chart_args(result_id), "call-chart"), sample_context)
    assert chart_result.success is True
    assert chart_result.tool_call_id == "call-chart"
    data = chart_result.to_dict()["data"]
    assert data["chart_type"] == "bar"
    assert data["source"] == "sql_result"
    assert data["source_id"] == result_id
    assert data["selected_columns"] == {"x": "country", "y": "total_revenue"}
    assert data["plotted_row_count"] == 5
    assert data["artifact_storage"] == "local_context_only"
    assert chart_result.artifact_refs == {"chart_id": data["chart_id"], "result_id": result_id}

    encoded = chart_result.to_json()
    assert "plotly" not in encoded.lower()
    assert "<html" not in encoded.lower()
    assert "330436.69" not in encoded
    assert len(encoded.encode("utf-8")) <= 8192

    artifact = sample_context.get_chart_artifact(data["chart_id"])
    assert artifact is not None
    assert isinstance(artifact.figure, go.Figure)
    assert len(artifact.figure.data) == 1
    bars = list(zip(artifact.figure.data[0].x, artifact.figure.data[0].y))
    assert bars == EXPECTED_BARS
    assert len(bars) == 5
    assert "bar" in artifact.figure.data[0].type
    assert artifact.size_bytes > 0
    assert sample_context.total_artifact_bytes == artifact.size_bytes


def test_chart_sort_none_preserves_sql_row_order(sample_context: AnalysisContext) -> None:
    registry = build_default_registry()
    sql_result = registry.execute(call("execute_sql", json.dumps({"sql": COUNTRY_QUERY})), sample_context)
    result_id = sql_result.to_dict()["data"]["result_id"]
    chart_result = registry.execute(
        call("create_chart", sql_chart_args(result_id, sort="none"), "call-sort"),
        sample_context,
    )
    assert chart_result.success is True
    artifact = sample_context.get_chart_artifact(chart_result.to_dict()["data"]["chart_id"])
    assert list(zip(artifact.prepared.data["country"], artifact.prepared.data["total_revenue"])) == EXPECTED_BARS


def test_chart_from_original_dataset(sample_context: AnalysisContext) -> None:
    registry = build_default_registry()
    result = registry.execute(
        call(
            "create_chart",
            json.dumps({
                "source": "original_dataset",
                "chart_spec": {
                    "chart_type": "bar",
                    "x": "country",
                    "y": "revenue",
                    "aggregation": "sum",
                    "top_n": 5,
                },
            }),
            "call-original",
        ),
        sample_context,
    )
    assert result.success is True
    data = result.to_dict()["data"]
    assert data["source"] == "original_dataset"
    assert data["source_id"] == "ecommerce_sample"
    assert data["chart_type"] == "bar"
    assert data["plotted_row_count"] == 5
    artifact = sample_context.get_chart_artifact(data["chart_id"])
    assert artifact is not None
    assert isinstance(artifact.figure, go.Figure)
    assert len(artifact.figure.data[0].x) == 5


@pytest.mark.parametrize(
    ("source", "extra", "expected_code"),
    [
        ("sql_result", {}, "MISSING_RESULT_ID"),
        ("sql_result", {"sql_result_id": ""}, "MISSING_RESULT_ID"),
        ("sql_result", {"sql_result_id": "sql-999"}, "STALE_SQL_RESULT"),
        ("sql_result", {"sql_result_id": "sql-2"}, "STALE_SQL_RESULT"),
        ("original_dataset", {"sql_result_id": "sql-1"}, "UNEXPECTED_ARGUMENT"),
        ("original_dataset", {"sql_result_id": 123}, "INVALID_ARGUMENT_TYPE"),
    ],
)
def test_stale_and_missing_sql_result_rejection(
    sample_context: AnalysisContext,
    source: str,
    extra: dict,
    expected_code: str,
) -> None:
    registry = build_default_registry()
    registry.execute(call("execute_sql", json.dumps({"sql": COUNTRY_QUERY})), sample_context)
    args = {
        "source": source,
        **extra,
        "chart_spec": {"chart_type": "bar", "x": "country", "y": "total_revenue", "aggregation": "none"},
    }
    result = registry.execute(call("create_chart", json.dumps(args), "call-stale"), sample_context)
    assert result.success is False
    assert result.tool_call_id == "call-stale"
    assert result.error is not None
    assert result.error["code"] == expected_code
    assert len(sample_context.chart_artifacts) == 0


def test_chart_spec_validated_against_selected_source(sample_context: AnalysisContext) -> None:
    registry = build_default_registry()
    sql_result = registry.execute(call("execute_sql", json.dumps({"sql": COUNTRY_QUERY})), sample_context)
    result_id = sql_result.to_dict()["data"]["result_id"]

    # Columns from the original dataset do not exist in the SQL result.
    wrong_column = registry.execute(
        call("create_chart", sql_chart_args(result_id, y="profit"), "call-wrong-sql"),
        sample_context,
    )
    assert wrong_column.success is False
    assert wrong_column.error is not None
    assert wrong_column.error["code"] == "INVALID_CHART_SPEC"

    # SQL result columns do not exist in the original dataset.
    wrong_original = registry.execute(
        call(
            "create_chart",
            json.dumps({
                "source": "original_dataset",
                "chart_spec": {"chart_type": "bar", "x": "country", "y": "total_revenue", "aggregation": "none"},
            }),
            "call-wrong-original",
        ),
        sample_context,
    )
    assert wrong_original.success is False
    assert wrong_original.error is not None
    assert wrong_original.error["code"] == "INVALID_CHART_SPEC"
    assert len(sample_context.chart_artifacts) == 0


def test_chart_artifact_bounds_and_eviction(sample_context: AnalysisContext) -> None:
    context = AnalysisContext(sample_context.dataset, max_chart_artifacts=2)
    registry = build_default_registry()
    for index in range(3):
        result = registry.execute(
            call(
                "create_chart",
                json.dumps({
                    "source": "original_dataset",
                    "chart_spec": {
                        "chart_type": "bar",
                        "x": "country",
                        "y": "revenue",
                        "aggregation": "sum",
                        "title": f"Chart {index}",
                    },
                }),
            ),
            context,
        )
        assert result.success is True
    assert context.chart_count == 2
    assert any("Evicted" in warning for warning in registry.execute(
        call(
            "create_chart",
            json.dumps({
                "source": "original_dataset",
                "chart_spec": {"chart_type": "bar", "x": "country", "y": "revenue", "aggregation": "sum"},
            }),
        ),
        context,
    ).warnings)

    small = AnalysisContext(sample_context.dataset, max_chart_data_rows=3)
    too_large = build_default_registry().execute(
        call(
            "create_chart",
            json.dumps({
                "source": "original_dataset",
                "chart_spec": {"chart_type": "bar", "x": "country", "y": "revenue", "aggregation": "sum"},
            }),
        ),
        small,
    )
    assert too_large.success is False
    assert too_large.error is not None
    assert too_large.error["code"] == "CHART_ARTIFACT_TOO_LARGE"


def test_chart_decimal_precision_warning_and_missing_values() -> None:
    df = pd.DataFrame({
        "group": ["a", "a", "b", None],
        "amount": [
            Decimal("12345678901234567890.12345678"),
            Decimal("0.00000001"),
            Decimal("99999999999999999999.99"),
            Decimal("1.00"),
        ],
    })
    context = AnalysisContext(df)
    registry = build_default_registry()
    sql_result = registry.execute(
        call(
            "execute_sql",
            json.dumps({
                "sql": (
                    'SELECT "group", SUM(amount) AS total FROM dataset '
                    'GROUP BY "group" ORDER BY "group"'
                )
            }),
        ),
        context,
    )
    assert sql_result.success is True
    result_id = sql_result.to_dict()["data"]["result_id"]
    chart = registry.execute(
        call(
            "create_chart",
            json.dumps({
                "source": "sql_result",
                "sql_result_id": result_id,
                "chart_spec": {"chart_type": "bar", "x": "group", "y": "total", "aggregation": "none", "sort": "none"},
            }),
        ),
        context,
    )
    assert chart.success is True
    artifact = context.get_chart_artifact(chart.to_dict()["data"]["chart_id"])
    assert artifact is not None
    assert artifact.prepared.data["total"].iloc[0] == Decimal("12345678901234567890.12345679")
    assert any("precision" in warning.lower() for warning in chart.warnings) or any(
        "precision" in warning.lower() for warning in chart.to_dict()["data"]["preparation_warnings"]
    )

    nullable = AnalysisContext(pd.DataFrame({"group": ["a", "b", None], "value": [1.0, None, 3.0]}))
    missing_chart = registry.execute(
        call(
            "create_chart",
            json.dumps({
                "source": "original_dataset",
                "chart_spec": {"chart_type": "bar", "x": "group", "y": "value", "aggregation": "none"},
            }),
        ),
        nullable,
    )
    assert missing_chart.success is True
    assert json.loads(missing_chart.to_json(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_chart_tools_do_not_mutate_dataset(sample_context: AnalysisContext) -> None:
    before = sample_context.dataset.copy(deep=True)
    registry = build_default_registry()
    registry.execute(call("execute_sql", json.dumps({"sql": COUNTRY_QUERY})), sample_context)
    result_id = sample_context.sql_result_id
    registry.execute(call("create_chart", sql_chart_args(result_id)), sample_context)
    registry.execute(
        call(
            "create_chart",
            json.dumps({
                "source": "original_dataset",
                "chart_spec": {"chart_type": "histogram", "x": "revenue", "bins": 10},
            }),
        ),
        sample_context,
    )
    pd.testing.assert_frame_equal(sample_context.dataset, before)
