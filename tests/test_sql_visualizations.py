"""Unit and Streamlit AppTest coverage for SQL result visualizations.

Phase 4 connects the SQL Workspace to the existing Chart Builder. These tests
cover source selection, state isolation, invalidation, raw-value plotting,
mutation safety, truncation warnings and exports.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import pytest
from streamlit.testing.v1 import AppTest

from src.data_loader import load_csv
from src.sql_engine import SqlQueryResult
from src.ui.chart_builder import (
    export_csv_bytes,
    export_html_bytes,
    get_column_groups,
    underlying_data_for_display,
)
from src.ui.pages import sql_workspace
from src.ui.sample_data import SAMPLE_DATASET_PATH
from src.ui.state import initialize_state
from src.ui.viz_sources import (
    ORIGINAL_SOURCE,
    SQL_FALLBACK_NOTICE,
    SQL_SOURCE,
    invalidate_sql_viz,
    is_visualizable_sql_result,
    register_sql_result,
    sql_result_identifier,
    sql_result_metadata,
    viz_get,
    viz_set,
)
from src.visualization import (
    TRUNCATED_SOURCE_WARNING,
    build_chart,
    supported_aggregations,
    validate_chart_spec,
)
from tests.test_sql_workspace import (
    APP_PATH,
    EXPECTED_COUNTRY_TOTALS,
    VERIFICATION_SQL,
    _app_with_dataset,
    _button,
    _go_to_page,
    _set_editor_and_run,
    _visible_text,
)


def _sample_df() -> pd.DataFrame:
    return load_csv(SAMPLE_DATASET_PATH)


def _sql_widget_key(field: str, *, source: str = SQL_SOURCE, nonce: int = 0) -> str:
    prefix = "viz_sql" if source == SQL_SOURCE else "viz_original"
    return f"{prefix}_{nonce}_{field}"


def _set_builder(app: AppTest, config: dict[str, Any], *, source: str = SQL_SOURCE) -> None:
    nonce_key = "viz_original_widget_nonce" if source == ORIGINAL_SOURCE else "viz_sql_widget_nonce"
    nonce = int(app.session_state.get(nonce_key, 0))
    for field, value in config.items():
        app.session_state[_sql_widget_key(field, source=source, nonce=nonce)] = value


def _generate(app: AppTest) -> None:
    _button(app, "Generate Chart").click().run()
    assert not app.exception, app.exception


def _active_prepared(app: AppTest, *, source: str = SQL_SOURCE):
    key = "viz_sql_last_prepared" if source == SQL_SOURCE else "viz_last_prepared"
    return app.session_state.get(key)


def _sql_result(
    df: pd.DataFrame,
    *,
    sql: str = "SELECT * FROM dataset",
    truncated: bool = False,
    limit_applied: int | None = None,
) -> SqlQueryResult:
    return SqlQueryResult(
        ok=True,
        sql=sql,
        dataframe=df,
        columns=list(df.columns),
        row_count=len(df),
        execution_ms=1.0,
        truncated=truncated,
        limit_applied=limit_applied,
        warnings=[],
    )


# ---------------------------------------------------------------------------
# Pure engine / state helper tests
# ---------------------------------------------------------------------------


def test_raw_mode_is_explicit_and_not_an_aggregation_function() -> None:
    assert "none" not in supported_aggregations()
    spec = {"chart_type": "bar", "x": "country", "y": "total_revenue", "aggregation": "none", "sort": "none"}
    df = pd.DataFrame(
        {
            "country": ["Spain", "Germany", "Spain"],
            "total_revenue": [330436.69, 329473.99, 100.0],
        }
    )
    assert validate_chart_spec(spec, df).ok

    fig, prepared = build_chart(df, spec)
    assert prepared.data["total_revenue"].tolist() == [330436.69, 329473.99, 100.0]
    assert list(prepared.data["country"]) == ["Spain", "Germany", "Spain"]
    assert len(fig.data[0].y) == 3
    assert prepared.applied_spec.top_n is None


def test_raw_mode_validation_rejects_incompatible_configuration() -> None:
    df = pd.DataFrame({"country": ["A", "B"], "total_revenue": [1.0, 2.0], "label": ["x", "y"]})
    base = {"chart_type": "bar", "x": "country", "y": "total_revenue", "aggregation": "none"}
    assert not validate_chart_spec({**base, "top_n": 1}, df).ok
    assert not validate_chart_spec({**base, "y": "label"}, df).ok
    assert not validate_chart_spec(
        {"chart_type": "line", "x": "country", "y": "total_revenue", "aggregation": "none", "time_grain": "month"},
        df,
    ).ok


def test_sql_source_helpers_build_independent_metadata_and_identifiers() -> None:
    st.session_state.clear()
    initialize_state()

    df1 = pd.DataFrame({"country": ["Spain"], "total_revenue": [330436.69]})
    df2 = pd.DataFrame({"country": ["Spain"], "total_revenue": [999.99]})
    r1 = _sql_result(df1, sql="SELECT 'Spain' AS country, 330436.69 AS total_revenue")
    r2 = _sql_result(df2, sql="SELECT 'Spain' AS country, 999.99 AS total_revenue", truncated=True, limit_applied=10)

    assert is_visualizable_sql_result(r1)
    failed = SqlQueryResult(
        ok=False,
        sql="BAD",
        dataframe=None,
        columns=[],
        row_count=0,
        execution_ms=0.0,
        truncated=False,
        limit_applied=None,
        error=None,
    )
    assert not is_visualizable_sql_result(failed)
    assert not is_visualizable_sql_result(_sql_result(pd.DataFrame({"a": pd.Series(dtype="float64")})))

    m1 = sql_result_metadata(r1)
    assert m1["source_name"] == SQL_SOURCE
    assert m1["source_kind"] == "sql_query_result"
    assert m1["rows"] == 1 and m1["columns"] == 2
    assert m1["source_sql"] == r1.sql
    assert m1["source_truncated"] is False
    m2 = sql_result_metadata(r2)
    assert m2["source_truncated"] is True
    assert m2["source_row_limit"] == 10
    assert m1["dtypes"] and m1["column_names"] == ["country", "total_revenue"]

    st.session_state["sql_result"] = r1
    id1 = sql_result_identifier(r1)
    st.session_state["sql_result"] = r2
    id2 = sql_result_identifier(r2)
    assert id1 and id2 and id1 != id2


def test_decimal_and_nullable_integer_preserve_raw_values_and_source_immutability() -> None:
    df = pd.DataFrame(
        {
            "grp": ["A", "B", "C"],
            "precise": pd.Series([Decimal("123.4567890123456789"), Decimal("0.0000000000000001"), None], dtype="object"),
            "count": pd.array([9007199254740993, 2, None], dtype="Int64"),
        }
    )
    original = df.copy(deep=True)
    groups = get_column_groups(df, {"dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()}})
    assert "precise" in groups.numeric and "precise" not in groups.categorical
    assert "count" in groups.numeric

    result = _sql_result(df, truncated=True, limit_applied=2)
    metadata = sql_result_metadata(result)
    fig, prepared = build_chart(
        df,
        {"chart_type": "bar", "x": "grp", "y": "precise", "aggregation": "none", "sort": "none"},
        dataset_metadata=metadata,
    )

    assert df.equals(original)
    assert prepared.data["precise"].tolist()[0] == Decimal("123.4567890123456789")
    assert prepared.data["precise"].tolist()[1] == Decimal("0.0000000000000001")

    int_fig, int_prepared = build_chart(
        df,
        {"chart_type": "bar", "x": "grp", "y": "count", "aggregation": "none", "sort": "none"},
        dataset_metadata=metadata,
    )
    assert int_prepared.data["count"].tolist()[:2] == [9007199254740993, 2]
    assert pd.isna(int_prepared.data["count"].iloc[2])
    assert int_fig.layout.meta["source_truncated"] is True
    assert TRUNCATED_SOURCE_WARNING in prepared.report.warnings
    assert any("64-bit floats" in warning for warning in prepared.report.warnings)
    assert fig.layout.meta["source_truncated"] is True
    assert TRUNCATED_SOURCE_WARNING in fig.layout.meta["warnings"]

    csv_text = export_csv_bytes(underlying_data_for_display(prepared)).decode("utf-8")
    assert "123.4567890123456789" in csv_text
    assert "9007199254740993" in export_csv_bytes(underlying_data_for_display(int_prepared)).decode("utf-8")
    html = export_html_bytes(fig, title="Precise").decode("utf-8")
    assert TRUNCATED_SOURCE_WARNING in html


def test_register_and_invalidate_sql_viz_isolate_original_config() -> None:
    st.session_state.clear()
    initialize_state()
    viz_set("chart_type", "line", source=ORIGINAL_SOURCE)
    viz_set("last_figure", "original-chart", source=ORIGINAL_SOURCE)
    viz_set("chart_type", "bar", source=SQL_SOURCE)
    viz_set("last_figure", "sql-chart", source=SQL_SOURCE)
    viz_set("filters", [{"id": 1, "kind": "missing"}], source=SQL_SOURCE)

    df1 = pd.DataFrame({"country": ["Spain"], "total_revenue": [330436.69]})
    r1 = _sql_result(df1)
    st.session_state["sql_result"] = r1
    register_sql_result(r1)
    assert viz_get("last_figure", source=ORIGINAL_SOURCE) == "original-chart"
    assert viz_get("chart_type", source=ORIGINAL_SOURCE) == "line"
    assert viz_get("last_figure", source=SQL_SOURCE) is None
    assert viz_get("filters", source=SQL_SOURCE) == []
    assert st.session_state["viz_sql_result_id"] == sql_result_identifier(r1)

    viz_set("last_figure", "sql-chart-2", source=SQL_SOURCE)
    st.session_state["viz_source"] = SQL_SOURCE
    invalidate_sql_viz()
    assert st.session_state["viz_source"] == ORIGINAL_SOURCE
    assert st.session_state["viz_source_notice"] == SQL_FALLBACK_NOTICE
    assert viz_get("last_figure", source=SQL_SOURCE) is None
    assert viz_get("last_figure", source=ORIGINAL_SOURCE) == "original-chart"


# ---------------------------------------------------------------------------
# Streamlit AppTest integration
# ---------------------------------------------------------------------------


def test_visualize_results_navigation_without_sql_reexecution(monkeypatch: pytest.MonkeyPatch) -> None:
    df = _sample_df()
    app = _app_with_dataset(df, name=SAMPLE_DATASET_PATH.name, source="Sample dataset")
    calls: list[str] = []
    real_execute = sql_workspace.execute_query

    def counting_execute(dataframe, request):
        calls.append(request.sql)
        return real_execute(dataframe, request)

    monkeypatch.setattr(sql_workspace, "execute_query", counting_execute)

    assert not any(b.label == "Visualize Results" for b in app.button)
    empty = _set_editor_and_run(app, "SELECT * FROM dataset WHERE 1 = 0")
    assert empty.ok and empty.row_count == 0
    assert _button(app, "Visualize Results").disabled is True
    failed = _set_editor_and_run(app, "SELEC * FROM dataset")
    assert failed.ok is False
    assert not any(b.label == "Visualize Results" for b in app.button)

    result = _set_editor_and_run(app, VERIFICATION_SQL)
    assert result.ok and result.row_count == 5
    assert _button(app, "Visualize Results").disabled is False
    assert len(calls) == 3

    _button(app, "Visualize Results").click().run()
    assert not app.exception, app.exception
    assert app.session_state["current_page"] == "Visualizations"
    assert app.session_state["viz_source"] == SQL_SOURCE
    assert len(calls) == 3

    _go_to_page(app, "SQL Workspace")
    assert app.session_state["sql_editor"] == VERIFICATION_SQL
    assert app.session_state["sql_result"].sql == VERIFICATION_SQL
    assert len(calls) == 3
    assert _button(app, "Visualize Results").disabled is False


def test_verification_query_bar_chart_matches_expected_bars_and_preserves_original_dataset() -> None:
    df = _sample_df()
    app = _app_with_dataset(df, name=SAMPLE_DATASET_PATH.name, source="Sample dataset")
    _set_editor_and_run(app, VERIFICATION_SQL)
    _button(app, "Visualize Results").click().run()

    assert app.session_state["current_page"] == "Visualizations"
    assert app.session_state["viz_source"] == SQL_SOURCE
    source_select = next(box for box in app.selectbox if box.label == "Data source")
    assert source_select.value == SQL_SOURCE
    assert source_select.options == [ORIGINAL_SOURCE, SQL_SOURCE]

    visible = _visible_text(app)
    assert "5 rows" in visible and "2 columns" in visible
    assert any("View source SQL" in expander.label for expander in app.expander)
    assert any(VERIFICATION_SQL in code.value for code in app.code)
    # Editing the SQL editor must not change the source SQL stored with the result.
    assert "SELECT 1" not in visible

    _set_builder(
        app,
        {
            "chart_type": "Bar Chart",
            "bar_x": "country",
            "bar_agg": "none",
            "bar_y": "total_revenue",
            "bar_sort": "none",
        },
    )
    _generate(app)
    prepared = _active_prepared(app)
    assert prepared is not None
    assert prepared.applied_spec.aggregation == "none"
    assert prepared.applied_spec.sort == "none"
    assert prepared.data[["country", "total_revenue"]].to_dict("records") == [
        {"country": country, "total_revenue": float(amount)}
        for country, amount in EXPECTED_COUNTRY_TOTALS.items()
    ]

    fig = app.session_state["viz_sql_last_figure"]
    assert len(fig.data) == 1
    assert list(fig.data[0].x) == list(EXPECTED_COUNTRY_TOTALS)
    assert list(fig.data[0].y) == [float(v) for v in EXPECTED_COUNTRY_TOTALS.values()]
    assert fig.layout.meta["source_name"] == SQL_SOURCE
    assert app.session_state["viz_sql_metadata"]["rows"] == 5
    assert app.session_state["viz_sql_metadata"]["columns"] == 2

    # Original dataset is untouched.
    assert len(app.session_state["dataset_df"]) == 5000
    assert len(app.session_state["dataset_df"].columns) == 16
    assert app.session_state["viz_last_figure"] is None


def test_source_selector_defaults_to_original_and_keeps_configurations_independent() -> None:
    df = _sample_df()
    app = _app_with_dataset(df, name=SAMPLE_DATASET_PATH.name, source="Sample dataset", page="Visualizations")
    source_select = next(box for box in app.selectbox if box.label == "Data source")
    assert source_select.value == ORIGINAL_SOURCE
    assert source_select.options == [ORIGINAL_SOURCE]
    assert any("Run a non-empty SQL query" in c.value for c in app.caption)

    _set_builder(
        app,
        {"chart_type": "Bar Chart", "bar_x": "category", "bar_agg": "sum", "bar_y": "revenue"},
        source=ORIGINAL_SOURCE,
    )
    _generate(app)
    original_prepared = _active_prepared(app, source=ORIGINAL_SOURCE)
    assert original_prepared.applied_spec.y == "revenue"
    assert app.session_state["viz_sql_last_figure"] is None

    _go_to_page(app, "SQL Workspace")
    _set_editor_and_run(app, "SELECT country, ROUND(SUM(revenue), 2) AS total_revenue FROM dataset GROUP BY country ORDER BY total_revenue DESC")
    _button(app, "Visualize Results").click().run()

    source_select = next(box for box in app.selectbox if box.label == "Data source")
    assert source_select.value == SQL_SOURCE
    assert source_select.options == [ORIGINAL_SOURCE, SQL_SOURCE]
    sql_prepared = _active_prepared(app, source=SQL_SOURCE)
    assert sql_prepared is None
    _set_builder(
        app,
        {"chart_type": "Bar Chart", "bar_x": "country", "bar_agg": "none", "bar_y": "total_revenue", "bar_sort": "none"},
    )
    _generate(app)
    assert _active_prepared(app, source=SQL_SOURCE).applied_spec.y == "total_revenue"
    assert app.session_state["viz_last_prepared"] == original_prepared and original_prepared is not None

    # Switch back to original dataset: SQL selections and filters never leak.
    source_select.set_value(ORIGINAL_SOURCE).run()
    assert not app.exception, app.exception
    assert app.session_state["viz_source"] == ORIGINAL_SOURCE
    original_box = next(box for box in app.selectbox if box.label == "X-axis (category)")
    assert "total_revenue" not in original_box.options
    assert app.session_state["viz_sql_last_prepared"].applied_spec.x == "country"
    assert app.session_state["viz_last_prepared"] == original_prepared
    _set_builder(app, {"bar_x": "category", "bar_y": "revenue"}, source=ORIGINAL_SOURCE)
    _generate(app)
    assert _active_prepared(app, source=ORIGINAL_SOURCE).applied_spec.y == "revenue"
    assert _active_prepared(app, source=SQL_SOURCE).applied_spec.x == "country"

    # Switch back to SQL results: original selections never leak.
    source_select = next(box for box in app.selectbox if box.label == "Data source")
    source_select.set_value(SQL_SOURCE).run()
    assert not app.exception, app.exception
    assert app.session_state["viz_sql_last_prepared"].applied_spec.x == "country"
    assert app.session_state["viz_last_prepared"].applied_spec.x == "category"


def test_new_sql_result_with_identical_schema_invalidates_only_sql_charts() -> None:
    df = _small_df_for_sql()
    app = _app_with_dataset(df, name="demo.csv")
    _set_editor_and_run(app, "SELECT region, SUM(amount) AS metric FROM dataset GROUP BY region ORDER BY region")
    _button(app, "Visualize Results").click().run()
    _set_builder(
        app,
        {"chart_type": "Bar Chart", "bar_x": "region", "bar_agg": "none", "bar_y": "metric", "bar_sort": "none"},
    )
    _generate(app)
    first = _active_prepared(app)
    assert first.data["metric"].tolist() == [30.5, 70.0]

    first_id = app.session_state["viz_sql_result_id"]
    # Identical column names and identical row counts, different values.
    _go_to_page(app, "SQL Workspace")
    _set_editor_and_run(app, "SELECT region, SUM(units) AS metric FROM dataset GROUP BY region ORDER BY region")
    assert app.session_state["viz_sql_result_id"] != first_id
    assert _active_prepared(app) is None
    assert app.session_state["viz_sql_last_figure"] is None
    assert app.session_state["viz_sql_last_spec"] is None

    _button(app, "Visualize Results").click().run()
    _set_builder(
        app,
        {"chart_type": "Bar Chart", "bar_x": "region", "bar_agg": "none", "bar_y": "metric", "bar_sort": "none"},
    )
    _generate(app)
    second = _active_prepared(app)
    assert second.data["metric"].tolist() == [3, 7]
    assert second.data["region"].tolist() == ["North", "South"]


def test_failed_empty_and_clear_results_fall_back_to_original_dataset() -> None:
    df = _small_df_for_sql()
    app = _app_with_dataset(df, name="demo.csv")
    _set_editor_and_run(app, "SELECT region, SUM(amount) AS metric FROM dataset GROUP BY region")
    _button(app, "Visualize Results").click().run()
    _set_builder(
        app,
        {"chart_type": "Bar Chart", "bar_x": "region", "bar_agg": "none", "bar_y": "metric"},
    )
    _generate(app)
    assert _active_prepared(app) is not None

    # Failed query.
    _go_to_page(app, "SQL Workspace")
    _set_editor_and_run(app, "SELEC * FROM dataset")
    assert app.session_state["viz_source"] == ORIGINAL_SOURCE
    assert app.session_state["viz_source_notice"] == SQL_FALLBACK_NOTICE
    assert _active_prepared(app) is None
    assert app.session_state["viz_sql_last_figure"] is None
    _go_to_page(app, "Visualizations")
    assert any(SQL_FALLBACK_NOTICE in item.value for item in app.info)

    # Empty result.
    _go_to_page(app, "SQL Workspace")
    _set_editor_and_run(app, "SELECT region, amount FROM dataset WHERE 1 = 0")
    assert app.session_state["viz_source"] == ORIGINAL_SOURCE
    assert _active_prepared(app) is None
    assert app.session_state["viz_sql_last_figure"] is None

    # Clear Results.
    _set_editor_and_run(app, "SELECT region, SUM(amount) AS metric FROM dataset GROUP BY region")
    _button(app, "Visualize Results").click().run()
    _set_builder(
        app,
        {"chart_type": "Bar Chart", "bar_x": "region", "bar_agg": "none", "bar_y": "metric"},
    )
    _generate(app)
    assert _active_prepared(app) is not None
    _go_to_page(app, "SQL Workspace")
    _button(app, "Clear Results").click().run()
    assert app.session_state["sql_result"] is None
    assert app.session_state["viz_source"] == ORIGINAL_SOURCE
    assert app.session_state["viz_source_notice"] == SQL_FALLBACK_NOTICE
    assert _active_prepared(app) is None
    assert app.session_state["viz_sql_last_figure"] is None


def test_dataset_replacement_same_filename_and_clear_reset_all_sql_viz_state() -> None:
    df = _sample_df()
    app = _app_with_dataset(df, name=SAMPLE_DATASET_PATH.name, source="Sample dataset")
    _set_editor_and_run(app, "SELECT country, ROUND(SUM(revenue), 2) AS total_revenue FROM dataset GROUP BY country")
    _button(app, "Visualize Results").click().run()
    _generate(app)
    assert _active_prepared(app) is not None

    # Replace with a different dataset using the same filename.
    app.session_state["dataset_df"] = df.iloc[:100].copy().reset_index(drop=True)
    app.session_state["dataset_generation"] += 1
    _go_to_page(app, "Visualizations")
    assert app.session_state["viz_source"] == ORIGINAL_SOURCE
    assert app.session_state["sql_result"] is None
    assert _active_prepared(app) is None
    assert app.session_state["viz_sql_last_figure"] is None
    assert app.session_state["viz_sql_result_id"] is None

    # Re-run and then clear dataset state.
    _go_to_page(app, "SQL Workspace")
    _set_editor_and_run(app, "SELECT COUNT(*) AS n FROM dataset")
    _button(app, "Visualize Results").click().run()
    _generate(app)
    assert _active_prepared(app) is not None
    _button(app, "Clear dataset").click().run()
    assert not app.exception, app.exception
    assert app.session_state["sql_result"] is None
    assert app.session_state["viz_source"] == ORIGINAL_SOURCE
    assert _active_prepared(app) is None
    assert app.session_state["viz_sql_last_figure"] is None


def test_truncated_sql_result_warning_in_ui_report_and_exports() -> None:
    df = _sample_df()
    app = _app_with_dataset(df, name=SAMPLE_DATASET_PATH.name, source="Sample dataset")
    app.session_state["sql_max_rows"] = 3
    _set_editor_and_run(app, "SELECT country, revenue FROM dataset")
    result = app.session_state["sql_result"]
    assert result.truncated is True and result.row_count == 3

    _button(app, "Visualize Results").click().run()
    assert any(TRUNCATED_SOURCE_WARNING in warning.value for warning in app.warning)
    _set_builder(
        app,
        {"chart_type": "Bar Chart", "bar_x": "country", "bar_agg": "none", "bar_y": "revenue", "bar_sort": "none"},
    )
    _generate(app)

    prepared = _active_prepared(app)
    fig = app.session_state["viz_sql_last_figure"]
    assert TRUNCATED_SOURCE_WARNING in prepared.report.warnings
    assert prepared.report.source_truncated is True
    assert prepared.report.source_row_limit == 3
    assert fig.layout.meta["source_truncated"] is True
    assert fig.layout.meta["source_row_limit"] == 3
    assert TRUNCATED_SOURCE_WARNING in fig.layout.meta["warnings"]
    assert TRUNCATED_SOURCE_WARNING in export_html_bytes(fig, title="Truncated").decode("utf-8")
    assert any(TRUNCATED_SOURCE_WARNING in warning.value for warning in app.warning)

    csv_bytes = export_csv_bytes(underlying_data_for_display(prepared))
    assert len(csv_bytes.decode("utf-8").strip().splitlines()) == 4  # header + 3 raw rows


def _small_df_for_sql() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": ["North", "North", "South", "South"],
            "amount": [10.5, 20.0, 30.0, 40.0],
            "units": [1, 2, 3, 4],
        }
    )
