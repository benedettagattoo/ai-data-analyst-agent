"""Unit and Streamlit AppTest coverage for the SQL Workspace page."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data_loader import get_dataset_metadata, get_descriptive_statistics, load_csv
from src.sql_engine import (
    DEFAULT_MAX_ROWS,
    DEFAULT_TIMEOUT_SECONDS,
    SqlQueryResult,
    execute_query,
    get_schema,
)
from src.ui.pages.sql_workspace import (
    EDITOR_HEIGHT,
    ERROR_GUIDANCE,
    build_example_queries,
    build_history_entry,
    build_history_table,
    build_numeric_column_config,
    build_schema_table,
    prepare_result_for_display,
    quote_identifier,
    sanitize_error_text,
)
from src.ui.theme import GLOBAL_CSS
from src.ui.sample_data import SAMPLE_DATASET_PATH
from src.ui.state import (
    PAGE_NAMES,
    SQL_DEFAULT_QUERY,
    SQL_HISTORY_LIMIT,
    build_payload,
    clear_dataset_state,
    initialize_state,
    reset_sql_state,
    set_active_dataset,
)

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
VERIFICATION_SQL = """SELECT
    country,
    ROUND(SUM(revenue), 2) AS total_revenue
FROM dataset
GROUP BY country
ORDER BY total_revenue DESC"""
EXPECTED_COUNTRY_TOTALS = {
    "Spain": Decimal("330436.69"),
    "Germany": Decimal("329473.99"),
    "France": Decimal("307680.02"),
    "Italy": Decimal("305690.11"),
    "Netherlands": Decimal("286901.48"),
}


def _button(app: AppTest, label: str):
    matches = [button for button in app.button if button.label == label]
    assert matches, f"Button '{label}' was not rendered"
    return matches[0]


def _app_with_dataset(
    df: pd.DataFrame,
    *,
    name: str = "demo.csv",
    source: str = "Uploaded file",
    page: str = "SQL Workspace",
) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    app.session_state["dataset_df"] = df
    app.session_state["dataset_name"] = name
    app.session_state["dataset_source"] = source
    app.session_state["metadata"] = get_dataset_metadata(df, source_name=name)
    app.session_state["statistics"] = get_descriptive_statistics(df)
    app.session_state["current_page"] = page
    app.run()
    assert not app.exception, app.exception
    return app


def _set_editor_and_run(app: AppTest, sql: str) -> SqlQueryResult:
    app.text_area[0].set_value(sql).run()
    assert not app.exception, app.exception
    _button(app, "Run Query").click().run()
    assert not app.exception, app.exception
    result = app.session_state["sql_result"]
    assert isinstance(result, SqlQueryResult)
    return result


def _go_to_page(app: AppTest, page: str) -> None:
    app.radio[0].set_value(page).run()
    assert not app.exception, app.exception


def _download_labels(app: AppTest) -> list[str]:
    return [button.label for button in app.download_button]


def _visible_text(app: AppTest) -> str:
    """Collect all rendered text, including alerts, code and table contents."""
    parts: list[str] = []
    for attr in ("markdown", "code", "caption", "info", "warning", "error", "success"):
        parts.extend(str(getattr(item, "value", "")) for item in getattr(app, attr))
    for item in app.dataframe:
        frame = item.value
        parts.append(frame.to_string(index=False) if isinstance(frame, pd.DataFrame) else str(frame))
    return "\n".join(parts)


def _small_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": ["North", "North", "South", None],
            "amount": [10.5, 20.5, 30.0, None],
            "units": [1, 2, 3, 4],
        }
    )


# ---------------------------------------------------------------------------
# Pure helper unit tests
# ---------------------------------------------------------------------------


def test_navigation_places_sql_workspace_between_visualizations_and_ask_ai() -> None:
    assert PAGE_NAMES == [
        "Overview",
        "Dataset Explorer",
        "Data Quality",
        "Statistics",
        "Visualizations",
        "SQL Workspace",
        "Ask AI",
    ]
    assert "nth-child(6)" in GLOBAL_CSS
    assert "nth-child(7)" in GLOBAL_CSS
    assert 'content: "Coming soon"' not in GLOBAL_CSS


def test_quote_identifier_escapes_special_characters() -> None:
    assert quote_identifier("dataset") == '"dataset"'
    assert quote_identifier("my column") == '"my column"'
    assert quote_identifier('a"b') == '"a""b"'
    assert quote_identifier("select") == '"select"'


def test_build_example_queries_from_sample_dataset_are_all_executable() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    examples = build_example_queries(df)

    assert list(examples) == [
        "Preview dataset",
        "Count rows",
        "Missing values",
        "Grouped aggregation",
        "Top categories",
        "Window function",
    ]
    assert '"category"' in examples["Grouped aggregation"]
    assert '"order_id"' not in examples["Grouped aggregation"]
    for label, sql in examples.items():
        result = execute_query(df, sql)
        assert result.ok is True, (label, result.error)


@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame(
            {
                "select": [1, 2, 3],
                'my "col"': ["a", "b", "c"],
                "total row": [1.5, 2.5, 3.5],
                "event date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            }
        ),
        pd.DataFrame({"x": [1, 2, 3], "y": [4.5, 5.5, 6.5]}),
        pd.DataFrame({"city": ["Rome", "Paris", "Rome"], "tag": ["a", "b", "a"]}),
        pd.DataFrame({"value": [10, 20, 30]}),
    ],
)
def test_build_example_queries_adapts_to_arbitrary_schemas(df: pd.DataFrame) -> None:
    examples = build_example_queries(df)
    assert "Preview dataset" in examples
    assert "Count rows" in examples
    assert "Missing values" in examples
    assert "Window function" in examples
    assert not any("revenue" in sql or "country" in sql for sql in examples.values())
    for label, sql in examples.items():
        result = execute_query(df, sql)
        assert result.ok is True, (label, result.error)


def test_build_example_queries_only_offers_compatible_examples() -> None:
    numeric_only = build_example_queries(pd.DataFrame({"x": [1, 2], "y": [3.0, 4.0]}))
    assert "Grouped aggregation" not in numeric_only
    assert "Top categories" not in numeric_only

    text_only = build_example_queries(pd.DataFrame({"city": ["Rome", "Paris"]}))
    assert "Grouped aggregation" not in text_only
    assert "Top categories" in text_only


def test_build_schema_table_reports_real_types_and_missing_counts() -> None:
    df = _small_df()
    table = build_schema_table(get_schema(df))
    assert list(table.columns) == ["Column", "Pandas type", "SQL type", "Missing values"]
    assert table["Column"].tolist() == ["region", "amount", "units"]
    assert int(table.loc[table["Column"] == "region", "Missing values"].iloc[0]) == 1


def test_sanitize_error_text_removes_tracebacks_and_paths() -> None:
    raw = "Traceback (most recent call last):\n  File /Users/ana/app.py, line 10\nValueError: bad /tmp/data.csv"
    cleaned = sanitize_error_text(raw)
    assert "Traceback" not in cleaned
    assert "/Users/" not in cleaned
    assert "/tmp/" not in cleaned
    assert "ValueError: bad" in cleaned
    assert "TIMEOUT" in ERROR_GUIDANCE


def test_build_history_entry_and_table() -> None:
    df = _small_df()
    ok_result = execute_query(df, "SELECT COUNT(*) AS n FROM dataset")
    entry = build_history_entry(ok_result, timestamp="2026-01-01 10:00:00")
    assert entry["ok"] is True
    assert entry["row_count"] == 1
    assert entry["error_code"] is None
    assert entry["timestamp"] == "2026-01-01 10:00:00"

    failed = execute_query(df, "SELEC * FROM dataset")
    failed_entry = build_history_entry(failed)
    assert failed_entry["ok"] is False
    assert failed_entry["row_count"] is None
    assert failed_entry["error_code"] == "INVALID_SQL"

    table = build_history_table([failed_entry, entry])
    assert list(table.columns) == ["Time", "Status", "Rows", "Execution (ms)", "SQL"]
    assert table["Status"].tolist() == ["Failed", "Success"]
    assert table["Rows"].tolist() == ["-", "1"]


def test_prepare_result_for_display_preserves_precision_nulls_and_dates() -> None:
    original = pd.DataFrame(
        {
            "big_id": pd.array([9007199254740993, None], dtype="Int64"),
            "amount": [Decimal("1.2300"), None],
            "day": [date(2024, 1, 2), None],
            "ts": [pd.Timestamp("2024-01-02 03:04:05"), pd.NaT],
        }
    )
    snapshot = original.copy(deep=True)
    display = prepare_result_for_display(original)

    pd.testing.assert_frame_equal(original, snapshot)
    assert str(display["big_id"].dtype) == "Int64"
    assert display["big_id"].iloc[0] == 9007199254740993
    assert pd.isna(display["big_id"].iloc[1])
    assert display["amount"].iloc[0] == "1.2300"
    assert pd.isna(display["amount"].iloc[1])
    assert display["day"].iloc[0] == "2024-01-02"
    assert pd.Timestamp(display["ts"].iloc[0]) == pd.Timestamp("2024-01-02 03:04:05")
    assert isinstance(original["amount"].iloc[0], Decimal)
    assert isinstance(original["day"].iloc[0], date)


# ---------------------------------------------------------------------------
# Streamlit AppTest coverage
# ---------------------------------------------------------------------------


def test_sql_workspace_renders_defaults_schema_and_no_auto_execution() -> None:
    df = _small_df()
    app = _app_with_dataset(df, name="sales.csv")

    assert app.title[0].value == "SQL Workspace"
    assert any("read-only analytical SQL" in caption.value for caption in app.caption)
    assert app.session_state["sql_editor"] == SQL_DEFAULT_QUERY
    assert app.text_area[0].value == SQL_DEFAULT_QUERY
    assert app.session_state["sql_result"] is None
    assert app.session_state["sql_history"] == []

    expander_labels = [expander.label for expander in app.expander]
    assert any("Schema explorer (3 columns)" in label for label in expander_labels)
    assert "Execution settings" in expander_labels
    assert "Query history (0)" in expander_labels
    assert any("sales.csv" in block.value for block in app.markdown)
    assert app.session_state["sql_max_rows"] == DEFAULT_MAX_ROWS
    assert app.session_state["sql_timeout_seconds"] == DEFAULT_TIMEOUT_SECONDS
    assert [button.label for button in app.button if button.label in {"Run Query", "Clear Editor", "Load Example"}] == [
        "Run Query",
        "Clear Editor",
        "Load Example",
    ]
    assert "Download CSV" not in _download_labels(app)


def test_sample_dataset_verification_query_matches_benchmark() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    app = _app_with_dataset(df, name=SAMPLE_DATASET_PATH.name, source="Sample dataset")

    result = _set_editor_and_run(app, VERIFICATION_SQL)
    assert result.ok is True
    assert result.row_count == 5
    assert result.columns == ["country", "total_revenue"]
    assert result.truncated is False

    totals = dict(zip(result.dataframe["country"], result.dataframe["total_revenue"], strict=True))
    assert {k: Decimal(str(v)) for k, v in totals.items()} == EXPECTED_COUNTRY_TOTALS
    visible = _visible_text(app)
    assert "330436.69" in visible
    assert "Returned rows" in visible
    assert "End-to-end execution time" in visible
    assert any(VERIFICATION_SQL in code.value for code in app.code)
    assert "Download CSV" in _download_labels(app)
    assert len(app.session_state["sql_history"]) == 1
    assert app.session_state["sql_history"][0]["row_count"] == 5

    # Changing the editor does not change the SQL statement associated with results.
    app.text_area[0].set_value("SELECT 1 AS changed").run()
    assert not app.exception, app.exception
    assert any(VERIFICATION_SQL in code.value for code in app.code)
    assert not any("SELECT 1 AS changed" in code.value for code in app.code)


def test_invalid_sql_shows_friendly_error_and_hides_previous_results() -> None:
    app = _app_with_dataset(_small_df())

    good = _set_editor_and_run(app, "SELECT region, SUM(amount) AS total FROM dataset GROUP BY region")
    assert good.ok is True
    assert "North" in _visible_text(app)

    bad = _set_editor_and_run(app, "SELEC * FROM dataset")
    assert bad.ok is False
    assert bad.error is not None
    assert bad.error.code == "INVALID_SQL"
    assert bad.dataframe is None
    visible = _visible_text(app)
    assert "INVALID_SQL" in visible
    assert "syntax error" in visible.lower()
    assert app.error
    assert "Download CSV" not in _download_labels(app)
    assert "North" not in visible
    assert len(app.session_state["sql_history"]) == 2
    assert app.session_state["sql_history"][0]["error_code"] == "INVALID_SQL"
    assert app.session_state["sql_history"][0]["row_count"] is None


def test_empty_result_query_is_handled_cleanly() -> None:
    app = _app_with_dataset(_small_df())
    result = _set_editor_and_run(app, "SELECT region, amount FROM dataset WHERE 1 = 0")

    assert result.ok is True
    assert result.row_count == 0
    assert result.columns == ["region", "amount"]
    assert result.truncated is False
    assert "0 rows" in _visible_text(app)
    assert "Download CSV" in _download_labels(app)
    assert app.session_state["sql_history"][0]["row_count"] == 0


def test_truncated_results_are_clearly_indicated() -> None:
    df = pd.DataFrame({"id": range(50), "text": [f"row-{i}" for i in range(50)]})
    app = _app_with_dataset(df)
    app.session_state["sql_max_rows"] = 5

    result = _set_editor_and_run(app, "SELECT * FROM dataset")
    assert result.ok is True
    assert result.row_count == 5
    assert result.truncated is True
    assert result.limit_applied == 5
    assert "truncated" in _visible_text(app).lower()
    assert app.warning
    assert app.session_state["sql_max_rows"] == 5


def test_error_handling_for_forbidden_resource_and_timeout_errors() -> None:
    app = _app_with_dataset(_small_df())

    forbidden = _set_editor_and_run(app, "DROP TABLE dataset")
    assert forbidden.ok is False
    assert forbidden.error is not None
    assert forbidden.error.code == "UNSUPPORTED_OPERATION"
    assert "only read-only" in _visible_text(app).lower()

    too_many_columns = _set_editor_and_run(
        app, "SELECT " + ", ".join(f"1 AS c{i}" for i in range(201))
    )
    assert too_many_columns.ok is False
    assert too_many_columns.error is not None
    assert too_many_columns.error.code == "RESOURCE_LIMIT"

    app.session_state["sql_timeout_seconds"] = 0.1
    timed_out = _set_editor_and_run(app, "SELECT * FROM dataset")
    assert timed_out.ok is False
    assert timed_out.error is not None
    assert timed_out.error.code == "TIMEOUT"
    visible = _visible_text(app)
    assert "took too long" in visible.lower()
    assert "Traceback" not in visible
    assert "/Users/" not in visible


def test_examples_require_load_example_and_never_execute_automatically() -> None:
    app = _app_with_dataset(_small_df())

    selectbox = [box for box in app.selectbox if box.label == "Example queries"][0]
    selectbox.set_value("Count rows").run()
    assert not app.exception, app.exception
    assert app.session_state["sql_editor"] == SQL_DEFAULT_QUERY
    assert app.session_state["sql_result"] is None

    _button(app, "Load Example").click().run()
    assert not app.exception, app.exception
    assert "COUNT(*)" in app.session_state["sql_editor"]
    assert app.session_state["sql_result"] is None
    assert app.session_state["sql_history"] == []

    _button(app, "Clear Editor").click().run()
    assert app.session_state["sql_editor"] == ""
    assert app.session_state["sql_result"] is None

    _button(app, "Reset Default Query").click().run()
    assert app.session_state["sql_editor"] == SQL_DEFAULT_QUERY


def test_query_history_limit_load_and_clear() -> None:
    app = _app_with_dataset(_small_df())
    seeded = [build_history_entry(_set_editor_and_run(app, f"SELECT {i} AS n FROM dataset")) for i in range(1)]
    # Seed history up to one below the cap, then execute one more query.
    synthetic = [
        {
            "sql": f"SELECT {i} AS n FROM dataset",
            "timestamp": "2026-01-01 10:00:00",
            "ok": True,
            "execution_ms": 12.3,
            "row_count": 1,
            "error_code": None,
        }
        for i in range(SQL_HISTORY_LIMIT - 1)
    ]
    app.session_state["sql_history"] = synthetic + seeded
    _set_editor_and_run(app, "SELECT 99 AS latest FROM dataset")
    history = app.session_state["sql_history"]
    assert len(history) == SQL_HISTORY_LIMIT
    assert "99" in history[0]["sql"]

    # Load an older query into the editor without running it.
    app.session_state["sql_history_choice"] = 3
    app.run()
    before = app.session_state["sql_result"]
    _button(app, "Load selected query").click().run()
    assert app.session_state["sql_editor"] == history[3]["sql"]
    assert app.session_state["sql_result"] is before
    assert len(app.session_state["sql_history"]) == SQL_HISTORY_LIMIT

    _button(app, "Clear History").click().run()
    assert app.session_state["sql_history"] == []
    assert "Query history (0)" in [expander.label for expander in app.expander]


def test_state_preserved_across_navigation_and_reset_on_dataset_changes() -> None:
    df1 = _small_df()
    app = _app_with_dataset(df1, name="sales.csv")
    result = _set_editor_and_run(app, "SELECT COUNT(*) AS n FROM dataset")
    app.session_state["sql_max_rows"] = 250
    app.session_state["sql_timeout_seconds"] = 12.0
    app.text_area[0].set_value("SELECT 1 AS edited").run()

    # Navigate to another page and back.
    _go_to_page(app, "Overview")
    _go_to_page(app, "SQL Workspace")
    assert app.session_state["sql_editor"] == "SELECT 1 AS edited"
    assert app.session_state["sql_result"] is result
    assert len(app.session_state["sql_history"]) == 1
    assert app.session_state["sql_max_rows"] == 250
    assert app.session_state["sql_timeout_seconds"] == 12.0

    # Clear the dataset and upload a different one with the SAME filename.
    _button(app, "Clear dataset").click().run()
    assert not app.exception, app.exception
    assert app.session_state["sql_editor"] == SQL_DEFAULT_QUERY
    assert app.session_state["sql_result"] is None
    assert app.session_state["sql_history"] == []

    app.file_uploader[0].upload("sales.csv", b"other\n100\n200\n", "text/csv")
    _button(app, "Load Dataset").click().run()
    assert not app.exception, app.exception
    assert app.session_state["dataset_name"] == "sales.csv"
    assert list(app.session_state["dataset_df"].columns) == ["other"]

    _go_to_page(app, "SQL Workspace")
    assert app.session_state["sql_editor"] == SQL_DEFAULT_QUERY
    assert app.session_state["sql_result"] is None
    assert app.session_state["sql_history"] == []
    assert app.session_state["sql_max_rows"] == DEFAULT_MAX_ROWS
    assert app.session_state["sql_timeout_seconds"] == DEFAULT_TIMEOUT_SECONDS

    _set_editor_and_run(app, 'SELECT COUNT(*) AS n, MAX("other") AS max_other FROM dataset')
    assert app.session_state["sql_result"].ok is True

    # Direct replacement of the active DataFrame with a different object also resets state.
    app.session_state["dataset_df"] = pd.DataFrame({"third": [1, 2, 3]})
    app.run()
    assert not app.exception, app.exception
    assert app.session_state["sql_result"] is None
    assert app.session_state["sql_history"] == []

    _button(app, "Clear dataset").click().run()
    assert not app.exception, app.exception
    assert app.session_state["dataset_df"] is None
    assert app.session_state["sql_editor"] == SQL_DEFAULT_QUERY
    assert app.session_state["sql_result"] is None
    assert app.session_state["sql_history"] == []

    _go_to_page(app, "SQL Workspace")
    assert "Load a dataset" in _visible_text(app)


def test_unexecuted_editor_edit_and_results_survive_page_navigation_batch() -> None:
    """Reproduce a browser nav that batches an editor edit with a sidebar click.

    In a real browser, typing in the SQL editor and immediately clicking a
    sidebar destination can arrive in a single rerun whose script body renders
    the destination page, not SQL Workspace. Any editor edit must still survive
    that rerun and the subsequent return to SQL Workspace, without rerunning SQL.
    """
    df = _small_df()
    app = _app_with_dataset(df, name="sales.csv")
    executed_sql = 'SELECT region, COUNT(*) AS "orders" FROM dataset GROUP BY region'
    result = _set_editor_and_run(app, executed_sql)
    app.session_state["sql_max_rows"] = 250
    app.session_state["sql_timeout_seconds"] = 12.0
    app.run()
    assert len(app.session_state["sql_history"]) == 1

    edited_sql = "SELECT 1 AS edited_not_run"
    # Both widget changes are submitted together in the same rerun, as happens
    # when the browser sends the textarea edit alongside the nav click.
    app.text_area[0].set_value(edited_sql)
    app.radio[0].set_value("Overview")
    app.run()
    assert not app.exception, app.exception

    _go_to_page(app, "Visualizations")
    _go_to_page(app, "SQL Workspace")

    assert app.text_area[0].value == edited_sql
    assert app.session_state["sql_editor"] == edited_sql
    assert app.session_state["sql_result"] is result
    assert any(executed_sql in code.value for code in app.code)
    assert "View executed SQL" in [expander.label for expander in app.expander]
    assert "Download CSV" in _download_labels(app)
    assert app.session_state["sql_max_rows"] == 250
    assert app.session_state["sql_timeout_seconds"] == 12.0
    assert len(app.session_state["sql_history"]) == 1


def test_reset_sql_state_requires_no_dataset() -> None:
    import streamlit as st

    st.session_state.clear()
    initialize_state()
    st.session_state["sql_editor"] = "SELECT 1"
    st.session_state["sql_history"] = [{"sql": "SELECT 1"}]
    reset_sql_state()
    assert st.session_state["sql_editor"] == SQL_DEFAULT_QUERY
    assert st.session_state["sql_history"] == []
    assert st.session_state["sql_result"] is None


def test_same_filename_replacement_resets_sql_state_including_generation() -> None:
    import streamlit as st

    st.session_state.clear()
    initialize_state()
    first = build_payload(_small_df(), name="sales.csv", source="Uploaded file", separator=",")
    set_active_dataset(first)
    st.session_state["sql_editor"] = "SELECT 1 AS custom"
    st.session_state["sql_result"] = "previous-result"
    st.session_state["sql_history"] = [{"sql": "SELECT 1 AS custom"}]
    st.session_state["sql_max_rows"] = 25
    st.session_state["sql_timeout_seconds"] = 11.0
    generation = int(st.session_state["dataset_generation"])

    second = build_payload(
        pd.DataFrame({"other": [100, 200]}),
        name="sales.csv",
        source="Uploaded file",
        separator=",",
    )
    set_active_dataset(second)
    assert st.session_state["dataset_name"] == "sales.csv"
    assert st.session_state["dataset_generation"] == generation + 1
    assert st.session_state["sql_editor"] == SQL_DEFAULT_QUERY
    assert st.session_state["sql_result"] is None
    assert st.session_state["sql_history"] == []
    assert st.session_state["sql_max_rows"] == DEFAULT_MAX_ROWS
    assert st.session_state["sql_timeout_seconds"] == DEFAULT_TIMEOUT_SECONDS

    clear_dataset_state()
    assert st.session_state["dataset_df"] is None
    assert st.session_state["dataset_generation"] == generation + 2
    assert st.session_state["sql_editor"] == SQL_DEFAULT_QUERY
    assert st.session_state["sql_result"] is None


def test_refined_theme_css_targets_primary_buttons_editor_and_contrast() -> None:
    assert EDITOR_HEIGHT == 300
    assert 'button p, button li, button .stCaption' in GLOBAL_CSS
    assert 'color: inherit;' in GLOBAL_CSS
    assert 'button[data-testid="stBaseButton-primary"]:not(:disabled)' in GLOBAL_CSS
    assert 'background-color: var(--ada-primary) !important;' in GLOBAL_CSS
    assert 'background-color: var(--ada-primary-hover) !important;' in GLOBAL_CSS
    assert 'button[data-testid="stBaseButton-primary"]:disabled' in GLOBAL_CSS
    assert '[data-testid="stCaptionContainer"] { opacity: 1; }' in GLOBAL_CSS
    assert 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace' in GLOBAL_CSS
    assert 'resize: vertical;' in GLOBAL_CSS


def test_build_numeric_column_config_only_formats_integer_columns() -> None:
    frame = pd.DataFrame(
        {
            "row_count": pd.array([1234, None], dtype="Int64"),
            "huge_count": pd.Series([2**40, None], dtype=object),  # Python ints (e.g. HUGEINT)
            "revenue": [1234.5678, 0.123456789],
            "exact_decimal": [Decimal("1234.5600"), None],
            "label": ["North", "South"],
            "flag": [True, False],
        }
    )
    display = prepare_result_for_display(frame)
    config = build_numeric_column_config(display)

    assert set(config) == {"row_count", "huge_count"}
    assert all(item["type_config"]["format"] == "%,d" for item in config.values())
    assert str(display["huge_count"].dtype) == "Int64"
    assert display["revenue"].tolist() == [1234.5678, 0.123456789]
    assert display["exact_decimal"].iloc[0] == "1234.5600"
    assert pd.isna(display["exact_decimal"].iloc[1])
    assert pd.isna(display["row_count"].iloc[1])


def test_executed_sql_expander_and_column_formatting_in_ui() -> None:
    app = _app_with_dataset(load_csv(SAMPLE_DATASET_PATH), name=SAMPLE_DATASET_PATH.name)
    sql = "SELECT COUNT(*) AS row_count, ROUND(SUM(revenue), 2) AS total_revenue FROM dataset"
    result = _set_editor_and_run(app, sql)
    assert result.ok is True

    assert "View executed SQL" in [expander.label for expander in app.expander]
    assert any(sql in code.value for code in app.code)

    result_table = [table for table in app.dataframe if list(table.value.columns) == ["row_count", "total_revenue"]][0]
    config_text = "".join(result_table.proto.columns)
    assert '"row_count"' in config_text and '"%,d"' in config_text
    assert '"total_revenue"' not in config_text
    assert result_table.value["row_count"].iloc[0] == 5000
    assert Decimal(str(result_table.value["total_revenue"].iloc[0])) == Decimal("1560182.29")

    app.text_area[0].set_value("SELECT 1 AS changed").run()
    assert any(sql in code.value for code in app.code)


def test_original_dataframe_is_never_mutated() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    snapshot = df.copy(deep=True)
    app = _app_with_dataset(df, name=SAMPLE_DATASET_PATH.name)

    for sql in [
        VERIFICATION_SQL,
        "SELECT * FROM dataset ORDER BY revenue DESC LIMIT 25",
        "SELECT country, COUNT(*) AS n, SUM(revenue) AS total FROM dataset GROUP BY country",
    ]:
        result = _set_editor_and_run(app, sql)
        assert result.ok is True

    pd.testing.assert_frame_equal(df, snapshot)
