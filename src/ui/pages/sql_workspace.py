"""Interactive SQL Workspace page for the Streamlit dashboard."""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import pandas as pd
import streamlit as st

from src.sql_engine import (
    DEFAULT_TABLE_NAME,
    HARD_MAX_ROWS,
    MAX_RESULT_COLUMNS,
    MAX_TIMEOUT_SECONDS,
    SqlError,
    SqlQueryRequest,
    SqlQueryResult,
    SqlSchema,
    execute_query,
    get_schema,
)
from src.ui.components import format_integer, format_memory_usage
from src.ui.layout import render_page_header
from src.ui.state import (
    SQL_DEFAULT_QUERY,
    SQL_EXAMPLE_PLACEHOLDER,
    SQL_HISTORY_LIMIT,
    has_dataset,
    reset_sql_state,
)
from src.ui.viz_sources import (
    activate_sql_source,
    invalidate_sql_viz,
    is_visualizable_sql_result,
    register_sql_result,
    sync_viz_sources,
)
from src.ui.theme import escape_text, icon

EXAMPLE_PLACEHOLDER = SQL_EXAMPLE_PLACEHOLDER
EDITOR_HEIGHT = 300
PREVIEW_ROW_LIMIT = 20
MISSING_VALUES_COLUMN_CAP = 30
WINDOW_RESULT_LIMIT = 100
TOP_CATEGORIES_LIMIT = 10

_NUMERIC_TYPE_RE = re.compile(
    r"\b(?:TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT|UTINYINT|USMALLINT|"
    r"UINTEGER|UBIGINT|FLOAT|DOUBLE|REAL|DECIMAL|NUMERIC)\b",
    re.IGNORECASE,
)
_TEXT_TYPE_RE = re.compile(r"\b(?:VARCHAR|TEXT|STRING|CHAR|UUID)\b", re.IGNORECASE)
_TEMPORAL_TYPE_RE = re.compile(r"\b(?:DATE|TIMESTAMP|TIME|INTERVAL)\b", re.IGNORECASE)
_BOOL_TYPE_RE = re.compile(r"\bBOOL(?:EAN)?\b", re.IGNORECASE)
_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._-]+){2,}|[A-Za-z]:\\(?:[^\\\s]+\\)*")
_TRACEBACK_HEADER_RE = re.compile(r"^Traceback \(most recent call last\):", re.IGNORECASE)
_TRACEBACK_FILE_RE = re.compile(r"^File .*,\s*line\s+\d+", re.IGNORECASE)
_ID_COLUMN_RE = re.compile(r"(?:^|_)(?:id|code|key)$|(?:^|_)(?:id|code|key)_", re.IGNORECASE)
_MEASURE_TOKENS = (
    "amount", "revenue", "price", "cost", "profit", "value",
    "total", "score", "quantity", "sales",
)

ERROR_GUIDANCE: dict[str, str] = {
    "EMPTY_QUERY": "Enter a SQL statement before running the query.",
    "INVALID_SQL": "Check the SQL syntax and try again.",
    "MULTI_STATEMENT": "Run one read-only SELECT statement at a time.",
    "UNSUPPORTED_OPERATION": "Only read-only SELECT queries are supported.",
    "UNKNOWN_TABLE": f'Use "{DEFAULT_TABLE_NAME}" as the table name.',
    "UNKNOWN_COLUMN": "Check column names in the schema explorer.",
    "INVALID_AGGREGATION": "Include every non-aggregated column in GROUP BY or aggregate it.",
    "INVALID_PARAMETER": "Adjust the query settings and try again.",
    "EXTERNAL_ACCESS_DISABLED": "External file and system access is disabled for SQL queries.",
    "RESULT_TOO_LARGE": "Add filters, aggregate, or lower the row limit to reduce the result size.",
    "RESOURCE_LIMIT": "The query exceeded an engine resource limit. Try a simpler query.",
    "TIMEOUT": "The query took too long and was stopped. Add filters or raise the timeout (up to 30s).",
    "WORKER_ERROR": "The query worker stopped unexpectedly. Try running the query again.",
    "EXECUTION_ERROR": "The query could not be executed. Review the SQL and try again.",
    "INTERNAL_ERROR": "An unexpected error occurred. Try again or simplify the query.",
}


def quote_identifier(name: str) -> str:
    """Quote a SQL identifier safely for DuckDB."""
    return '"' + str(name).replace('"', '""') + '"'


def _is_numeric_column(duckdb_type: str) -> bool:
    return bool(_NUMERIC_TYPE_RE.search(str(duckdb_type)))


def _is_text_column(duckdb_type: str) -> bool:
    return bool(_TEXT_TYPE_RE.search(str(duckdb_type)) or _BOOL_TYPE_RE.search(str(duckdb_type)))


def _unique_alias(base: str, reserved: set[str]) -> str:
    """Return an alias that does not collide with already used identifiers."""
    candidate = base
    suffix = 2
    while candidate.lower() in reserved:
        candidate = f"{base}_{suffix}"
        suffix += 1
    reserved.add(candidate.lower())
    return candidate


def _pick_category_column(df: pd.DataFrame, schema: SqlSchema) -> str | None:
    """Pick a readable, low-cardinality text/boolean column for grouping."""
    candidates: list[tuple[int, int, str]] = []
    for column in schema.columns:
        if not _is_text_column(column.duckdb_type) and not _TEMPORAL_TYPE_RE.search(column.duckdb_type):
            continue
        try:
            unique = int(df[column.name].nunique(dropna=True))
        except Exception:  # noqa: BLE001 - fall back to a neutral ranking.
            unique = -1
        rank = 0 if 2 <= unique <= 25 else (1 if unique > 25 else 2)
        is_text = 0 if _is_text_column(column.duckdb_type) else 1
        candidates.append((is_text, rank, column.name))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][2]


def _numeric_column_rank(name: str) -> tuple[int, int]:
    lower = name.lower()
    return (
        0 if not _ID_COLUMN_RE.search(name) else 1,
        0 if any(token in lower for token in _MEASURE_TOKENS) else 1,
    )


def _pick_numeric_column(schema: SqlSchema) -> str | None:
    """Prefer a measurable numeric column over identifier-like columns."""
    candidates = [column for column in schema.columns if _is_numeric_column(column.duckdb_type)]
    if not candidates:
        return None
    return min(candidates, key=lambda column: _numeric_column_rank(column.name)).name


def build_example_queries(df: pd.DataFrame, *, schema: SqlSchema | None = None) -> dict[str, str]:
    """Generate SQL examples compatible with the active dataset schema.

    All column and table identifiers are quoted so unusual column names, spaces,
    and reserved keywords remain valid SQL.
    """
    schema = schema if schema is not None else get_schema(df)
    table = quote_identifier(schema.table_name)
    examples: dict[str, str] = {}

    examples["Preview dataset"] = f"SELECT *\nFROM {table}\nLIMIT {PREVIEW_ROW_LIMIT}"
    examples["Count rows"] = f"SELECT COUNT(*) AS row_count\nFROM {table}"

    missing_columns = schema.columns[: min(MISSING_VALUES_COLUMN_CAP, MAX_RESULT_COLUMNS)]
    if missing_columns:
        used: set[str] = {"row_count"}
        checks = []
        for column in missing_columns:
            alias = _unique_alias(f"missing_{column.name}", used)
            checks.append(
                f"  SUM(CASE WHEN {quote_identifier(column.name)} IS NULL THEN 1 ELSE 0 END) "
                f"AS {quote_identifier(alias)}"
            )
        examples["Missing values"] = "SELECT\n" + ",\n".join(checks) + f"\nFROM {table}"

    category = _pick_category_column(df, schema)
    numeric = _pick_numeric_column(schema)

    if category is not None and numeric is not None:
        category_sql = quote_identifier(category)
        numeric_sql = quote_identifier(numeric)
        used = {category.lower()}
        total_alias = _unique_alias(f"total_{numeric}", used)
        count_alias = _unique_alias("row_count", used)
        examples["Grouped aggregation"] = (
            f"SELECT {category_sql},\n"
            f"       ROUND(SUM({numeric_sql}), 2) AS {quote_identifier(total_alias)},\n"
            f"       COUNT(*) AS {quote_identifier(count_alias)}\n"
            f"FROM {table}\n"
            f"GROUP BY {category_sql}\n"
            f"ORDER BY {quote_identifier(total_alias)} DESC"
        )

    if category is not None:
        category_sql = quote_identifier(category)
        used = {category.lower()}
        count_alias = _unique_alias("row_count", used)
        examples["Top categories"] = (
            f"SELECT {category_sql},\n"
            f"       COUNT(*) AS {quote_identifier(count_alias)}\n"
            f"FROM {table}\n"
            f"GROUP BY {category_sql}\n"
            f"ORDER BY {quote_identifier(count_alias)} DESC, {category_sql}\n"
            f"LIMIT {TOP_CATEGORIES_LIMIT}"
        )

    if schema.columns:
        order_column = numeric if numeric is not None else schema.columns[0].name
        order_sql = quote_identifier(order_column)
        used = {order_column.lower()}
        row_num_alias = _unique_alias("row_number", used)
        if category is not None:
            partition_sql = quote_identifier(category)
            used.add(category.lower())
            if numeric is not None:
                metric_sql = (
                    f"       SUM({order_sql}) OVER (PARTITION BY {partition_sql}) "
                    f"AS {quote_identifier(_unique_alias(f'total_{numeric}', used))},\n"
                )
            else:
                metric_sql = (
                    f"       COUNT(*) OVER (PARTITION BY {partition_sql}) "
                    f"AS {quote_identifier(_unique_alias('group_size', used))},\n"
                )
            extra_order_line = "" if order_column == category else f"       {order_sql},\n"
            examples["Window function"] = (
                f"SELECT\n"
                f"       {partition_sql},\n"
                f"{extra_order_line}"
                f"{metric_sql}"
                f"       ROW_NUMBER() OVER (PARTITION BY {partition_sql} ORDER BY {order_sql} DESC) "
                f"AS {quote_identifier(row_num_alias)}\n"
                f"FROM {table}\n"
                f"LIMIT {WINDOW_RESULT_LIMIT}"
            )
        else:
            examples["Window function"] = (
                f"SELECT\n"
                f"       {order_sql},\n"
                f"       ROW_NUMBER() OVER (ORDER BY {order_sql} DESC) "
                f"AS {quote_identifier(row_num_alias)}\n"
                f"FROM {table}\n"
                f"LIMIT {WINDOW_RESULT_LIMIT}"
            )

    return examples


def build_schema_table(schema: SqlSchema) -> pd.DataFrame:
    """Create the schema explorer table from real engine schema metadata."""
    records = [
        {
            "Column": column.name,
            "Pandas type": column.pandas_dtype,
            "SQL type": column.duckdb_type,
            "Missing values": int(column.observed_missing_count),
        }
        for column in schema.columns
    ]
    return pd.DataFrame(records, columns=["Column", "Pandas type", "SQL type", "Missing values"])


def sanitize_error_text(text: str) -> str:
    """Remove tracebacks and filesystem paths from user-facing error text."""
    kept: list[str] = []
    for raw_line in str(text).splitlines():
        line = raw_line.strip()
        if not line or _TRACEBACK_HEADER_RE.match(line) or _TRACEBACK_FILE_RE.match(line):
            continue
        if line.startswith("During handling of the above exception"):
            continue
        kept.append(line)
    cleaned = _PATH_RE.sub("[path]", " ".join(kept))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or "An unexpected SQL error occurred."


def build_history_entry(result: SqlQueryResult, *, timestamp: str | None = None) -> dict[str, Any]:
    """Create a session-only history record for one execution."""
    return {
        "sql": result.sql,
        "timestamp": timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ok": bool(result.ok),
        "execution_ms": round(float(result.execution_ms), 1),
        "row_count": int(result.row_count) if result.ok and result.dataframe is not None else None,
        "error_code": result.error.code if result.error else None,
    }


def build_history_table(history: list[dict[str, Any]]) -> pd.DataFrame:
    """Create the query history display table."""
    records = []
    for entry in history:
        row_count = entry.get("row_count")
        records.append(
            {
                "Time": str(entry.get("timestamp", "")),
                "Status": "Success" if entry.get("ok") else "Failed",
                "Rows": "-" if row_count is None else format_integer(int(row_count)),
                "Execution (ms)": f"{float(entry.get('execution_ms', 0.0)):.1f}",
                "SQL": " ".join(str(entry.get("sql", "")).split()),
            }
        )
    return pd.DataFrame(
        records,
        columns=["Time", "Status", "Rows", "Execution (ms)", "SQL"],
    )


def _is_display_integer_column(series: pd.Series) -> bool:
    """Return True for integer-typed columns that can use grouped thousands."""
    if pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_integer_dtype(series):
        return True
    if str(series.dtype) != "object":
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    if not non_null.map(lambda value: isinstance(value, int) and not isinstance(value, bool)).all():
        return False
    # DuckDB HUGEINT results can exceed pandas Int64 / Arrow int64 range.
    return all(-(2**63) <= int(value) <= 2**63 - 1 for value in non_null)


def prepare_result_for_display(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a display copy preserving exact decimals, nulls and dates.

    Decimal and ``datetime.date`` values in object columns are rendered as exact
    strings so Streamlit's Arrow table conversion cannot coerce them to floats or
    fail on Python date objects. Integer-valued object columns (for example
    DuckDB HUGEINT sums) are cast to nullable ``Int64`` so they remain numeric
    and sortable. The stored result DataFrame is never mutated.
    """
    display = frame.copy()
    for column in display.columns:
        series = display[column]
        if str(series.dtype) != "object":
            continue
        non_null = series.dropna()
        if non_null.map(lambda value: isinstance(value, Decimal)).any():
            display[column] = series.map(
                lambda value: str(value) if isinstance(value, Decimal) else value
            )
        elif non_null.map(lambda value: isinstance(value, date) and not isinstance(value, datetime)).any():
            display[column] = series.map(
                lambda value: value.isoformat()
                if isinstance(value, date) and not isinstance(value, datetime)
                else value
            )
        elif _is_display_integer_column(series):
            display[column] = series.astype("Int64")
    return display


def build_numeric_column_config(frame: pd.DataFrame) -> dict[str, Any]:
    """Configure thousands separators for integer columns without altering values.

    Formatting is display-only: sorting, precision, nulls and CSV downloads all
    use the original result values. No currency or percentage inference is done,
    and floating-point/Decimal columns are never rounded by this formatter.
    """
    return {
        str(column): st.column_config.NumberColumn(format="%,d")
        for column in frame.columns
        if _is_display_integer_column(frame[column])
    }


def _sync_sql_state() -> None:
    """Reset SQL state when the active dataset is cleared or replaced."""
    generation = int(st.session_state.get("dataset_generation", 0))
    dataframe = st.session_state.get("dataset_df")
    dataframe_id = id(dataframe) if dataframe is not None else None
    bound_id = st.session_state.get("sql_bound_dataframe_id")

    generation_changed = st.session_state.get("sql_dataset_generation") != generation
    dataframe_changed = bound_id is not None and bound_id != dataframe_id
    if generation_changed or dataframe_changed:
        reset_sql_state()
    st.session_state["sql_bound_dataframe_id"] = dataframe_id


def _load_example() -> None:
    selected = st.session_state.get("sql_example_choice")
    examples = st.session_state.get("sql_examples", {})
    if isinstance(selected, str) and isinstance(examples, dict) and selected in examples:
        st.session_state["sql_editor"] = str(examples[selected])


def _clear_editor() -> None:
    st.session_state["sql_editor"] = ""


def _reset_editor_to_default() -> None:
    st.session_state["sql_editor"] = SQL_DEFAULT_QUERY


def _clear_results() -> None:
    st.session_state["sql_result"] = None
    invalidate_sql_viz()


def _visualize_results() -> None:
    """Open Visualizations with the current SQL result as the active source."""
    activate_sql_source()


def _clear_history() -> None:
    st.session_state["sql_history"] = []
    st.session_state["sql_history_choice"] = 0


def _load_history_entry() -> None:
    history = st.session_state.get("sql_history", [])
    index = int(st.session_state.get("sql_history_choice", 0))
    if isinstance(history, list) and 0 <= index < len(history):
        st.session_state["sql_editor"] = str(history[index].get("sql", ""))


def _render_dataset_info(schema: SqlSchema) -> None:
    """Render active dataset identity using the dashboard's identity style."""
    metadata = st.session_state.get("metadata") or {}
    name = escape_text(st.session_state.get("dataset_name") or "Unknown dataset")
    source = escape_text(st.session_state.get("dataset_source") or "Unknown")
    memory = escape_text(format_memory_usage(int(metadata.get("memory_usage_bytes", 0))))
    st.markdown(
        '<div class="ada-identity">'
        f'<strong title="{name}">{name}</strong>'
        '<span class="ada-dot">•</span>'
        f'<span>Source: {source}</span>'
        '<span class="ada-dot">•</span>'
        f'<span>{format_integer(schema.row_count)} rows</span>'
        '<span class="ada-dot">•</span>'
        f'<span>{format_integer(len(schema.columns))} columns</span>'
        '<span class="ada-dot">•</span>'
        f'<span>Memory: {memory}</span>'
        "</div>",
        unsafe_allow_html=True,
    )


def _render_status_metrics(result: SqlQueryResult) -> None:
    """Render result status cards with the shared KPI card design."""
    cards = [
        {
            "label": "Returned rows",
            "value": format_integer(result.row_count),
            "note": "Rows in the displayed result",
            "icon": "rows",
            "tone": "rows",
        },
        {
            "label": "Returned columns",
            "value": format_integer(len(result.columns)),
            "note": "Columns in the displayed result",
            "icon": "columns",
            "tone": "columns",
        },
        {
            "label": "Execution time",
            "value": f"{float(result.execution_ms):.1f} ms",
            "note": "End-to-end execution time",
            "icon": "statistics",
            "tone": "rows",
        },
    ]
    rendered: list[str] = []
    for card in cards:
        rendered.append(
            '<article class="kpi-card">'
            '<div class="kpi-top">'
            f'<span class="kpi-icon kpi-icon--{escape_text(card["tone"])}">'
            f'{icon(card["icon"], size=18)}</span>'
            f'<span class="kpi-label">{escape_text(card["label"])}</span>'
            "</div>"
            f'<div class="kpi-value">{escape_text(card["value"])}</div>'
            f'<div class="kpi-note">{escape_text(card["note"])}</div>'
            "</article>"
        )
    st.markdown(f'<div class="kpi-grid kpi-grid--three">{"".join(rendered)}</div>', unsafe_allow_html=True)


def _render_error(error: SqlError | None) -> None:
    """Display a friendly structured error with safe guidance."""
    code = str(error.code) if error is not None else "INTERNAL_ERROR"
    message = sanitize_error_text(error.message) if error is not None else "An unexpected SQL error occurred."
    title = code.replace("_", " ").title()
    st.error(f"**{title}** — {message}")
    guidance = ERROR_GUIDANCE.get(code, "Review the query and try again.")
    st.caption(f"Error code: {escape_text(code)} • {guidance}")


def _render_executed_sql(result: SqlQueryResult) -> None:
    """Show the exact SQL associated with the displayed results on demand."""
    with st.expander("View executed SQL", expanded=False):
        st.code(result.sql if result.sql.strip() else "(empty query)", language="sql")


def _render_results(result: SqlQueryResult) -> None:
    """Render results (or a structured error) tied to their own SQL statement."""
    st.write("")
    with st.container(border=True):
        st.markdown("#### Query results")

        if not result.ok:
            _render_error(result.error)
            _render_executed_sql(result)
            return

        _render_status_metrics(result)

        if result.truncated:
            row_limit = result.limit_applied if result.limit_applied is not None else HARD_MAX_ROWS
            st.warning(
                f"Results were truncated to the first {format_integer(result.row_count)} rows "
                f"(row limit: {format_integer(row_limit)}). Add a filter or a LIMIT clause to narrow the result."
            )
        if result.row_count == 0:
            st.info("The query completed successfully and returned 0 rows.")

        frame = result.dataframe if result.dataframe is not None else pd.DataFrame(columns=result.columns)
        display_frame = prepare_result_for_display(frame)
        column_config = build_numeric_column_config(display_frame)
        st.dataframe(
            display_frame,
            column_config=column_config or None,
            width="stretch",
            hide_index=True,
        )

        csv_bytes = frame.to_csv(index=False).encode("utf-8")
        download_col, visualize_col, clear_col = st.columns([1, 1.3, 1])
        with download_col:
            st.download_button(
                "Download CSV",
                data=csv_bytes,
                file_name="sql_query_result.csv",
                mime="text/csv",
                width="stretch",
            )
        with visualize_col:
            st.button(
                "Visualize Results",
                type="primary",
                width="stretch",
                disabled=not is_visualizable_sql_result(result),
                on_click=_visualize_results,
                help="Open the Visualizations page using these SQL query results.",
            )
        with clear_col:
            st.button("Clear Results", width="stretch", on_click=_clear_results)
        _render_executed_sql(result)


def _render_history() -> None:
    """Render the session-only query history and its load/clear actions."""
    history = st.session_state.get("sql_history", [])
    if not isinstance(history, list):
        history = []
    with st.expander(f"Query history ({len(history)})", expanded=False):
        if not history:
            st.caption("Your last 20 executions in this session will appear here.")
            return
        st.dataframe(build_history_table(history), width="stretch", hide_index=True)
        chosen = st.selectbox(
            "Previous query",
            options=list(range(len(history))),
            format_func=lambda index: (
                f"{history[index]['timestamp']} • "
                f"{'Success' if history[index]['ok'] else 'Failed'} • "
                + " ".join(str(history[index]["sql"]).split())[:70]
            ),
            key="sql_history_choice",
            persist_state="session",
        )
        load_col, clear_col = st.columns(2)
        with load_col:
            st.button(
                "Load selected query",
                width="stretch",
                on_click=_load_history_entry,
                disabled=chosen is None,
            )
        with clear_col:
            st.button("Clear History", width="stretch", on_click=_clear_history)
        st.caption("History is kept in memory for this session only and is not written to disk.")


def render() -> None:
    """Render the SQL Workspace page."""
    render_page_header(
        "SQL Workspace",
        "Write read-only analytical SQL against the active dataset and inspect the results.",
    )
    _sync_sql_state()
    sync_viz_sources()

    if not has_dataset():
        st.info("Load a dataset from the Overview page to run SQL queries.")
        return

    dataframe = st.session_state["dataset_df"]
    schema = get_schema(dataframe)
    examples = build_example_queries(dataframe, schema=schema)
    st.session_state["sql_examples"] = examples

    _render_dataset_info(schema)
    st.write("")

    with st.expander(f"Schema explorer ({len(schema.columns)} columns)", expanded=False):
        st.dataframe(build_schema_table(schema), width="stretch", hide_index=True)
        st.caption(
            f'The active DataFrame is available to SQL as "{schema.table_name}". '
            "Column names are shown with their pandas and DuckDB types."
        )

    with st.container(border=True):
        st.markdown("#### SQL editor")
        editor_col, example_col = st.columns([3, 1], gap="large")
        with editor_col:
            st.text_area(
                "SQL query",
                key="sql_editor",
                persist_state="session",
                height=EDITOR_HEIGHT,
                label_visibility="collapsed",
                placeholder=SQL_DEFAULT_QUERY,
            )
            run_col, clear_editor_col = st.columns([2, 1])
            with run_col:
                run_clicked = st.button("Run Query", type="primary", width="stretch")
            with clear_editor_col:
                st.button("Clear Editor", width="stretch", on_click=_clear_editor)
        with example_col:
            st.selectbox(
                "Example queries",
                options=[EXAMPLE_PLACEHOLDER, *examples.keys()],
                key="sql_example_choice",
                persist_state="session",
            )
            st.button(
                "Load Example",
                width="stretch",
                on_click=_load_example,
                disabled=st.session_state.get("sql_example_choice") == EXAMPLE_PLACEHOLDER,
            )
            st.button("Reset Default Query", width="stretch", on_click=_reset_editor_to_default)
            st.caption("Examples come from the active schema and are loaded into the editor only.")

        with st.expander("Execution settings", expanded=False):
            max_rows = st.number_input(
                "Row limit",
                min_value=1,
                max_value=HARD_MAX_ROWS,
                key="sql_max_rows",
                persist_state="session",
                step=100,
                help=f"Maximum number of returned rows (up to {format_integer(HARD_MAX_ROWS)}).",
            )
            timeout_seconds = st.number_input(
                "Timeout (seconds)",
                min_value=0.1,
                max_value=MAX_TIMEOUT_SECONDS,
                key="sql_timeout_seconds",
                persist_state="session",
                step=0.5,
                format="%.1f",
                help=f"Wall-clock query timeout (up to {MAX_TIMEOUT_SECONDS:g} seconds).",
            )
            st.caption(
                "Read-only SELECT queries run in an isolated worker process. "
                "Engine memory is limited to 512MB with 2 threads."
            )

    if run_clicked:
        with st.spinner("Running SQL query..."):
            result = execute_query(
                dataframe,
                SqlQueryRequest(
                    sql=st.session_state.get("sql_editor", ""),
                    max_rows=int(st.session_state.get("sql_max_rows", 1000)),
                    timeout_seconds=float(st.session_state.get("sql_timeout_seconds", 5.0)),
                ),
            )
        st.session_state["sql_result"] = result
        history = st.session_state.get("sql_history", [])
        if not isinstance(history, list):
            history = []
        st.session_state["sql_history"] = [build_history_entry(result), *history][:SQL_HISTORY_LIMIT]
        st.session_state["sql_history_choice"] = 0
        register_sql_result(result)

    sql_result = st.session_state.get("sql_result")
    if sql_result is not None:
        _render_results(sql_result)

    st.write("")
    _render_history()
    sync_viz_sources()
