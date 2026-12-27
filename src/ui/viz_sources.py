"""Source-aware state helpers for connecting SQL results to the Chart Builder.

The Visualizations page supports two independent data sources:

- ``Original dataset``: the active uploaded/sample CSV.
- ``SQL query results``: the last successful, non-empty ``SqlQueryResult``.

Each source owns its own chart configuration, filters, widget nonce, and chart
artifacts. Switching sources never copies column selections or filters across
sources, and SQL results are never re-executed by the visualization layer.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.data_loader import get_dataset_metadata
from src.sql_engine import SqlQueryResult
from src.visualization import TRUNCATED_SOURCE_WARNING

ORIGINAL_SOURCE = "Original dataset"
SQL_SOURCE = "SQL query results"
VIZ_SOURCE_OPTIONS = (ORIGINAL_SOURCE, SQL_SOURCE)

SQL_SOURCE_UNAVAILABLE_CAPTION = (
    "Run a non-empty SQL query in SQL Workspace and click **Visualize Results** "
    "to chart query output."
)
SQL_FALLBACK_NOTICE = (
    "SQL query results are no longer available. Switched to the original dataset."
)

ORIGINAL_VIZ_DEFAULTS: dict[str, Any] = {
    "chart_type": "bar",
    "spec_signature": None,
    "last_spec": None,
    "last_figure": None,
    "last_prepared": None,
    "last_error": None,
    "last_empty": False,
    "filters": [],
    "filter_id": 0,
    "widget_nonce": 0,
}

SQL_VIZ_DEFAULTS: dict[str, Any] = {
    **ORIGINAL_VIZ_DEFAULTS,
    "result_id": None,
    "metadata": None,
}

VIZ_SOURCE_DEFAULTS: dict[str, Any] = {
    "viz_source": ORIGINAL_SOURCE,
    "viz_source_notice": None,
    "sql_result_generation": 0,
    "sql_bound_result_id": None,
}


def _source_prefix(source: str) -> str:
    return "viz_sql_" if source == SQL_SOURCE else "viz_"


def viz_key(field: str, source: str | None = None) -> str:
    """Return the session-state key for one chart-builder field of a source."""
    active = source or active_viz_source()
    return f"{_source_prefix(active)}{field}"


def viz_get(field: str, default: Any = None, *, source: str | None = None) -> Any:
    """Read a chart-builder value for the given (or active) source."""
    key = viz_key(field, source)
    if key not in st.session_state:
        return default
    return st.session_state[key]


def viz_set(field: str, value: Any, *, source: str | None = None) -> None:
    """Write a chart-builder value for the given (or active) source."""
    st.session_state[viz_key(field, source)] = value


def active_viz_source() -> str:
    """Return the currently selected chart source, defaulting to original."""
    selected = st.session_state.get("viz_source")
    return selected if selected in VIZ_SOURCE_OPTIONS else ORIGINAL_SOURCE


def is_visualizable_sql_result(result: Any) -> bool:
    """Return True only for successful SQL results with at least one row/column."""
    if not isinstance(result, SqlQueryResult) or not result.ok:
        return False
    df = result.dataframe
    if not isinstance(df, pd.DataFrame) or df.empty:
        return False
    return len(result.columns) > 0 and len(df.columns) > 0


def sql_viz_available() -> bool:
    """Return True when a valid, non-empty SQL result is available."""
    return is_visualizable_sql_result(st.session_state.get("sql_result"))


def available_viz_sources() -> list[str]:
    """Return the selectable chart sources for the current session."""
    if sql_viz_available():
        return list(VIZ_SOURCE_OPTIONS)
    return [ORIGINAL_SOURCE]


def sql_result_metadata(result: SqlQueryResult) -> dict[str, Any]:
    """Build independent, JSON-compatible metadata for a SQL result.

    The original dataset's metadata is never reused. ``source_truncated`` and
    ``source_row_limit`` feed the visualization engine's preparation report and
    figure metadata so truncation is preserved in warnings and exports.
    """
    if result.dataframe is None:
        return {}
    metadata = get_dataset_metadata(result.dataframe, source_name=SQL_SOURCE)
    metadata["source_kind"] = "sql_query_result"
    metadata["source_name"] = SQL_SOURCE
    metadata["source_sql"] = str(result.sql)
    metadata["source_truncated"] = bool(result.truncated)
    metadata["source_row_limit"] = (
        int(result.limit_applied) if result.limit_applied is not None else None
    )
    return metadata


def sql_result_identifier(result: Any) -> str | None:
    """Return a stable, unique generation identifier for a SQL result.

    A monotonic execution counter is used for results produced by the SQL
    Workspace. Results injected directly into session state still receive a
    distinct identifier based on object identity and result metadata, so two
    different queries with identical column names and row counts never share
    chart state.
    """
    if not is_visualizable_sql_result(result):
        return None
    bound_id = st.session_state.get("sql_bound_result_id")
    generation = st.session_state.get("sql_result_generation")
    if (
        isinstance(generation, int)
        and generation > 0
        and bound_id == id(result)
    ):
        return f"gen-{generation}"
    df = result.dataframe
    fingerprint = (
        str(result.sql),
        int(result.row_count),
        tuple(str(column) for column in result.columns),
        id(df),
    )
    return f"obj-{id(result)}-{hash(fingerprint)}"


def reset_viz_source_state(source: str) -> None:
    """Reset chart configuration and artifacts for one source only."""
    prefix = _source_prefix(source)
    defaults = SQL_VIZ_DEFAULTS if source == SQL_SOURCE else ORIGINAL_VIZ_DEFAULTS
    old_nonce = int(st.session_state.get(f"{prefix}widget_nonce", 0))
    for field, value in defaults.items():
        st.session_state[f"{prefix}{field}"] = value
    # Bump nonce so Streamlit never reuses stale widget keys for new columns.
    st.session_state[f"{prefix}widget_nonce"] = old_nonce + 1


def register_sql_result(result: SqlQueryResult) -> None:
    """Register a newly executed SQL result and invalidate old SQL charts.

    Original dataset chart configuration is intentionally left untouched.
    """
    reset_viz_source_state(SQL_SOURCE)
    generation = int(st.session_state.get("sql_result_generation", 0)) + 1
    st.session_state["sql_result_generation"] = generation
    st.session_state["sql_bound_result_id"] = id(result)
    if is_visualizable_sql_result(result):
        st.session_state["viz_sql_result_id"] = f"gen-{generation}"
        st.session_state["viz_sql_metadata"] = sql_result_metadata(result)
    else:
        st.session_state["viz_sql_result_id"] = None
        st.session_state["viz_sql_metadata"] = None
    sync_viz_sources()


def invalidate_sql_viz(*, notify_if_active: bool = True) -> None:
    """Invalidate SQL visualization state after a failure, empty result or clear."""
    reset_viz_source_state(SQL_SOURCE)
    st.session_state["viz_sql_result_id"] = None
    st.session_state["viz_sql_metadata"] = None
    if notify_if_active and active_viz_source() == SQL_SOURCE:
        st.session_state["viz_source"] = ORIGINAL_SOURCE
        st.session_state["viz_source_notice"] = SQL_FALLBACK_NOTICE


def _sql_result_stale_for_dataset() -> bool:
    """Return True when a stored SQL result predates the active dataset."""
    generation = st.session_state.get("dataset_generation", 0)
    sql_generation = st.session_state.get("sql_dataset_generation")
    if sql_generation is not None and sql_generation != generation:
        return True
    bound_df_id = st.session_state.get("sql_bound_dataframe_id")
    dataframe = st.session_state.get("dataset_df")
    return bound_df_id is not None and dataframe is not None and bound_df_id != id(dataframe)


def sync_viz_sources() -> None:
    """Reconcile chart sources with the current SQL result before rendering.

    Called on both the SQL Workspace and Visualizations pages. New/changed
    results invalidate SQL chart state; failed, empty, or cleared results fall
    back to the original dataset and inform the user.
    """
    result = st.session_state.get("sql_result")
    if _sql_result_stale_for_dataset():
        result = None
        st.session_state["sql_result"] = None
    valid = is_visualizable_sql_result(result)
    current_id = sql_result_identifier(result) if valid else None
    stored_id = st.session_state.get("viz_sql_result_id")

    if not valid or current_id != stored_id:
        reset_viz_source_state(SQL_SOURCE)
        st.session_state["viz_sql_result_id"] = current_id
        st.session_state["viz_sql_metadata"] = (
            sql_result_metadata(result) if valid else None
        )
        if not valid and notify_fallback_needed():
            st.session_state["viz_source"] = ORIGINAL_SOURCE
            st.session_state["viz_source_notice"] = SQL_FALLBACK_NOTICE
    elif valid and st.session_state.get("viz_sql_metadata") is None:
        st.session_state["viz_sql_metadata"] = sql_result_metadata(result)

    if active_viz_source() == SQL_SOURCE and not valid:
        st.session_state["viz_source"] = ORIGINAL_SOURCE
        st.session_state["viz_source_notice"] = SQL_FALLBACK_NOTICE


def notify_fallback_needed() -> bool:
    """Return True when an invalid SQL result was the active chart source."""
    return active_viz_source() == SQL_SOURCE


def select_viz_source_from_widget() -> None:
    """Persist the source selected in the data source widget.

    The Widget key (``viz_source_select``) is intentionally separate from the
    persisted ``viz_source`` state so Streamlit's widget cleanup when leaving
    the Visualizations page cannot silently reset the active chart source.
    """
    if st.session_state.get("current_page") != "Visualizations":
        return
    value = st.session_state.get("viz_source_select")
    if value in available_viz_sources():
        st.session_state["viz_source"] = value
        st.session_state["viz_source_notice"] = None


def activate_sql_source() -> None:
    """Navigate to Visualizations with the current SQL result as chart source.

    This never executes the SQL query; it only points the Chart Builder at the
    already stored ``SqlQueryResult`` DataFrame.
    """
    result = st.session_state.get("sql_result")
    if not is_visualizable_sql_result(result):
        return
    sync_viz_sources()
    st.session_state["viz_source"] = SQL_SOURCE
    st.session_state["viz_source_notice"] = None
    st.session_state["current_page"] = "Visualizations"


def source_info() -> dict[str, Any]:
    """Return display metadata for the active chart source."""
    source = active_viz_source()
    if source == SQL_SOURCE:
        result = st.session_state.get("sql_result")
        metadata = st.session_state.get("viz_sql_metadata") or {}
        df = result.dataframe if is_visualizable_sql_result(result) else None
        return {
            "source": SQL_SOURCE,
            "name": SQL_SOURCE,
            "rows": int(len(df)) if df is not None else 0,
            "columns": int(len(df.columns)) if df is not None else 0,
            "truncated": bool(result.truncated) if result is not None else False,
            "row_limit": result.limit_applied if result is not None else None,
            "sql": str(result.sql) if result is not None else "",
            "metadata": metadata,
            "truncated_warning": TRUNCATED_SOURCE_WARNING,
        }
    df = st.session_state.get("dataset_df")
    return {
        "source": ORIGINAL_SOURCE,
        "name": st.session_state.get("dataset_name") or ORIGINAL_SOURCE,
        "rows": int(len(df)) if isinstance(df, pd.DataFrame) else 0,
        "columns": int(len(df.columns)) if isinstance(df, pd.DataFrame) else 0,
        "truncated": False,
        "row_limit": None,
        "sql": None,
        "metadata": st.session_state.get("metadata"),
        "truncated_warning": None,
    }
