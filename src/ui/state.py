"""Session-state helpers for the Streamlit dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.data_loader import get_dataset_metadata, get_descriptive_statistics, load_csv
from src.ui.ai_state import initialize_ask_ai_state, reset_ask_ai_state
from src.sql_engine import DEFAULT_MAX_ROWS, DEFAULT_TIMEOUT_SECONDS
from src.ui.sample_data import (
    SAMPLE_DATASET_NAME,
    SAMPLE_DATASET_PATH,
    SAMPLE_DATASET_SEPARATOR,
)
from src.ui.viz_sources import (
    ORIGINAL_SOURCE,
    ORIGINAL_VIZ_DEFAULTS,
    SQL_FALLBACK_NOTICE,
    SQL_SOURCE,
    SQL_VIZ_DEFAULTS,
    VIZ_SOURCE_DEFAULTS,
    active_viz_source,
    reset_viz_source_state,
)

PAGE_NAMES = [
    "Overview",
    "Dataset Explorer",
    "Data Quality",
    "Statistics",
    "Visualizations",
    "SQL Workspace",
    "Ask AI",
]
SQL_DEFAULT_QUERY = "SELECT *\nFROM dataset\nLIMIT 20"
SQL_EXAMPLE_PLACEHOLDER = "Select an example..."
SQL_HISTORY_LIMIT = 20
SEPARATOR_OPTIONS: dict[str, str] = {
    "Comma (,)": ",",
    "Semicolon (;)": ";",
    "Tab (\\t)": "\t",
    "Pipe (|)": "|",
}
DEFAULT_SEPARATOR_LABEL = "Comma (,)"


@dataclass(frozen=True)
class DatasetPayload:
    """Container for a loaded dataset and its derived metadata."""

    dataframe: pd.DataFrame
    name: str
    source: str
    separator: str
    metadata: dict[str, Any]
    statistics: dict[str, dict[str, Any]]


VIZ_DEFAULTS: dict[str, Any] = {
    **{f"viz_{key}": value for key, value in ORIGINAL_VIZ_DEFAULTS.items()},
    "viz_pending_reset": False,
}

SQL_VIZ_STATE_DEFAULTS: dict[str, Any] = {
    f"viz_sql_{key}": value for key, value in SQL_VIZ_DEFAULTS.items()
}

SQL_DEFAULTS: dict[str, Any] = {
    "sql_editor": SQL_DEFAULT_QUERY,
    "sql_result": None,
    "sql_history": [],
    "sql_max_rows": DEFAULT_MAX_ROWS,
    "sql_timeout_seconds": DEFAULT_TIMEOUT_SECONDS,
    "sql_example_choice": SQL_EXAMPLE_PLACEHOLDER,
    "sql_examples": {},
    "sql_history_choice": 0,
    "sql_dataset_generation": 0,
    "sql_bound_dataframe_id": None,
}


def initialize_state() -> None:
    """Initialize Streamlit session-state keys used by the app."""
    defaults: dict[str, Any] = {
        "dataset_df": None,
        "dataset_name": None,
        "dataset_source": None,
        "metadata": None,
        "statistics": None,
        "active_separator_label": DEFAULT_SEPARATOR_LABEL,
        "current_page": "Overview",
        "dataset_generation": 0,
        "load_error": None,
        "load_notice": None,
        "uploader_key": 0,
        **VIZ_DEFAULTS,
        **SQL_VIZ_STATE_DEFAULTS,
        **VIZ_SOURCE_DEFAULTS,
        **SQL_DEFAULTS,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    initialize_ask_ai_state()


def reset_sql_state() -> None:
    """Reset SQL Workspace state without touching the active dataset."""
    generation = int(st.session_state.get("dataset_generation", 0))
    for key, value in SQL_DEFAULTS.items():
        st.session_state[key] = value
    st.session_state["sql_dataset_generation"] = generation
    reset_viz_source_state(SQL_SOURCE)
    st.session_state["viz_sql_result_id"] = None
    st.session_state["viz_sql_metadata"] = None
    if active_viz_source() == SQL_SOURCE:
        st.session_state["viz_source"] = ORIGINAL_SOURCE
        st.session_state["viz_source_notice"] = SQL_FALLBACK_NOTICE


def clear_dataset_state(*, reset_page: bool = True) -> None:
    """Reset dataset-related state and clear the uploader widget."""
    st.session_state["dataset_df"] = None
    st.session_state["dataset_name"] = None
    st.session_state["dataset_source"] = None
    st.session_state["metadata"] = None
    st.session_state["statistics"] = None
    st.session_state["load_error"] = None
    st.session_state["load_notice"] = None
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1
    st.session_state["dataset_generation"] = int(st.session_state.get("dataset_generation", 0)) + 1
    reset_visualization_state()
    reset_sql_state()
    reset_ask_ai_state()
    st.session_state["viz_pending_reset"] = True
    if reset_page:
        st.session_state["current_page"] = "Overview"


def has_dataset() -> bool:
    """Return True when a dataset is currently loaded."""
    return st.session_state.get("dataset_df") is not None


def get_active_separator() -> str:
    """Return the currently selected separator character."""
    label = st.session_state.get("active_separator_label", DEFAULT_SEPARATOR_LABEL)
    return SEPARATOR_OPTIONS.get(label, ",")


def build_payload(
    dataframe: pd.DataFrame,
    *,
    name: str,
    source: str,
    separator: str,
) -> DatasetPayload:
    """Build a dataset payload with metadata and descriptive statistics."""
    metadata = get_dataset_metadata(dataframe, source_name=name)
    statistics = get_descriptive_statistics(dataframe)
    return DatasetPayload(
        dataframe=dataframe,
        name=name,
        source=source,
        separator=separator,
        metadata=metadata,
        statistics=statistics,
    )


def reset_visualization_state() -> None:
    """Clear chart builder selections and rendered chart artifacts."""
    nonce = int(st.session_state.get("viz_widget_nonce", 0)) + 1
    for key, value in VIZ_DEFAULTS.items():
        st.session_state[key] = value
    # Bump nonce so stale widget keys from a previous dataset are never reused.
    st.session_state["viz_widget_nonce"] = nonce
    st.session_state["viz_filters"] = []
    st.session_state["viz_filter_id"] = 0
    sql_nonce = int(st.session_state.get("viz_sql_widget_nonce", 0)) + 1
    for key, value in SQL_VIZ_STATE_DEFAULTS.items():
        st.session_state[key] = value
    st.session_state["viz_sql_widget_nonce"] = sql_nonce


def set_active_dataset(payload: DatasetPayload, *, notice: str | None = None) -> None:
    """Store a loaded dataset in session state and reset stale chart state."""
    st.session_state["dataset_df"] = payload.dataframe
    st.session_state["dataset_name"] = payload.name
    st.session_state["dataset_source"] = payload.source
    st.session_state["metadata"] = payload.metadata
    st.session_state["statistics"] = payload.statistics
    st.session_state["load_error"] = None
    st.session_state["load_notice"] = notice
    st.session_state["dataset_generation"] = int(st.session_state.get("dataset_generation", 0)) + 1
    reset_visualization_state()
    reset_sql_state()
    reset_ask_ai_state()
    st.session_state["viz_pending_reset"] = True


def _format_load_error(error: Exception) -> str:
    """Convert loader errors into user-friendly messages."""
    if isinstance(error, (FileNotFoundError, IsADirectoryError)):
        return str(error)
    if isinstance(error, (TypeError, ValueError)):
        return f"Unable to load the CSV file: {error}"
    return "Unable to load the CSV file due to an unexpected error."


def load_dataset_from_upload(uploaded_file: Any, separator: str) -> bool:
    """Load an uploaded CSV file into session state."""
    if uploaded_file is None:
        st.session_state["load_error"] = "Please select a CSV file before loading."
        st.session_state["load_notice"] = None
        return False

    previous_name = st.session_state.get("dataset_name")
    had_dataset = has_dataset()
    try:
        dataframe = load_csv(uploaded_file, sep=separator)
        payload = build_payload(
            dataframe,
            name=uploaded_file.name,
            source="Uploaded file",
            separator=separator,
        )
    except Exception as error:  # noqa: BLE001 - show a safe UI message.
        st.session_state["load_error"] = _format_load_error(error)
        if had_dataset and previous_name:
            st.session_state["load_notice"] = (
                f"The previous dataset remains active: {previous_name}."
            )
        else:
            st.session_state["load_notice"] = None
        return False

    set_active_dataset(payload, notice=f"Loaded dataset: {payload.name}")
    return True


def load_sample_dataset() -> bool:
    """Load the bundled sample dataset into session state."""
    previous_name = st.session_state.get("dataset_name")
    had_dataset = has_dataset()
    try:
        dataframe = load_csv(SAMPLE_DATASET_PATH, sep=SAMPLE_DATASET_SEPARATOR)
        payload = build_payload(
            dataframe,
            name=SAMPLE_DATASET_NAME,
            source="Sample dataset",
            separator=SAMPLE_DATASET_SEPARATOR,
        )
    except Exception as error:  # noqa: BLE001 - show a safe UI message.
        st.session_state["load_error"] = _format_load_error(error)
        if had_dataset and previous_name:
            st.session_state["load_notice"] = (
                f"The previous dataset remains active: {previous_name}."
            )
        else:
            st.session_state["load_notice"] = None
        return False

    set_active_dataset(payload, notice="Sample dataset loaded successfully.")
    return True
