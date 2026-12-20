"""Dataset Explorer page."""

from __future__ import annotations

import streamlit as st

from src.ui.components import build_column_overview_table
from src.ui.layout import render_page_header
from src.ui.state import has_dataset


def render() -> None:
    """Render the Dataset Explorer page."""
    render_page_header(
        "Dataset Explorer",
        "Inspect rows, focus on specific columns, and review column data types.",
    )

    if not has_dataset():
        st.info("Load a dataset from the Overview page to explore it here.")
        return

    dataframe = st.session_state["dataset_df"]
    metadata = st.session_state["metadata"]
    all_columns = list(dataframe.columns)

    with st.container(border=True):
        st.markdown("#### Explore data")
        selected_columns = st.multiselect(
            "Columns to display",
            options=all_columns,
            default=all_columns,
            key="explorer_columns",
        )

        max_rows = max(len(dataframe), 1)
        default_rows = min(25, max_rows)
        row_limit = st.slider(
            "Rows to display",
            min_value=1,
            max_value=max_rows,
            value=default_rows,
            key="explorer_row_limit",
        )

        if not selected_columns:
            st.warning("Select at least one column to display the table.")
        else:
            st.dataframe(
                dataframe[selected_columns].head(int(row_limit)),
                width="stretch",
                hide_index=True,
            )

    st.write("")
    with st.container(border=True):
        st.markdown("#### Column details")
        st.dataframe(build_column_overview_table(metadata), width="stretch", hide_index=True)
