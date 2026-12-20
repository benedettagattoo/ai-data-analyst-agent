"""Statistics page."""

from __future__ import annotations

import streamlit as st

from src.ui.components import format_statistics_table, split_statistics_by_dtype
from src.ui.layout import render_page_header
from src.ui.state import has_dataset


def render() -> None:
    """Render the Statistics page."""
    render_page_header(
        "Statistics",
        "Review descriptive statistics for numerical, categorical, and datetime columns.",
    )

    if not has_dataset():
        st.info("Load a dataset from the Overview page to view statistics.")
        return

    statistics = st.session_state.get("statistics") or {}
    dtypes = (st.session_state.get("metadata") or {}).get("dtypes") or {}
    numeric_df, categorical_df, datetime_df = split_statistics_by_dtype(statistics, dtypes)

    with st.container(border=True):
        st.markdown("#### Numerical statistics")
        if numeric_df.empty:
            st.info("No numerical columns were detected in this dataset.")
        else:
            st.dataframe(
                format_statistics_table(numeric_df), width="stretch", hide_index=True
            )

    st.write("")
    with st.container(border=True):
        st.markdown("#### Categorical statistics")
        if categorical_df.empty:
            st.info("No categorical columns were detected in this dataset.")
        else:
            st.dataframe(
                format_statistics_table(categorical_df), width="stretch", hide_index=True
            )

    if not datetime_df.empty:
        st.write("")
        with st.container(border=True):
            st.markdown("#### Datetime statistics")
            st.dataframe(
                format_statistics_table(datetime_df), width="stretch", hide_index=True
            )

    st.write("")
    with st.container(border=True):
        st.caption(
            "Statistics come from the loaded dataset's profiling output. "
            "Unavailable statistics are shown as an em dash (—)."
        )
