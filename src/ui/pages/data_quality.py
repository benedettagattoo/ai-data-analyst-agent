"""Data Quality page."""

from __future__ import annotations

import streamlit as st

from src.ui.components import (
    build_missing_values_table,
    calculate_duplicate_percentage,
    calculate_missing_cells,
    render_missing_percentage_chart,
    render_missing_values_chart,
    render_quality_kpi_cards,
)
from src.ui.layout import render_page_header
from src.ui.state import has_dataset


def render() -> None:
    """Render the Data Quality page."""
    render_page_header(
        "Data Quality",
        "Review missing values, duplicates, and column-level quality signals before analysis.",
    )

    if not has_dataset():
        st.info("Load a dataset from the Overview page to review data quality.")
        return

    metadata = st.session_state["metadata"]
    missing_table = build_missing_values_table(metadata)
    missing_cells = calculate_missing_cells(metadata)
    duplicate_rows = int(metadata.get("duplicate_rows", 0))
    duplicate_percentage = calculate_duplicate_percentage(metadata)

    if missing_cells == 0 and duplicate_rows == 0:
        st.success("No missing values or duplicate rows were detected in the active dataset.")
    else:
        st.warning("Data quality issues were detected. Review the details below before analysis.")

    render_quality_kpi_cards(metadata)

    chart_col1, chart_col2 = st.columns(2, gap="large")
    with chart_col1:
        with st.container(border=True):
            st.markdown(
                '<div class="ada-chart-title">Missing values by column</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="ada-chart-caption">Missing cell counts per column.</div>',
                unsafe_allow_html=True,
            )
            render_missing_values_chart(metadata)
    with chart_col2:
        with st.container(border=True):
            st.markdown(
                '<div class="ada-chart-title">Missing percentage by column</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="ada-chart-caption">Share of missing values in each column.</div>',
                unsafe_allow_html=True,
            )
            render_missing_percentage_chart(missing_table)

    st.write("")
    with st.container(border=True):
        st.markdown("#### Column quality table")
        st.dataframe(missing_table, width="stretch", hide_index=True)

    with st.container(border=True):
        st.markdown("#### Duplicate rows summary")
        st.write(
            f"The dataset contains **{duplicate_rows:,}** duplicate rows "
            f"({duplicate_percentage:.2f}% of {int(metadata.get('rows', 0)):,} total rows)."
        )
