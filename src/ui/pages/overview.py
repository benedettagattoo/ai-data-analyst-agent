"""Overview and onboarding pages for the dashboard."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.ui.components import (
    format_memory_usage,
    render_column_types_chart,
    render_kpi_cards,
    render_missing_values_chart,
)
from src.ui.state import (
    SEPARATOR_OPTIONS,
    get_active_separator,
    has_dataset,
    load_dataset_from_upload,
    load_sample_dataset,
)
from src.ui.theme import escape_text, icon

FEATURE_CARDS = [
    {
        "icon": "explore",
        "title": "Explore your data",
        "text": "Filter rows and columns in an interactive table.",
    },
    {
        "icon": "quality",
        "title": "Check data quality",
        "text": "Spot missing values and duplicates at a glance.",
    },
    {
        "icon": "statistics",
        "title": "Discover statistics",
        "text": "Review numerical and categorical summaries.",
    },
]


def _render_upload_card() -> None:
    """Render the upload controls inside a highlighted card."""
    with st.container(border=True):
        st.markdown(
            f'<div class="ada-upload-icon">{icon("upload", size=24)}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("#### Upload your CSV")
        uploaded_file = st.file_uploader(
            "CSV file",
            type=["csv"],
            accept_multiple_files=False,
            key=f"csv_uploader_{st.session_state.get('uploader_key', 0)}",
            help="CSV files are processed locally in this app session.",
        )
        st.selectbox(
            "CSV separator",
            options=list(SEPARATOR_OPTIONS.keys()),
            key="active_separator_label",
            help="Choose the separator used by your CSV file.",
        )

        action_col1, action_col2 = st.columns(2)
        with action_col1:
            if st.button("Load Dataset", type="primary", width="stretch"):
                if load_dataset_from_upload(uploaded_file, get_active_separator()):
                    st.rerun()
        with action_col2:
            if st.button("Try sample dataset", width="stretch"):
                if load_sample_dataset():
                    st.rerun()

        st.caption(
            "Supported: CSV with a header row and consistent columns. "
            "The sample dataset always uses a comma separator."
        )


def _render_feature_cards() -> None:
    """Render three compact onboarding feature cards."""
    cards: list[str] = []
    for feature in FEATURE_CARDS:
        cards.append(
            '<article class="ada-feature-card">'
            f'<span class="ada-feature-icon">{icon(feature["icon"], size=19)}</span>'
            f'<div class="ada-feature-title">{escape_text(feature["title"])}</div>'
            f'<div class="ada-feature-text">{escape_text(feature["text"])}</div>'
            "</article>"
        )
    st.markdown(f'<div class="ada-card-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def _render_empty_state() -> None:
    """Render the redesigned welcome screen."""
    st.title("Turn your data into insights.")
    st.markdown(
        '<div class="ada-subtitle">Upload a CSV file to explore, understand and visualize your data.</div>',
        unsafe_allow_html=True,
    )

    _render_upload_card()
    st.write("")
    _render_feature_cards()


def _render_identity(metadata: dict[str, Any]) -> None:
    """Render row 1: title and compact dataset identity."""
    st.title("Overview")

    name = escape_text(st.session_state.get("dataset_name") or "Unknown dataset")
    source = escape_text(st.session_state.get("dataset_source") or "Unknown")
    memory = escape_text(format_memory_usage(int(metadata.get("memory_usage_bytes", 0))))

    st.markdown(
        '<div class="ada-identity">'
        f'<strong title="{name}">{name}</strong>'
        '<span class="ada-dot">•</span>'
        f'<span>Source: {source}</span>'
        '<span class="ada-dot">•</span>'
        f'<span>Memory: {memory}</span>'
        "</div>",
        unsafe_allow_html=True,
    )


def _render_preview(dataframe: Any) -> None:
    """Render row 4: full-width data preview with row selector."""
    with st.container(border=True):
        st.markdown("#### Data preview")
        row_options = [10, 25, 50, 100]
        max_rows = len(dataframe)
        available_options = [option for option in row_options if option < max_rows] + [max_rows]
        preview_rows = st.selectbox(
            "Rows to preview",
            options=available_options,
            index=min(0, len(available_options) - 1),
            key="overview_preview_rows",
        )
        st.dataframe(dataframe.head(int(preview_rows)), width="stretch", hide_index=True)


def render() -> None:
    """Render the Overview page."""
    error = st.session_state.get("load_error")
    notice = st.session_state.get("load_notice")

    if not has_dataset():
        if error:
            st.error(error)
        if notice:
            st.info(notice)
        _render_empty_state()
        return

    if error:
        st.error(error)
    if notice:
        st.info(notice)

    metadata = st.session_state["metadata"]

    _render_identity(metadata)
    st.write("")
    render_kpi_cards(metadata)

    chart_col1, chart_col2 = st.columns(2, gap="large")
    with chart_col1:
        with st.container(border=True):
            st.markdown('<div class="ada-chart-title">Column types distribution</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="ada-chart-caption">Grouped by actual pandas dtype.</div>',
                unsafe_allow_html=True,
            )
            render_column_types_chart(metadata.get("dtypes", {}))
    with chart_col2:
        with st.container(border=True):
            st.markdown('<div class="ada-chart-title">Missing values by column</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="ada-chart-caption">Counts and percentages from dataset metadata.</div>',
                unsafe_allow_html=True,
            )
            render_missing_values_chart(metadata)

    st.write("")
    _render_preview(st.session_state["dataset_df"])
