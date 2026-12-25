"""Streamlit entry point for the AI Data Analyst dashboard."""

from __future__ import annotations

import streamlit as st

from src.ui.layout import inject_styles, render_sidebar
from src.ui.pages import (
    ask_ai,
    data_quality,
    dataset_explorer,
    overview,
    sql_workspace,
    statistics,
    visualizations,
)
from src.ui.state import initialize_state


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(
        page_title="AI Data Analyst",
        page_icon="AI",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    initialize_state()
    inject_styles()

    page = render_sidebar()

    if page == "Overview":
        overview.render()
    elif page == "Dataset Explorer":
        dataset_explorer.render()
    elif page == "Data Quality":
        data_quality.render()
    elif page == "Statistics":
        statistics.render()
    elif page == "Visualizations":
        visualizations.render()
    elif page == "SQL Workspace":
        sql_workspace.render()
    elif page == "Ask AI":
        ask_ai.render()
    else:
        overview.render()


if __name__ == "__main__":
    main()
