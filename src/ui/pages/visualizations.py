"""Visualizations placeholder page."""

from __future__ import annotations

import streamlit as st

from src.ui.layout import render_page_header


def render() -> None:
    """Render the Visualizations coming-soon page."""
    render_page_header(
        "Visualizations",
        "Custom charts and dashboard visuals are planned for a future release.",
    )
    with st.container(border=True):
        st.markdown("### Coming soon")
        st.write(
            "This section will provide configurable charts built from the active dataset, including trend, distribution, and comparison views."
        )
        st.caption("Planned for the next development phase. No visualization engine is implemented yet.")
