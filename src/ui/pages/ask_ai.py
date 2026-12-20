"""Ask AI placeholder page."""

from __future__ import annotations

import streamlit as st

from src.ui.layout import render_page_header


def render() -> None:
    """Render the Ask AI coming-soon page."""
    render_page_header(
        "Ask AI",
        "Natural-language analysis will be available in a future version.",
    )
    with st.container(border=True):
        st.markdown("### Coming soon")
        st.write(
            "This page will let you ask questions about the active dataset and receive grounded answers using the AI agent, SQL engine, and Python analysis tools."
        )
        st.caption("No external AI services are connected in this version. Uploaded data stays local to the app session.")
