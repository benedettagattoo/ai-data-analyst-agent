"""Layout helpers for the Streamlit dashboard."""

from __future__ import annotations

import streamlit as st

from src.ui.state import PAGE_NAMES, clear_dataset_state, has_dataset
from src.ui.theme import LOGO_SVG, escape_text
from src.ui.theme import inject_styles as apply_theme_styles


def inject_styles() -> None:
    """Inject the centralized dashboard stylesheet."""
    apply_theme_styles()


def _handle_clear_dataset() -> None:
    """Clear dataset state from a callback before widgets are instantiated."""
    clear_dataset_state(reset_page=True)


def _render_brand() -> None:
    """Render the original static analytics logo and product name."""
    st.markdown(
        f'<div class="ada-brand">{LOGO_SVG}'
        '<span class="ada-brand-name">AI Data Analyst</span></div>',
        unsafe_allow_html=True,
    )


def _render_dataset_status() -> None:
    """Render a compact, escaped dataset status block."""
    dataset_name = st.session_state.get("dataset_name")
    dataset_source = st.session_state.get("dataset_source")

    if has_dataset() and dataset_name:
        name = escape_text(dataset_name)
        source = escape_text(dataset_source or "Unknown")
        html = (
            '<div class="ada-sidebar-section">'
            '<div class="ada-sidebar-label">Active dataset</div>'
            f'<div class="ada-dataset-name" title="{name}">{name}</div>'
            f'<div class="ada-dataset-meta">Source: {source}</div>'
            "</div>"
        )
    else:
        html = (
            '<div class="ada-sidebar-section">'
            '<div class="ada-sidebar-label">Dataset</div>'
            '<div class="ada-sidebar-empty">No dataset loaded. Upload a CSV or try the sample.</div>'
            "</div>"
        )

    st.markdown(html, unsafe_allow_html=True)


def render_sidebar() -> str:
    """Render the dark sidebar navigation and dataset controls."""
    with st.sidebar:
        _render_brand()
        st.markdown(
            '<div class="ada-sidebar-nav-label">Navigation</div>',
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=PAGE_NAMES,
            key="current_page",
            label_visibility="collapsed",
        )

        _render_dataset_status()

        st.button(
            "Clear dataset",
            width="stretch",
            disabled=not has_dataset(),
            on_click=_handle_clear_dataset,
        )

    return str(selected_page)


def render_page_header(title: str, description: str) -> None:
    """Render a consistent page title and description."""
    st.title(title)
    st.caption(description)
