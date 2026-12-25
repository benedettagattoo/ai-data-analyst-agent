"""Centralized design system and static assets for the Streamlit dashboard."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

PALETTE = {
    "sidebar": "#0F172A",
    "sidebar_secondary": "#1E293B",
    "main": "#F8FAFC",
    "card": "#FFFFFF",
    "primary": "#6366F1",
    "primary_hover": "#4F46E5",
    "positive": "#10B981",
    "warning": "#F59E0B",
    "error": "#EF4444",
    "text": "#0F172A",
    "secondary_text": "#475569",
    "border": "#E2E8F0",
}

LOGO_SVG = """
<svg viewBox="0 0 40 40" width="34" height="34" role="img" aria-label="AI Data Analyst logo">
  <rect x="1" y="1" width="38" height="38" rx="11" fill="#6366F1"/>
  <rect x="10" y="21" width="5" height="10" rx="2" fill="#FFFFFF" opacity="0.75"/>
  <rect x="18" y="15" width="5" height="16" rx="2" fill="#FFFFFF" opacity="0.9"/>
  <rect x="26" y="9" width="5" height="22" rx="2" fill="#FFFFFF"/>
  <circle cx="12.5" cy="12.5" r="2.5" fill="#10B981"/>
  <path d="M13 15.5 23 9.5" stroke="#FFFFFF" stroke-width="1.6" stroke-linecap="round" opacity="0.7"/>
</svg>
""".strip()

_ICON_PATHS: dict[str, str] = {
    "upload": '<path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5"/><path d="M4.5 15.5v2.25A2.25 2.25 0 0 0 6.75 20h10.5a2.25 2.25 0 0 0 2.25-2.25V15.5"/>',
    "rows": '<rect x="4" y="5" width="16" height="4" rx="1.5"/><rect x="4" y="11" width="16" height="4" rx="1.5"/><rect x="4" y="17" width="16" height="3" rx="1.5"/>',
    "columns": '<rect x="4" y="4" width="5" height="16" rx="1.5"/><rect x="10.5" y="4" width="5" height="16" rx="1.5"/><rect x="17" y="4" width="3" height="16" rx="1.5"/>',
    "missing": '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5v5.5"/><circle cx="12" cy="16.5" r="0.9" fill="currentColor" stroke="none"/>',
    "duplicate": '<rect x="8" y="8" width="11" height="11" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/>',
    "explore": '<circle cx="10.5" cy="10.5" r="5.5"/><path d="m14.5 14.5 5 5"/><path d="M10.5 8v5M8 10.5h5"/>',
    "quality": '<path d="M12 3.5 19 6v5.5c0 4.2-2.8 7.4-7 9-4.2-1.6-7-4.8-7-9V6l7-2.5Z"/><path d="m9 12 2 2 4-4"/>',
    "statistics": '<path d="M4 19.5h16"/><rect x="5.5" y="12" width="3" height="5" rx="1"/><rect x="10.5" y="8" width="3" height="9" rx="1"/><rect x="15.5" y="4" width="3" height="13" rx="1"/>',
    "database": '<ellipse cx="12" cy="5.5" rx="8" ry="3"/><path d="M4 5.5v6c0 1.66 3.58 3 8 3s8-1.34 8-3v-6"/><path d="M4 11.5v6c0 1.66 3.58 3 8 3s8-1.34 8-3v-6"/>',
}

_DB_ICON_MASK = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
    "fill='none' stroke='black' stroke-width='1.9' stroke-linecap='round' stroke-linejoin='round'%3E"
    "%3Cellipse cx='12' cy='5.5' rx='8' ry='3'/%3E"
    "%3Cpath d='M4 5.5v6c0 1.66 3.58 3 8 3s8-1.34 8-3v-6'/%3E"
    "%3Cpath d='M4 11.5v6c0 1.66 3.58 3 8 3s8-1.34 8-3v-6'/%3E%3C/svg%3E"
)

GLOBAL_CSS = f"""
<style>
:root {{
  --ada-sidebar: {PALETTE['sidebar']};
  --ada-sidebar-secondary: {PALETTE['sidebar_secondary']};
  --ada-main: {PALETTE['main']};
  --ada-card: {PALETTE['card']};
  --ada-primary: {PALETTE['primary']};
  --ada-primary-hover: {PALETTE['primary_hover']};
  --ada-positive: {PALETTE['positive']};
  --ada-warning: {PALETTE['warning']};
  --ada-error: {PALETTE['error']};
  --ada-text: {PALETTE['text']};
  --ada-secondary: {PALETTE['secondary_text']};
  --ada-border: {PALETTE['border']};
}}

.stApp {{ background: var(--ada-main); }}
.block-container {{ padding: 1.6rem 2.2rem 2.4rem; max-width: 1500px; }}

h1, h2, h3, h4 {{
  color: var(--ada-text);
  font-weight: 700;
  letter-spacing: -0.02em;
}}
p, li, .stCaption {{ color: var(--ada-secondary); }}
[data-testid="stCaptionContainer"] {{ opacity: 1; }}
.ada-subtitle {{
  color: var(--ada-text);
  font-size: 1.02rem;
  line-height: 1.5;
  margin: -0.35rem 0 0.9rem;
}}

div[data-testid="stContainer"] {{
  border: 1px solid var(--ada-border) !important;
  border-radius: 14px !important;
  box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
}}

/* Buttons ----------------------------------------------------------------- */
/* Button labels live in nested <p> elements; inherit the button's own color
   so enabled, hover, active, focus and disabled states stay consistent. */
button p, button li, button .stCaption {{
  color: inherit;
}}
button[data-testid="stBaseButton-primary"]:not(:disabled) {{
  color: #FFFFFF !important;
  background-color: var(--ada-primary) !important;
  border-color: var(--ada-primary) !important;
}}
button[data-testid="stBaseButton-primary"]:not(:disabled):hover,
button[data-testid="stBaseButton-primary"]:not(:disabled):focus-visible {{
  color: #FFFFFF !important;
  background-color: var(--ada-primary-hover) !important;
  border-color: var(--ada-primary-hover) !important;
}}
button[data-testid="stBaseButton-primary"]:not(:disabled):focus-visible {{
  outline: 2px solid #FFFFFF;
  outline-offset: 2px;
  box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.45);
}}
button[data-testid="stBaseButton-primary"]:not(:disabled):active {{
  color: #FFFFFF !important;
  background-color: #4338CA !important;
  border-color: #4338CA !important;
}}
button[data-testid="stBaseButton-primary"]:disabled {{
  color: #64748B !important;
  background-color: #E2E8F0 !important;
  border-color: #CBD5E1 !important;
  cursor: not-allowed;
}}

/* Native SQL editor -------------------------------------------------------- */
[data-testid="stTextArea"] textarea {{
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
  font-size: 0.9rem;
  line-height: 1.6;
  padding: 0.8rem 0.9rem;
  tab-size: 2;
  resize: vertical;
}}

/* Sidebar ---------------------------------------------------------------- */
[data-testid="stSidebar"] {{
  background: var(--ada-sidebar) !important;
  border-right: 1px solid rgba(226, 232, 240, 0.08);
}}
[data-testid="stSidebar"] > div:first-child {{ background: var(--ada-sidebar) !important; }}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,
[data-testid="stSidebar"] label {{ color: #E2E8F0; }}
[data-testid="stSidebar"] .st-emotion-cache-1afsqcw p {{ color: #E2E8F0; }}

.ada-brand {{
  display: flex;
  align-items: center;
  gap: 0.55rem;
  padding: 0.2rem 0 0;
}}
.ada-sidebar-nav-label {{
  color: #94A3B8;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  margin: 0.6rem 0 0.35rem;
}}
.ada-brand-name {{
  color: #FFFFFF;
  font-size: 1.05rem;
  font-weight: 700;
  letter-spacing: -0.01em;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-testid="stWidgetLabel"] {{
  color: #94A3B8 !important;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  padding-bottom: 0.25rem;
}}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] {{ gap: 0.2rem; }}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div {{ margin: 0; }}

[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{
  display: flex;
  align-items: center;
  gap: 0.65rem;
  width: 100%;
  min-height: 2.4rem;
  padding: 0.5rem 0.7rem;
  border-radius: 10px;
  color: #CBD5E1;
  background: transparent;
  cursor: pointer;
  transition: background 0.15s ease, color 0.15s ease;
}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{
  display: none;
}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]::before {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 1.15rem;
  font-size: 1rem;
  line-height: 1;
  opacity: 0.9;
}}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(1) label[data-testid="stRadioOption"]::before {{ content: "▦"; }}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(2) label[data-testid="stRadioOption"]::before {{ content: "▤"; }}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(3) label[data-testid="stRadioOption"]::before {{ content: "◇"; }}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(4) label[data-testid="stRadioOption"]::before {{ content: "∿"; }}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(5) label[data-testid="stRadioOption"]::before {{ content: "◔"; }}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(6) label[data-testid="stRadioOption"]::before {{
  content: "";
  width: 1rem;
  height: 1rem;
  background-color: currentColor;
  -webkit-mask: center / contain no-repeat url("{_DB_ICON_MASK}");
  mask: center / contain no-repeat url("{_DB_ICON_MASK}");
}}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(7) label[data-testid="stRadioOption"]::before {{ content: "✦"; }}

[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div:nth-child(7) label[data-testid="stRadioOption"]::after {{
  content: "Coming soon";
  margin-left: auto;
  padding: 0.12rem 0.4rem;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.16);
  color: #CBD5E1;
  font-size: 0.6rem;
  font-weight: 700;
  letter-spacing: 0.02em;
  text-transform: none;
}}

[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{
  background: var(--ada-sidebar-secondary);
  color: #FFFFFF;
}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {{
  background: var(--ada-primary);
  color: #FFFFFF;
  box-shadow: 0 6px 14px rgba(99, 102, 241, 0.28);
}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"]::after {{
  background: rgba(255, 255, 255, 0.18);
  color: #FFFFFF;
}}

.ada-sidebar-section {{
  margin-top: 0.85rem;
  padding-top: 0.85rem;
  border-top: 1px solid rgba(226, 232, 240, 0.1);
}}
.ada-sidebar-label {{
  color: #94A3B8;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  margin-bottom: 0.4rem;
}}
.ada-dataset-name {{
  color: #F8FAFC;
  font-size: 0.87rem;
  font-weight: 600;
  overflow-wrap: anywhere;
  line-height: 1.3;
}}
.ada-dataset-meta {{
  color: #94A3B8;
  font-size: 0.76rem;
  margin-top: 0.2rem;
}}
.ada-sidebar-empty {{
  color: #94A3B8;
  font-size: 0.8rem;
  line-height: 1.4;
}}
[data-testid="stSidebar"] button {{
  width: 100%;
  border: 1px solid rgba(226, 232, 240, 0.16) !important;
  border-radius: 10px !important;
  background: rgba(30, 41, 59, 0.6) !important;
  color: #E2E8F0 !important;
  font-size: 0.82rem;
  padding: 0.4rem 0.7rem !important;
}}
[data-testid="stSidebar"] button:hover:not(:disabled) {{
  background: rgba(99, 102, 241, 0.2) !important;
  border-color: rgba(99, 102, 241, 0.5) !important;
}}
[data-testid="stSidebar"] button:disabled {{
  opacity: 0.78;
  color: #94A3B8 !important;
  border-color: rgba(148, 163, 184, 0.18) !important;
}}

/* Shared cards ------------------------------------------------------------ */
.ada-card-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.85rem;
}}
.ada-feature-card {{
  background: var(--ada-card);
  border: 1px solid var(--ada-border);
  border-radius: 14px;
  padding: 0.95rem 1rem;
  box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
  min-width: 0;
}}
.ada-feature-icon {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 34px;
  height: 34px;
  border-radius: 10px;
  background: #EEF2FF;
  color: var(--ada-primary);
  margin-bottom: 0.6rem;
}}
.ada-feature-title {{
  color: var(--ada-text);
  font-size: 0.92rem;
  font-weight: 700;
  margin-bottom: 0.2rem;
}}
.ada-feature-text {{
  color: var(--ada-secondary);
  font-size: 0.8rem;
  line-height: 1.4;
}}

.ada-upload-icon {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  border-radius: 11px;
  background: #EEF2FF;
  color: var(--ada-primary);
  margin-bottom: 0.4rem;
}}
[data-testid="stFileUploaderDropzone"] {{
  border: 1.5px dashed var(--ada-border) !important;
  border-radius: 12px !important;
  background: var(--ada-card) !important;
  padding: 0.65rem !important;
}}
[data-testid="stFileUploaderDropzone"]:hover {{
  border-color: var(--ada-primary) !important;
  background: #F5F6FF !important;
}}

/* Overview ---------------------------------------------------------------- */
.ada-identity {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.25rem 0.85rem;
  margin-top: 0.25rem;
  color: var(--ada-secondary);
  font-size: 0.86rem;
}}
.ada-identity strong {{
  color: var(--ada-text);
  font-weight: 600;
  max-width: 100%;
  overflow-wrap: anywhere;
}}
.ada-identity .ada-dot {{
  color: var(--ada-border);
}}

.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.85rem;
  margin: 0.35rem 0 1rem;
}}
.kpi-grid--two {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
.kpi-grid--three {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
.kpi-card {{
  background: var(--ada-card);
  border: 1px solid var(--ada-border);
  border-radius: 16px;
  padding: 1rem 1.1rem;
  box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
  min-width: 0;
}}
.kpi-top {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem;
}}
.kpi-icon {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 34px;
  height: 34px;
  border-radius: 10px;
  flex: 0 0 auto;
}}
.kpi-icon--rows {{ background: #EEF2FF; color: var(--ada-primary); }}
.kpi-icon--columns {{ background: #ECFDF5; color: var(--ada-positive); }}
.kpi-icon--missing {{ background: #FFFBEB; color: var(--ada-warning); }}
.kpi-icon--duplicates {{ background: #FEF2F2; color: var(--ada-error); }}
.kpi-label {{
  color: var(--ada-secondary);
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  text-align: right;
  line-height: 1.25;
}}
.kpi-value {{
  color: var(--ada-text);
  font-size: clamp(1.45rem, 2.1vw, 1.9rem);
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.1;
  margin: 0.7rem 0 0.15rem;
  white-space: nowrap;
}}
.kpi-note {{
  color: var(--ada-secondary);
  font-size: 0.8rem;
  line-height: 1.35;
}}

.ada-chart-card {{
  min-height: 330px;
}}
.ada-chart-title {{
  color: var(--ada-text);
  font-size: 0.98rem;
  font-weight: 700;
  margin-bottom: 0.15rem;
}}
.ada-chart-caption {{
  color: var(--ada-secondary);
  font-size: 0.78rem;
  margin-bottom: 0.35rem;
}}

@media (max-width: 1100px) {{
  .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .kpi-grid--three {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .ada-card-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
@media (max-width: 640px) {{
  .block-container {{ padding: 1.1rem 1rem 2rem; }}
  .kpi-grid, .kpi-grid--three, .ada-card-grid {{ grid-template-columns: 1fr; }}
  .kpi-label {{ text-align: left; }}
  .kpi-value {{ white-space: normal; }}
}}
</style>
""".strip()


def escape_text(value: Any) -> str:
    """Escape dynamic text before placing it in static HTML."""
    return html.escape(str(value), quote=True)


def icon(name: str, *, size: int = 18, color: str | None = None) -> str:
    """Return a small inline SVG icon from the fixed local icon set."""
    path = _ICON_PATHS.get(name, _ICON_PATHS["rows"])
    style = f'width:{size}px;height:{size}px;'
    if color:
        style += f'color:{color};'
    return (
        f'<svg {style} viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true">{path}</svg>'
    )


def inject_styles() -> None:
    """Inject the centralized static stylesheet."""
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
