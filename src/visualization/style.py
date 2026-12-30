"""Shared visual styling for Plotly charts in the visualization engine.

The palette and layout primitives here are intentionally framework-agnostic.
Streamlit may consume the resulting figures, but this module never imports or
depends on Streamlit.

Design goals:
- Transparent chart and paper backgrounds.
- Clean typography and consistent margins.
- Readable axes and professional hover labels.
- No unnecessary borders or decorations.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from src.visualization.spec import NumericFormat

PALETTE = {
    "indigo": "#6366F1",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "sky": "#0EA5E9",
    "violet": "#8B5CF6",
    "rose": "#F43F5E",
    "teal": "#14B8A6",
    "text": "#0F172A",
    "muted": "#64748B",
    "grid": "#E2E8F0",
}

CATEGORY_PALETTE = (
    PALETTE["indigo"],
    PALETTE["emerald"],
    PALETTE["amber"],
    PALETTE["sky"],
    PALETTE["violet"],
    PALETTE["rose"],
    PALETTE["teal"],
)

DIVERGING_COLORSCALE = (
    (0.0, PALETTE["rose"]),
    (0.5, PALETTE["muted"]),
    (1.0, PALETTE["indigo"]),
)

FONT_FAMILY = (
    "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, "
    "Helvetica Neue, Arial, sans-serif"
)
TRANSPARENT = "rgba(0, 0, 0, 0)"
MISSING_LABEL = "(missing)"

CHART_HEIGHT = 520
MARGIN = {"l": 76, "r": 28, "t": 86, "b": 72}


def is_missing(value: Any) -> bool:
    """Return True for None, NaN, NaT, and similar missing scalars."""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def display_label(value: Any, *, missing_label: str = MISSING_LABEL) -> str:
    """Return a human-readable label without changing the underlying value."""
    if is_missing(value):
        return missing_label
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


def json_safe(value: Any) -> Any:
    """Convert common pandas/numpy scalars into JSON-serializable values."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if is_missing(value):
        return None
    return value


DEFAULT_NUMERIC_PRECISION = 2
DEFAULT_FORMAT_PRECISION = {
    "integer": 0,
    "decimal": 2,
    "currency": 2,
    "percentage": 2,
    "percentage_points": 2,
}

_PERCENT_TOKENS = frozenset({"pct", "percent", "percentage"})
_ACRONYM_TOKENS = frozenset({"id", "sku", "usd", "eur", "gbp", "sql", "csv"})


def humanize_identifier(name: str) -> str:
    """Return a readable label from a technical column identifier.

    Display-only: underlying DataFrame column names, SQL aliases and chart
    specifications are never modified. Common percentage suffixes become
    ``(%)``; no currency or business meaning is ever inferred.
    """
    text = name.strip()
    if not text:
        return name
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    tokens = [token for token in re.split(r"[\s_\-]+", text) if token]
    if not tokens:
        return name
    words: list[str] = []
    for token in tokens:
        lowered = token.lower()
        if lowered in _PERCENT_TOKENS:
            words.append("(%)")
        elif lowered in _ACRONYM_TOKENS:
            words.append(lowered.upper())
        elif lowered == "(%)":
            words.append("(%)")
        else:
            words.append(token[:1].upper() + token[1:])
    return " ".join(words)


def format_number(value: Any) -> str:
    """Format a number for display only with compact two-decimal precision."""
    if is_missing(value):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return ""
    if number == 0:
        return "0"
    if 0 < abs(number) < 1e-6:
        return f"{number:.6g}"
    return f"{number:,.{DEFAULT_NUMERIC_PRECISION}f}".rstrip("0").rstrip(".")


def format_value(value: Any, numeric_format: NumericFormat | None = None) -> str:
    """Format a numeric value for display only.

    ``None``/non-numeric values return an empty string. ``percentage`` treats
    the input as a fraction (``0.10`` -> ``10.00%``), while
    ``percentage_points`` formats already-scaled values (``34.2724`` ->
    ``34.27%``). Values are never rescaled or changed in the figure. Currency
    symbols are explicit; no symbol is inferred from column names.
    """
    if is_missing(value):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return ""

    if numeric_format is None or numeric_format.kind == "auto":
        return format_number(value)

    kind = numeric_format.kind
    precision = numeric_format.precision
    if precision is None:
        precision = DEFAULT_FORMAT_PRECISION[kind]

    if kind == "percentage":
        return f"{number:,.{precision}%}"
    if kind == "percentage_points":
        return f"{number:,.{precision}f}%"
    if kind == "integer":
        return f"{number:,.0f}"

    text = f"{abs(number):,.{precision}f}"
    if kind == "currency":
        symbol = numeric_format.currency_symbol
        sign = "-" if number < 0 else ""
        return f"{sign}{symbol}{text}"
    return f"{'-' if number < 0 else ''}{text}"


def tick_format(
    numeric_format: NumericFormat | None,
) -> dict[str, str | None]:
    """Return Plotly tick settings for a numeric format (display only)."""
    if numeric_format is None or numeric_format.kind == "auto":
        return {"tickformat": None, "tickprefix": None, "ticksuffix": None}

    kind = numeric_format.kind
    precision = numeric_format.precision
    if precision is None:
        precision = DEFAULT_FORMAT_PRECISION[kind]

    if kind == "percentage":
        # D3/Plotly % multiplies by 100 for fraction inputs (0.10 -> 10%).
        return {"tickformat": f",.{precision}%", "tickprefix": None, "ticksuffix": None}
    if kind == "percentage_points":
        # Values are already percentage points; do NOT multiply by 100.
        return {"tickformat": f",.{precision}f", "tickprefix": None, "ticksuffix": "%"}
    if kind == "currency":
        return {
            "tickformat": f",.{precision}f",
            "tickprefix": numeric_format.currency_symbol or None,
            "ticksuffix": None,
        }
    return {"tickformat": f",.{precision}f", "tickprefix": None, "ticksuffix": None}


def unique_missing_label(values: Iterable[Any]) -> str:
    """Choose a missing label that cannot collide with a literal data value."""
    labels = {str(value) for value in values if not is_missing(value)}
    candidate = MISSING_LABEL
    suffix = 2
    while candidate in labels:
        candidate = f"{MISSING_LABEL} {suffix}"
        suffix += 1
    return candidate


def rgba(hex_color: str, alpha: float) -> str:
    """Return an rgba color string from a #RRGGBB value."""
    value = hex_color.lstrip("#")
    red = int(value[0:2], 16)
    green = int(value[2:4], 16)
    blue = int(value[4:6], 16)
    return f"rgba({red}, {green}, {blue}, {alpha})"


def category_colors(categories: Iterable[Any]) -> dict[str, str]:
    """Assign stable palette colors to labels in first-appearance order."""
    labels: list[str] = []
    for category in categories:
        label = display_label(category)
        if label not in labels:
            labels.append(label)
    return {
        label: CATEGORY_PALETTE[index % len(CATEGORY_PALETTE)]
        for index, label in enumerate(labels)
    }


def axis_layout(
    title_text: str | None,
    *,
    axis_type: str | None = None,
    tickformat: str | None = None,
    category_order: list[str] | None = None,
    category_array: list[str] | None = None,
    scaleanchor: str | None = None,
    autorange: str | None = None,
    tickangle: int | None = None,
    tickprefix: str | None = None,
    ticksuffix: str | None = None,
) -> dict[str, Any]:
    """Return a clean, readable axis configuration."""
    axis: dict[str, Any] = {
        "title": {
            "text": title_text or "",
            "font": {"color": PALETTE["muted"], "size": 13},
            "standoff": 12,
        },
        "showgrid": True,
        "gridcolor": PALETTE["grid"],
        "gridwidth": 1,
        "zeroline": False,
        "showline": False,
        "ticks": "",
        "tickfont": {"color": PALETTE["text"], "size": 12},
        "automargin": True,
    }
    if axis_type is not None:
        axis["type"] = axis_type
    if tickformat is not None:
        axis["tickformat"] = tickformat
    if category_order is not None:
        axis["categoryorder"] = category_order
    if category_array is not None:
        axis["categoryarray"] = category_array
    if scaleanchor is not None:
        axis["scaleanchor"] = scaleanchor
    if autorange is not None:
        axis["autorange"] = autorange
    if tickangle is not None:
        axis["tickangle"] = tickangle
    if tickprefix is not None:
        axis["tickprefix"] = tickprefix
    if ticksuffix is not None:
        axis["ticksuffix"] = ticksuffix
    return axis


def base_layout(
    title: str,
    *,
    x_title: str | None = None,
    y_title: str | None = None,
    showlegend: bool = False,
    legend_title: str | None = None,
    barmode: str | None = None,
    hovermode: str = "closest",
    height: int = CHART_HEIGHT,
) -> dict[str, Any]:
    """Return the shared modern analytics layout."""
    layout: dict[str, Any] = {
        "title": {
            "text": title,
            "font": {"color": PALETTE["text"], "size": 20, "family": FONT_FAMILY},
            "x": 0.0,
            "xanchor": "left",
            "y": 0.96,
            "yanchor": "top",
        },
        "font": {"family": FONT_FAMILY, "color": PALETTE["text"], "size": 12},
        "paper_bgcolor": TRANSPARENT,
        "plot_bgcolor": TRANSPARENT,
        "margin": dict(MARGIN),
        "height": height,
        "autosize": True,
        "hovermode": hovermode,
        "hoverlabel": {
            "bgcolor": PALETTE["text"],
            "bordercolor": PALETTE["text"],
            "font": {"color": "#F8FAFC", "family": FONT_FAMILY, "size": 12},
        },
        "legend": {
            "orientation": "h",
            "x": 0.0,
            "y": -0.16,
            "xanchor": "left",
            "yanchor": "top",
            "bgcolor": TRANSPARENT,
            "bordercolor": TRANSPARENT,
            "font": {"color": PALETTE["muted"], "size": 12},
            "title": {"text": legend_title or "", "font": {"color": PALETTE["muted"]}},
        },
        "showlegend": showlegend,
        "xaxis": axis_layout(x_title),
        "yaxis": axis_layout(y_title),
    }
    if barmode is not None:
        layout["barmode"] = barmode
    return layout


def attach_meta(fig: Any, **values: Any) -> None:
    """Attach JSON-safe metadata to a figure for future UI/data-preview use."""
    existing = dict(fig.layout.meta or {})
    existing.update(values)
    fig.update_layout(meta=json_safe(existing))
