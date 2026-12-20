"""Reusable UI helpers for the Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
    pandas_dtype,
)

from src.ui.theme import PALETTE, escape_text, icon

SUCCESS_COLOR = PALETTE["positive"]
WARNING_COLOR = PALETTE["warning"]
PRIMARY_COLOR = PALETTE["primary"]
TEXT_COLOR = PALETTE["text"]

TYPE_ORDER = ["Numeric", "Text", "Boolean", "Datetime", "Other"]
TYPE_COLORS = {
    "Numeric": PALETTE["primary"],
    "Text": PALETTE["positive"],
    "Boolean": PALETTE["warning"],
    "Datetime": PALETTE["secondary_text"],
    "Other": PALETTE["border"],
}
MISSING_CHART_LIMIT = 15
EM_DASH = "—"

NUMERIC_STATISTIC_COLUMNS = [
    "column",
    "count",
    "mean",
    "std",
    "min",
    "25%",
    "50%",
    "75%",
    "max",
]
CATEGORICAL_STATISTIC_COLUMNS = ["column", "count", "unique", "top", "freq"]
DATETIME_STATISTIC_COLUMNS = ["column", "count", "unique", "top", "freq", "min", "max"]


def format_integer(value: int | float) -> str:
    """Format an integer-like value for KPI display."""
    return f"{int(value):,}"


def format_percent(value: float) -> str:
    """Legacy one-decimal percentage formatter kept for compatibility."""
    return f"{value:.1f}%"


def format_percentage_2dp(value: float) -> str:
    """Format a percentage value with two decimal places."""
    return f"{float(value):.2f}%"


def format_memory_usage(num_bytes: int) -> str:
    """Format bytes into a readable unit."""
    units = ["B", "KB", "MB", "GB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{num_bytes} B"


def calculate_missing_cells(metadata: dict[str, Any]) -> int:
    """Return the total number of missing cells from metadata."""
    missing_values = metadata.get("missing_values", {})
    if not isinstance(missing_values, dict):
        return 0
    return int(sum(int(value) for value in missing_values.values()))


def calculate_missing_percentage(metadata: dict[str, Any]) -> float:
    """Calculate missing percentage across all dataset cells."""
    rows = int(metadata.get("rows", 0))
    columns = int(metadata.get("columns", 0))
    total_cells = rows * columns
    if total_cells == 0:
        return 0.0
    return (calculate_missing_cells(metadata) / total_cells) * 100


def calculate_duplicate_percentage(metadata: dict[str, Any]) -> float:
    """Calculate duplicate row percentage."""
    rows = int(metadata.get("rows", 0))
    if rows == 0:
        return 0.0
    duplicate_rows = int(metadata.get("duplicate_rows", 0))
    return (duplicate_rows / rows) * 100


def build_kpi_metrics(metadata: dict[str, Any]) -> list[dict[str, str]]:
    """Build KPI card values from dataset metadata."""
    missing_percentage = calculate_missing_percentage(metadata)
    missing_cells = calculate_missing_cells(metadata)
    duplicate_rows = int(metadata.get("duplicate_rows", 0))
    duplicate_percentage = calculate_duplicate_percentage(metadata)

    missing_delta = "No missing values" if missing_cells == 0 else f"{format_integer(missing_cells)} missing cells"
    duplicate_delta = "No duplicate rows" if duplicate_rows == 0 else f"{format_percent(duplicate_percentage)} of rows"

    return [
        {
            "label": "Total Rows",
            "value": format_integer(metadata.get("rows", 0)),
            "delta": "Loaded records",
            "delta_color": "normal",
        },
        {
            "label": "Total Columns",
            "value": format_integer(metadata.get("columns", 0)),
            "delta": "Available fields",
            "delta_color": "normal",
        },
        {
            "label": "Missing Values (%)",
            "value": format_percent(missing_percentage),
            "delta": missing_delta,
            "delta_color": "normal" if missing_cells == 0 else "inverse",
        },
        {
            "label": "Duplicate Rows",
            "value": format_integer(duplicate_rows),
            "delta": duplicate_delta,
            "delta_color": "normal" if duplicate_rows == 0 else "inverse",
        },
    ]


def build_kpi_card_view_models(metadata: dict[str, Any]) -> list[dict[str, str]]:
    """Build dynamic values and copy for the redesigned KPI cards."""
    rows = int(metadata.get("rows", 0))
    columns = int(metadata.get("columns", 0))
    missing_cells = calculate_missing_cells(metadata)
    duplicate_rows = int(metadata.get("duplicate_rows", 0))

    missing_note = "No missing cells" if missing_cells == 0 else f"{format_integer(missing_cells)} missing cells"
    duplicate_note = (
        "No duplicate rows"
        if duplicate_rows == 0
        else f"{format_percentage_2dp(calculate_duplicate_percentage(metadata))} of all rows"
    )

    return [
        {
            "label": "Total Rows",
            "value": format_integer(rows),
            "note": "Records in the active dataset",
            "icon": "rows",
            "tone": "rows",
        },
        {
            "label": "Total Columns",
            "value": format_integer(columns),
            "note": "Available fields for analysis",
            "icon": "columns",
            "tone": "columns",
        },
        {
            "label": "Missing Values",
            "value": format_percentage_2dp(calculate_missing_percentage(metadata)),
            "note": missing_note,
            "icon": "missing",
            "tone": "missing",
        },
        {
            "label": "Duplicate Rows",
            "value": format_integer(duplicate_rows),
            "note": duplicate_note,
            "icon": "duplicate",
            "tone": "duplicates",
        },
    ]


def _render_kpi_card_html(cards: list[dict[str, str]]) -> str:
    """Build the shared static HTML for KPI cards."""
    rendered: list[str] = []
    for metric in cards:
        rendered.append(
            '<article class="kpi-card">'
            '<div class="kpi-top">'
            f'<span class="kpi-icon kpi-icon--{escape_text(metric["tone"])}">'
            f'{icon(metric["icon"], size=18)}</span>'
            f'<span class="kpi-label">{escape_text(metric["label"])}</span>'
            "</div>"
            f'<div class="kpi-value">{escape_text(metric["value"])}</div>'
            f'<div class="kpi-note">{escape_text(metric["note"])}</div>'
            "</article>"
        )
    return "".join(rendered)


def render_kpi_cards(metadata: dict[str, Any]) -> None:
    """Render four responsive, static KPI cards without delta indicators."""
    cards = _render_kpi_card_html(build_kpi_card_view_models(metadata))
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def build_quality_kpi_card_view_models(metadata: dict[str, Any]) -> list[dict[str, str]]:
    """Build the two Data Quality KPI cards from existing metadata."""
    missing_cells = calculate_missing_cells(metadata)
    duplicate_rows = int(metadata.get("duplicate_rows", 0))
    rows = int(metadata.get("rows", 0))
    total_cells = rows * int(metadata.get("columns", 0))

    missing_note = (
        "No missing cells"
        if missing_cells == 0
        else f"{format_percentage_2dp((missing_cells / total_cells) * 100) if total_cells else '0.00%'} of all cells"
    )
    duplicate_note = (
        "No duplicate rows"
        if duplicate_rows == 0
        else f"{format_percentage_2dp(calculate_duplicate_percentage(metadata))} of all rows"
    )

    return [
        {
            "label": "Missing cells",
            "value": format_integer(missing_cells),
            "note": missing_note,
            "icon": "missing",
            "tone": "missing",
        },
        {
            "label": "Duplicate rows",
            "value": format_integer(duplicate_rows),
            "note": duplicate_note,
            "icon": "duplicate",
            "tone": "duplicates",
        },
    ]


def render_quality_kpi_cards(metadata: dict[str, Any]) -> None:
    """Render Data Quality KPIs with the same styling as the Overview."""
    cards = _render_kpi_card_html(build_quality_kpi_card_view_models(metadata))
    st.markdown(f'<div class="kpi-grid kpi-grid--two">{cards}</div>', unsafe_allow_html=True)


def render_dataset_summary(metadata: dict[str, Any], *, source: str | None) -> None:
    """Render dataset identity and size details."""
    with st.container(border=True):
        st.markdown("#### Dataset summary")
        st.markdown(f"**Dataset name:** {metadata.get('source_name') or 'Unknown dataset'}")
        st.markdown(f"**Source:** {source or 'Unknown'}")
        st.markdown(f"**Rows:** {format_integer(metadata.get('rows', 0))}")
        st.markdown(f"**Columns:** {format_integer(metadata.get('columns', 0))}")
        st.markdown(
            f"**Memory usage:** {format_memory_usage(int(metadata.get('memory_usage_bytes', 0)))}"
        )


def build_missing_values_table(metadata: dict[str, Any]) -> pd.DataFrame:
    """Create a per-column missing-values summary table."""
    missing_values = metadata.get("missing_values", {})
    dtypes = metadata.get("dtypes", {})
    rows = int(metadata.get("rows", 0))

    records: list[dict[str, Any]] = []
    if isinstance(missing_values, dict):
        for column_name, missing_count in missing_values.items():
            missing = int(missing_count)
            missing_percentage = (missing / rows * 100) if rows > 0 else 0.0
            records.append(
                {
                    "Column": str(column_name),
                    "Data type": str(dtypes.get(column_name, "unknown")),
                    "Missing values": missing,
                    "Missing (%)": round(missing_percentage, 2),
                    "Non-null values": max(rows - missing, 0),
                }
            )

    table = pd.DataFrame(records)
    if not table.empty:
        table = table.sort_values(
            by=["Missing values", "Column"], ascending=[False, True], ignore_index=True
        )
    return table


def build_column_overview_table(metadata: dict[str, Any]) -> pd.DataFrame:
    """Create a column overview table for the Dataset Explorer."""
    dtypes = metadata.get("dtypes", {})
    missing_values = metadata.get("missing_values", {})
    rows = int(metadata.get("rows", 0))
    records = []
    for column_name in metadata.get("column_names", []):
        missing = int(missing_values.get(column_name, 0))
        records.append(
            {
                "Column": str(column_name),
                "Data type": str(dtypes.get(column_name, "unknown")),
                "Missing values": missing,
                "Non-null values": max(rows - missing, 0),
            }
        )
    return pd.DataFrame(records)


def classify_dtype(dtype_value: Any) -> str:
    """Group a real pandas dtype string into a meaningful chart category."""
    text = str(dtype_value)
    try:
        dtype = pandas_dtype(text)
    except (TypeError, ValueError):
        return "Other"

    if is_bool_dtype(dtype):
        return "Boolean"
    if is_datetime64_any_dtype(dtype):
        return "Datetime"
    if is_numeric_dtype(dtype):
        return "Numeric"
    if is_object_dtype(dtype) or is_string_dtype(dtype):
        return "Text"
    return "Other"


def classify_statistics_dtype(dtype_value: Any) -> str:
    """Map a real pandas dtype to a descriptive-statistics group."""
    text = str(dtype_value)
    try:
        dtype = pandas_dtype(text)
    except (TypeError, ValueError):
        return "categorical"

    if is_datetime64_any_dtype(dtype):
        return "datetime"
    if is_bool_dtype(dtype):
        return "categorical"
    if is_numeric_dtype(dtype):
        return "numeric"
    if isinstance(dtype, pd.CategoricalDtype) or is_object_dtype(dtype) or is_string_dtype(dtype):
        return "categorical"
    return "categorical"


def build_column_type_distribution(dtypes: dict[str, Any]) -> pd.DataFrame:
    """Count actual pandas dtypes by grouped column type."""
    counts = {name: 0 for name in TYPE_ORDER}
    for value in dtypes.values():
        counts[classify_dtype(value)] += 1

    total = sum(counts.values())
    rows = [
        {
            "Type": name,
            "Columns": counts[name],
            "Share (%)": round((counts[name] / total) * 100, 2) if total else 0.0,
        }
        for name in TYPE_ORDER
        if counts[name] > 0
    ]
    return pd.DataFrame(rows, columns=["Type", "Columns", "Share (%)"])


def prepare_missing_values_chart_data(
    metadata: dict[str, Any], *, limit: int = MISSING_CHART_LIMIT
) -> pd.DataFrame:
    """Prepare columns with missing values, sorted by count and capped."""
    table = build_missing_values_table(metadata)
    columns = ["Column", "Missing values", "Missing (%)"]
    if table.empty:
        return pd.DataFrame(columns=columns)

    chart_data = table.loc[table["Missing values"] > 0, columns].copy()
    chart_data = chart_data.sort_values(
        by=["Missing values", "Column"], ascending=[False, True], ignore_index=True
    )
    return chart_data.head(max(int(limit), 0)).reset_index(drop=True)


def count_missing_value_columns(metadata: dict[str, Any]) -> int:
    """Return the number of columns that contain at least one missing value."""
    return int(sum(int(value) > 0 for value in metadata.get("missing_values", {}).values()))


def build_column_types_figure(distribution: pd.DataFrame) -> go.Figure:
    """Build the donut chart with a centered total and slice percentages."""
    total_columns = int(distribution["Columns"].sum())
    figure = px.pie(
        distribution,
        values="Columns",
        names="Type",
        hole=0.62,
        color="Type",
        color_discrete_map=TYPE_COLORS,
        custom_data=["Share (%)", "Columns"],
    )
    figure.update_traces(
        textinfo="percent",
        textposition="inside",
        insidetextorientation="radial",
        textfont=dict(color=PALETTE["card"], size=11),
        hovertemplate=(
            "<b>%{label}</b><br>Columns: %{customdata[1]}"
            "<br>Share: %{customdata[0]:.2f}%<extra></extra>"
        ),
        marker=dict(line=dict(color=PALETTE["card"], width=2)),
    )
    figure.add_annotation(
        x=0.5,
        y=0.5,
        text=f"{format_integer(total_columns)}<br><span style='font-size:11px'>Columns</span>",
        showarrow=False,
        align="center",
        font=dict(color=PALETTE["text"], size=21),
    )
    figure.update_layout(
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=PALETTE["secondary_text"], size=11),
        legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center", title=None),
    )
    return figure


def render_column_types_chart(dtypes: dict[str, Any]) -> None:
    """Render the donut chart of grouped pandas column types."""
    distribution = build_column_type_distribution(dtypes)
    if distribution.empty:
        st.info("No columns are available for the type distribution chart.")
        return

    st.plotly_chart(
        build_column_types_figure(distribution),
        width="stretch",
        config={"displayModeBar": False},
    )


def build_missing_values_figure(chart_data: pd.DataFrame) -> go.Figure:
    """Build the labeled missing-values count chart."""
    plot_data = chart_data.iloc[::-1]
    figure = px.bar(
        plot_data,
        x="Missing values",
        y="Column",
        orientation="h",
        color_discrete_sequence=[WARNING_COLOR],
        text="Missing values",
        custom_data=["Missing (%)"],
    )
    figure.update_traces(
        texttemplate="%{x:d}",
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "<b>%{y}</b><br>Missing values: %{x}<br>Missing: %{customdata[0]:.2f}%<extra></extra>"
        ),
        marker=dict(line=dict(color=PALETTE["card"], width=0.5)),
    )
    figure.update_layout(
        margin=dict(l=10, r=20, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=PALETTE["secondary_text"], size=11),
        yaxis_title="",
        xaxis_title="",
        showlegend=False,
    )
    figure.update_xaxes(showgrid=False, zeroline=False, rangemode="tozero")
    figure.update_yaxes(showgrid=False, automargin=True)
    return figure


def render_missing_values_chart(
    metadata: dict[str, Any], *, limit: int = MISSING_CHART_LIMIT
) -> None:
    """Render a horizontal bar chart of missing values using dataset metadata."""
    chart_data = prepare_missing_values_chart_data(metadata, limit=limit)
    if chart_data.empty:
        st.success("No missing values were detected in this dataset.")
        return

    total_columns = count_missing_value_columns(metadata)
    if total_columns > len(chart_data):
        st.caption(f"Showing the top {len(chart_data)} of {total_columns} columns with missing values.")

    st.plotly_chart(
        build_missing_values_figure(chart_data),
        width="stretch",
        config={"displayModeBar": False},
    )


def prepare_missing_percentage_chart_data(missing_table: pd.DataFrame) -> pd.DataFrame:
    """Prepare nonzero missing percentages, largest first."""
    columns = ["Column", "Missing values", "Missing (%)"]
    if missing_table.empty or not set(columns).issubset(missing_table.columns):
        return pd.DataFrame(columns=columns)

    chart_data = missing_table.loc[missing_table["Missing (%)"] > 0, columns].copy()
    return chart_data.sort_values(
        by=["Missing (%)", "Column"], ascending=[False, True], ignore_index=True
    )


def calculate_percentage_axis_max(max_percentage: float) -> float:
    """Return a dynamic zero-based axis cap with capped headroom."""
    value = max(float(max_percentage), 0.0)
    if value == 0:
        return 1.0
    return min(100.0, value + max(value * 0.25, 0.05))


def build_missing_percentage_figure(chart_data: pd.DataFrame) -> go.Figure:
    """Build the labeled, dynamically scaled missing-percentage chart."""
    axis_max = calculate_percentage_axis_max(float(chart_data["Missing (%)"].max()))
    plot_data = chart_data.iloc[::-1]
    figure = px.bar(
        plot_data,
        x="Missing (%)",
        y="Column",
        orientation="h",
        color_discrete_sequence=[PRIMARY_COLOR],
        text="Missing (%)",
        custom_data=["Missing values"],
    )
    figure.update_traces(
        texttemplate="%{x:.2f}%",
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "<b>%{y}</b><br>Missing values: %{customdata[0]}"
            "<br>Missing: %{x:.2f}%<extra></extra>"
        ),
        marker=dict(line=dict(color=PALETTE["card"], width=0.5)),
    )
    figure.update_layout(
        margin=dict(l=10, r=20, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_COLOR),
        yaxis_title="",
        xaxis_title="Missing (%)",
        showlegend=False,
    )
    figure.update_xaxes(
        range=[0, axis_max], ticksuffix="%", showgrid=False, zeroline=False
    )
    figure.update_yaxes(showgrid=False, automargin=True)
    return figure


def render_missing_percentage_chart(missing_table: pd.DataFrame) -> None:
    """Render the missing-percentage chart with dynamic scaling and labels."""
    chart_data = prepare_missing_percentage_chart_data(missing_table)
    if chart_data.empty:
        st.success("No missing values were detected in this dataset.")
        return

    st.plotly_chart(
        build_missing_percentage_figure(chart_data),
        width="stretch",
        config={"displayModeBar": False},
    )


def _has_statistic_value(value: Any) -> bool:
    """Return True when a statistic contains a usable value rather than null."""
    if value is None:
        return False
    try:
        return not bool(pd.isna(value))
    except (TypeError, ValueError):
        return True


def _infer_statistics_group(stats: dict[str, Any]) -> str:
    """Fallback grouping when dtype metadata is unavailable."""
    numeric_keys = set(NUMERIC_STATISTIC_COLUMNS) - {"column", "count"}
    categorical_keys = set(CATEGORICAL_STATISTIC_COLUMNS) - {"column", "count"}
    if any(_has_statistic_value(stats.get(key)) for key in numeric_keys):
        return "numeric"
    if any(_has_statistic_value(stats.get(key)) for key in categorical_keys):
        return "categorical"
    return "categorical"


def _statistics_row(
    column_name: str, stats: dict[str, Any], columns: list[str]
) -> dict[str, Any]:
    """Select the statistics relevant to one display table."""
    return {"column": column_name, **{key: stats.get(key) for key in columns if key != "column"}}


def split_statistics_by_dtype(
    statistics: dict[str, dict[str, Any]],
    dtypes: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split describe() output using real pandas dtypes from metadata.

    Returns numeric, categorical (text/categorical/boolean/other), and datetime
    tables. Dtype metadata is the source of truth; the value-based fallback only
    applies when metadata is not supplied.
    """
    groups: dict[str, list[dict[str, Any]]] = {
        "numeric": [],
        "categorical": [],
        "datetime": [],
    }
    columns_by_group = {
        "numeric": NUMERIC_STATISTIC_COLUMNS,
        "categorical": CATEGORICAL_STATISTIC_COLUMNS,
        "datetime": DATETIME_STATISTIC_COLUMNS,
    }
    dtype_map = dtypes if isinstance(dtypes, dict) else {}

    for column_name, stats in statistics.items():
        if not isinstance(stats, dict):
            continue
        dtype_value = dtype_map.get(str(column_name))
        group = (
            classify_statistics_dtype(dtype_value)
            if dtype_value is not None
            else _infer_statistics_group(stats)
        )
        groups[group].append(
            _statistics_row(str(column_name), stats, columns_by_group[group])
        )

    return (
        pd.DataFrame(groups["numeric"], columns=NUMERIC_STATISTIC_COLUMNS),
        pd.DataFrame(groups["categorical"], columns=CATEGORICAL_STATISTIC_COLUMNS),
        pd.DataFrame(groups["datetime"], columns=DATETIME_STATISTIC_COLUMNS),
    )


def format_statistics_table(table: pd.DataFrame) -> pd.DataFrame:
    """Return a display copy where unavailable statistics use an em dash."""
    return table.copy().fillna(EM_DASH)


def split_statistics(
    statistics: dict[str, dict[str, Any]],
    dtypes: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backward-compatible two-table split used by existing callers."""
    numeric_df, categorical_df, datetime_df = split_statistics_by_dtype(statistics, dtypes)
    if datetime_df.empty:
        return numeric_df, categorical_df

    combined_columns = CATEGORICAL_STATISTIC_COLUMNS + ["min", "max"]
    combined_df = pd.concat(
        [categorical_df.reindex(columns=combined_columns), datetime_df.reindex(columns=combined_columns)],
        ignore_index=True,
    )
    return numeric_df, combined_df
