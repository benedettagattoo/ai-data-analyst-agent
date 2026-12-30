"""Plotly chart generation for the visualization engine.

This module consumes the ``PreparedChartData`` produced by Phase 2. It does not
filter, aggregate, or mutate source data; those responsibilities stay in
``filters.py``, ``aggregations.py``, and ``prepare.py``.

The engine is independent of Streamlit. Callers may render the returned
``plotly.graph_objects.Figure`` in any context.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype
import plotly.graph_objects as go

from src.visualization.aggregations import VALUE_COLUMN
from src.visualization.prepare import PreparedChartData, prepare_chart_data
from src.visualization.spec import ChartSpec
from src.visualization.style import (
    DIVERGING_COLORSCALE,
    FONT_FAMILY,
    MISSING_LABEL,
    PALETTE,
    attach_meta,
    axis_layout,
    base_layout,
    category_colors,
    display_label,
    format_value,
    humanize_identifier,
    is_missing,
    json_safe,
    rgba,
    tick_format,
    unique_missing_label,
)

HIGH_CARDINALITY_LIMIT = 50
DEFAULT_HISTOGRAM_BINS = 20

ADDITIVE_AGGREGATIONS = ("sum", "count_rows", "count_non_null")

AGGREGATION_TITLES = {
    "sum": "Total",
    "mean": "Average",
    "median": "Median",
    "count_rows": "Row count",
    "count_non_null": "Non-null count",
    "min": "Minimum",
    "max": "Maximum",
    "nunique": "Distinct count",
    "none": "Value",
}

PERIOD_TICK_FORMATS = {
    "day": "%Y-%m-%d",
    "week": "%Y-%m-%d",
    "month": "%Y-%m",
    "year": "%Y",
}

PERIOD_FREQUENCIES = {
    "day": "D",
    "week": "7D",
    "month": "MS",
    "quarter": "QS",
    "year": "YS",
}

_NUMBER_HOVER = "%{y:.6~g}"


def build_chart(
    df: pd.DataFrame,
    spec: ChartSpec | dict[str, Any],
    *,
    dataset_metadata: dict[str, Any] | None = None,
) -> tuple[go.Figure, PreparedChartData]:
    """Prepare data once and build the requested Plotly figure.

    Args:
        df: Source DataFrame. It is not modified.
        spec: ``ChartSpec`` or JSON-compatible dictionary.
        dataset_metadata: Optional existing dataset metadata whose
            ``duplicate_rows`` value is reused instead of rescanning df.

    Returns:
        ``(figure, prepared)``.
    """
    # Keep the original two-argument call shape for backward compatibility with
    # callers that patch/wrap ``prepare_chart_data``.
    if dataset_metadata is None:
        prepared = prepare_chart_data(df, spec)
    else:
        prepared = prepare_chart_data(df, spec, dataset_metadata=dataset_metadata)
    return build_figure(prepared), prepared


def build_figure(prepared: PreparedChartData) -> go.Figure:
    """Build a Plotly figure from an existing ``PreparedChartData`` object."""
    data = _validated_data(prepared)
    spec = prepared.applied_spec
    if not isinstance(spec, ChartSpec):
        raise TypeError("prepared.applied_spec must be a ChartSpec.")

    builders = {
        "bar": _build_bar,
        "line": _build_line,
        "histogram": _build_histogram,
        "scatter": _build_scatter,
        "box": _build_box,
        "correlation_heatmap": _build_correlation,
        "donut": _build_donut,
    }
    try:
        builder = builders[spec.chart_type]
    except KeyError as exc:
        raise ValueError(f"Unsupported chart type: {spec.chart_type!r}.") from exc

    fig = builder(prepared)
    # Explicitly remove any inherited template decorations; all styling in this
    # module is applied directly for predictable offline rendering.
    fig.update_layout(template=None)
    return fig


def histogram_bins(prepared: PreparedChartData) -> pd.DataFrame:
    """Return deterministic histogram bin edges and frequencies.

    The returned DataFrame has columns ``bin_start``, ``bin_end``,
    ``frequency``, and ``bin_label``. Frequencies sum to the number of finite
    observations in ``prepared.data[spec.x]``.
    """
    data = _validated_data(prepared)
    spec = prepared.applied_spec
    x_column = spec.x
    if x_column is None:
        raise ValueError("Histogram preparation requires an 'x' column.")
    _require_columns(data, [x_column])

    columns = ["bin_start", "bin_end", "frequency", "bin_label"]
    values = pd.to_numeric(data[x_column], errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return pd.DataFrame(columns=columns)

    bins = spec.bins if spec.bins is not None else DEFAULT_HISTOGRAM_BINS
    counts, edges = np.histogram(values.to_numpy(dtype=float), bins=bins)

    records: list[dict[str, Any]] = []
    for index, count in enumerate(counts):
        start = float(edges[index])
        end = float(edges[index + 1])
        records.append(
            {
                "bin_start": start,
                "bin_end": end,
                "frequency": int(count),
                "bin_label": _bin_label(
                    start,
                    end,
                    last=index == len(counts) - 1,
                    numeric_format=spec.x_format,
                ),
            }
        )
    return pd.DataFrame(records, columns=columns)


# ---------------------------------------------------------------------------
# Validation and shared helpers
# ---------------------------------------------------------------------------


def _validated_data(prepared: PreparedChartData) -> pd.DataFrame:
    if not isinstance(prepared, PreparedChartData):
        raise TypeError(
            f"prepared must be a PreparedChartData, got {type(prepared).__name__}."
        )
    data = prepared.data
    if not isinstance(data, pd.DataFrame):
        raise TypeError("prepared.data must be a pandas DataFrame.")
    if data.empty:
        raise ValueError("Prepared chart data is empty; nothing to render.")
    return data


def _require_columns(data: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        if column not in data.columns:
            raise ValueError(f"Prepared data is missing required column '{column}'.")


def _native(value: Any) -> Any:
    """Return a JSON-friendly native value without converting timestamps.

    Decimal values are converted to float only for the Plotly payload; the
    prepared data and CSV exports keep the original Decimal objects. Very large
    integers may lose precision in Plotly's float64 JSON representation; this
    limitation is documented in the preparation report warnings.
    """
    if is_missing(value):
        return None
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _unique_pairs(
    series: pd.Series,
    *,
    missing_label: str = MISSING_LABEL,
) -> list[tuple[Any, str]]:
    """Return first-appearance ``(value, display_label)`` pairs."""
    pairs: list[tuple[Any, str]] = []
    seen: set[str] = set()
    for value in series.tolist():
        label = display_label(value, missing_label=missing_label)
        if label not in seen:
            seen.add(label)
            pairs.append((value, label))
    return pairs


def _labels(
    series: pd.Series,
    *,
    missing_label: str = MISSING_LABEL,
) -> list[str]:
    return [display_label(value, missing_label=missing_label) for value in series.tolist()]


def _display_name(name: str) -> str:
    """Human-readable label for a technical identifier (display only)."""
    return humanize_identifier(name)


def _metric_label(spec: ChartSpec) -> str:
    aggregation = spec.aggregation or "count_rows"
    if aggregation == "none":
        return _display_name(spec.y) if spec.y else "Value"
    title = AGGREGATION_TITLES.get(aggregation, aggregation.replace("_", " ").title())
    if aggregation == "count_rows":
        return "Rows"
    if spec.y:
        return f"{title} of {_display_name(spec.y)}"
    return title


def _title_metric(spec: ChartSpec) -> str:
    aggregation = spec.aggregation or "count_rows"
    if aggregation == "none":
        return _display_name(spec.y) if spec.y else "Value"
    title = AGGREGATION_TITLES.get(aggregation, aggregation.replace("_", " ").title())
    if aggregation == "count_rows":
        return title
    if spec.y:
        return f"{title} {_display_name(spec.y)}"
    return title


def _top_prefix(spec: ChartSpec) -> str:
    return f"Top {spec.top_n} " if spec.top_n is not None else ""


def _attach_common(
    fig: go.Figure,
    prepared: PreparedChartData,
    *,
    categories: list[str] | None = None,
    category_field: str | None = None,
    **extra: Any,
) -> None:
    warnings = list(prepared.report.warnings)
    if categories is not None and len(categories) > HIGH_CARDINALITY_LIMIT:
        field = category_field or "category"
        warnings.append(
            f"Categorical chart has {len(categories)} distinct '{field}' labels; "
            f"the comfortable limit is {HIGH_CARDINALITY_LIMIT}. Use top_n or filters "
            "to reduce categories. No categories were truncated."
        )

    spec = prepared.applied_spec
    formatting = {
        name: (
            getattr(spec, name).to_dict()
            if getattr(spec, name) is not None
            else None
        )
        for name in ("value_format", "x_format", "y_format")
    }
    attach_meta(
        fig,
        warnings=warnings,
        chart_type=spec.chart_type,
        formatting=formatting,
        rows_input=prepared.report.rows_input,
        rows_before_filters=prepared.report.rows_before_filters,
        rows_after_filters=prepared.report.rows_after_filters,
        rows_used=prepared.report.rows_used,
        rows_output=prepared.report.rows_output,
        rows_removed_by_filters=prepared.report.rows_removed_by_filters,
        rows_removed_by_filter_index=prepared.report.rows_removed_by_filter_index,
        categories_excluded=prepared.report.categories_excluded,
        missing_values_excluded=dict(prepared.report.missing_values_excluded),
        grouping_missing_policy=prepared.report.grouping_missing_policy,
        duplicates={
            "dataset_rows": prepared.report.dataset_duplicate_rows,
            "remaining_after_filters": prepared.report.remaining_duplicate_rows,
            "count_source": prepared.report.duplicate_count_source,
            "notice": prepared.report.duplicate_notice,
        },
        duplicate_notice=prepared.report.duplicate_notice,
        source_name=prepared.report.source_name,
        source_truncated=prepared.report.source_truncated,
        source_row_limit=prepared.report.source_row_limit,
        **extra,
    )


def _bin_label(
    start: float,
    end: float,
    *,
    last: bool,
    numeric_format: Any | None = None,
) -> str:
    closing = "]" if last else ")"
    return (
        f"[{format_value(start, numeric_format)}, "
        f"{format_value(end, numeric_format)}{closing}"
    )


def _parse_dates(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    tz = getattr(parsed.dt, "tz", None)
    if tz is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed


def _period_start(timestamp: pd.Timestamp, grain: str) -> pd.Timestamp:
    if grain == "day":
        return timestamp.normalize()
    if grain == "week":
        normalized = timestamp.normalize()
        return normalized - pd.DateOffset(days=int(normalized.weekday()))
    if grain == "month":
        return timestamp.to_period("M").start_time
    if grain == "quarter":
        return timestamp.to_period("Q").start_time
    return timestamp.to_period("Y").start_time


def _period_index(series: pd.Series, grain: str) -> pd.DatetimeIndex:
    parsed = _parse_dates(series).dropna()
    if parsed.empty:
        return pd.DatetimeIndex([])
    start = _period_start(parsed.min(), grain)
    end = _period_start(parsed.max(), grain)
    return pd.date_range(start=start, end=end, freq=PERIOD_FREQUENCIES[grain])


def _period_label(value: Any, grain: str) -> str:
    timestamp = pd.Timestamp(value)
    if grain == "month":
        return timestamp.strftime("%Y-%m")
    if grain == "quarter":
        return f"{timestamp.year}-Q{(timestamp.month - 1) // 3 + 1}"
    if grain == "year":
        return timestamp.strftime("%Y")
    return timestamp.strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Bar
# ---------------------------------------------------------------------------


def _build_bar(prepared: PreparedChartData) -> go.Figure:
    data = prepared.data.copy()
    spec = prepared.applied_spec
    x_column = spec.x
    if x_column is None:
        raise ValueError("Bar chart requires an 'x' column.")
    _require_columns(data, [x_column, VALUE_COLUMN])

    x_missing_label = unique_missing_label(data[x_column])
    x_labels = _labels(data[x_column], missing_label=x_missing_label)
    categories = list(dict.fromkeys(x_labels))
    category_palette = category_colors(categories)

    color_column = spec.color
    if color_column:
        _require_columns(data, [color_column])
        color_missing_label = unique_missing_label(data[color_column])
        color_labels = _labels(
            data[color_column], missing_label=color_missing_label
        )
        color_groups = list(dict.fromkeys(color_labels))
        color_palette = category_colors(color_groups)
    else:
        color_labels = [""] * len(data)
        color_groups = []
        color_palette = {}

    metric = _metric_label(spec)
    x_display = _display_name(x_column)
    color_display = _display_name(color_column) if color_column else None
    title = spec.title or f"{_top_prefix(spec)}{_title_metric(spec)} by {x_display}"
    if spec.title is None and color_column:
        title += f", split by {color_display}"

    show_text = len(categories) <= 18 and len(color_groups) <= 3
    traces: list[go.Bar] = []
    for group in color_groups or [""]:
        mask = pd.Series(color_labels, index=data.index).eq(group)
        subset = data.loc[mask]
        color = color_palette.get(group, PALETTE["indigo"])

        values = subset[VALUE_COLUMN].tolist()
        formatted_values = [format_value(value, spec.value_format) for value in values]
        subset_labels = _labels(subset[x_column], missing_label=x_missing_label)
        customdata = [
            [label, group, _native(value), formatted]
            for label, value, formatted in zip(
                subset_labels, values, formatted_values, strict=True
            )
        ]
        if color_column:
            hovertemplate = (
                "<b>%{customdata[0]}</b><br>"
                f"{color_display}: %{{customdata[1]}}<br>"
                f"{metric}: %{{customdata[3]}}<extra></extra>"
            )
            name = group
        else:
            hovertemplate = (
                "<b>%{customdata[0]}</b><br>"
                f"{metric}: %{{customdata[3]}}<extra></extra>"
            )
            name = metric

        trace_kwargs: dict[str, Any] = {}
        if show_text:
            trace_kwargs = {
                "text": formatted_values,
                "textposition": "outside",
                "textfont": {"color": PALETTE["muted"], "size": 11},
            }

        traces.append(
            go.Bar(
                x=subset_labels,
                y=[_native(value) for value in values],
                name=name,
                marker={"color": color, "line": {"width": 0}, "opacity": 0.92},
                customdata=customdata,
                hovertemplate=hovertemplate,
                **trace_kwargs,
            )
        )

    layout = base_layout(
        title,
        x_title=x_display,
        y_title=metric,
        showlegend=bool(color_column),
        legend_title=color_display,
        barmode="group",
    )
    layout["xaxis"] = axis_layout(
        x_display,
        axis_type="category",
        category_order="array",
        category_array=categories,
    )
    layout["yaxis"] = axis_layout(metric, **tick_format(spec.value_format))
    layout["yaxis"].update(
        {
            "zeroline": True,
            "zerolinecolor": PALETTE["grid"],
            "zerolinewidth": 1,
        }
    )

    fig = go.Figure(data=traces, layout=layout)
    _attach_common(
        fig,
        prepared,
        categories=categories,
        category_field=x_column,
        category_colors={label: category_palette[label] for label in categories},
    )
    return fig


# ---------------------------------------------------------------------------
# Line
# ---------------------------------------------------------------------------


def _build_line(prepared: PreparedChartData) -> go.Figure:
    data = prepared.data.copy()
    spec = prepared.applied_spec
    x_column = spec.x
    if x_column is None:
        raise ValueError("Line chart requires an 'x' column.")
    _require_columns(data, [x_column, VALUE_COLUMN])

    x_missing_label = unique_missing_label(data[x_column])
    color_column = spec.color
    if color_column:
        _require_columns(data, [color_column])
        color_missing_label = unique_missing_label(data[color_column])
        color_labels = _labels(data[color_column], missing_label=color_missing_label)
        color_pairs = _unique_pairs(data[color_column], missing_label=color_missing_label)
    else:
        color_missing_label = MISSING_LABEL
        color_labels = [""] * len(data)
        color_pairs = [(None, "")]

    color_palette = category_colors([label for _, label in color_pairs])
    metric = _metric_label(spec)
    x_display = _display_name(x_column)
    color_display = _display_name(color_column) if color_column else None
    grain = spec.time_grain
    if grain:
        grain_label = {
            "day": "daily",
            "week": "weekly",
            "month": "monthly",
            "quarter": "quarterly",
            "year": "yearly",
        }[grain]
        title = f"{_title_metric(spec)} over {x_display} ({grain_label})"
        period_index = _period_index(data[x_column], grain)
    else:
        title = f"{_title_metric(spec)} over {x_display}"
        period_index = None
    if spec.title is not None:
        title = spec.title

    traces: list[go.Scatter] = []
    for _, color_label in color_pairs:
        if color_column:
            subset = data.loc[
                pd.Series(color_labels, index=data.index).eq(color_label)
            ].copy()
        else:
            subset = data.copy()

        if period_index is not None:
            values = pd.Series(
                pd.to_numeric(subset[VALUE_COLUMN], errors="coerce").to_numpy(),
                index=_parse_dates(subset[x_column]),
            )
            values = values[~values.index.duplicated(keep="last")]
            aligned = values.reindex(period_index)
            x_values: list[Any] = list(period_index)
            y_values: list[Any] = [_native(value) for value in aligned]
            formatted_values = [
                format_value(value, spec.value_format) for value in aligned
            ]
            customdata = [
                [_period_label(value, grain), color_label, formatted]
                for value, formatted in zip(period_index, formatted_values, strict=True)
            ]
        else:
            raw_values = subset[VALUE_COLUMN].tolist()
            x_values = [_native(value) for value in subset[x_column]]
            y_values = [_native(value) for value in raw_values]
            subset_labels = _labels(subset[x_column], missing_label=x_missing_label)
            formatted_values = [
                format_value(value, spec.value_format) for value in raw_values
            ]
            customdata = [
                [label, color_label, formatted]
                for label, formatted in zip(subset_labels, formatted_values, strict=True)
            ]

        color = color_palette.get(color_label, PALETTE["indigo"])
        if color_column:
            hovertemplate = (
                "<b>%{customdata[0]}</b><br>"
                f"{color_display}: %{{customdata[1]}}<br>"
                f"{metric}: %{{customdata[2]}}<extra></extra>"
            )
            name = color_label
        else:
            hovertemplate = (
                f"<b>%{{customdata[0]}}</b><br>"
                f"{metric}: %{{customdata[2]}}<extra></extra>"
            )
            name = metric

        traces.append(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines+markers",
                name=name,
                connectgaps=False,
                line={"color": color, "width": 2.5, "shape": "linear"},
                marker={"color": color, "size": 6, "line": {"width": 0}},
                customdata=customdata,
                hovertemplate=hovertemplate,
            )
        )

    layout = base_layout(
        title,
        x_title=x_display,
        y_title=metric,
        showlegend=bool(color_column),
        legend_title=color_display,
        hovermode="x unified",
    )
    if grain is not None:
        xaxis = axis_layout(
            x_display,
            axis_type="date",
            tickformat=PERIOD_TICK_FORMATS.get(grain),
        )
        if grain == "quarter":
            xaxis["tickvals"] = list(period_index)
            xaxis["ticktext"] = [_period_label(value, grain) for value in period_index]
    elif is_datetime64_any_dtype(data[x_column].dtype):
        xaxis = axis_layout(x_display, axis_type="date")
    else:
        xaxis = axis_layout(x_display)
    layout["xaxis"] = xaxis
    layout["yaxis"] = axis_layout(metric, **tick_format(spec.value_format))

    fig = go.Figure(data=traces, layout=layout)
    _attach_common(
        fig,
        prepared,
        categories=[label for _, label in color_pairs] if color_column else None,
        category_field=color_column,
        period_boundaries={"start": _json_timestamp(period_index.min())}
        if period_index is not None and len(period_index)
        else None,
    )
    return fig


def _json_timestamp(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).isoformat()


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------


def _build_histogram(prepared: PreparedChartData) -> go.Figure:
    data = prepared.data.copy()
    spec = prepared.applied_spec
    x_column = spec.x
    if x_column is None:
        raise ValueError("Histogram chart requires an 'x' column.")
    _require_columns(data, [x_column])

    table = histogram_bins(prepared)
    if table.empty:
        raise ValueError("Histogram has no finite observations to plot.")

    records = json_safe(table.to_dict("records"))
    customdata = [
        [row["bin_start"], row["bin_end"], row["bin_label"]] for row in records
    ]
    hovertemplate = (
        "<b>%{customdata[2]}</b><br>Frequency: %{y}<extra></extra>"
    )

    trace = go.Bar(
        x=[row["bin_label"] for row in records],
        y=[row["frequency"] for row in records],
        customdata=customdata,
        hovertemplate=hovertemplate,
        marker={"color": PALETTE["indigo"], "line": {"width": 0}, "opacity": 0.9},
    )

    x_display = _display_name(x_column)
    title = spec.title or f"Distribution of {x_display}"
    layout = base_layout(
        title,
        x_title=x_display,
        y_title="Frequency",
    )
    layout["xaxis"] = axis_layout(x_display, axis_type="category")
    if len(records) > 12:
        layout["xaxis"]["tickangle"] = -35
    layout["yaxis"] = axis_layout("Frequency")
    layout["yaxis"].update(
        {
            "zeroline": True,
            "zerolinecolor": PALETTE["grid"],
            "zerolinewidth": 1,
        }
    )

    fig = go.Figure(data=[trace], layout=layout)
    _attach_common(fig, prepared, histogram_bins=records)
    return fig


# ---------------------------------------------------------------------------
# Scatter
# ---------------------------------------------------------------------------


def _build_scatter(prepared: PreparedChartData) -> go.Figure:
    data = prepared.data.copy()
    spec = prepared.applied_spec
    x_column = spec.x
    y_column = spec.y
    if x_column is None or y_column is None:
        raise ValueError("Scatter chart requires both 'x' and 'y' columns.")
    _require_columns(data, [x_column, y_column])

    color_column = spec.color
    if color_column:
        _require_columns(data, [color_column])
        color_missing_label = unique_missing_label(data[color_column])
        color_labels = _labels(data[color_column], missing_label=color_missing_label)
        color_pairs = _unique_pairs(data[color_column], missing_label=color_missing_label)
    else:
        color_missing_label = MISSING_LABEL
        color_labels = [""] * len(data)
        color_pairs = [(None, "")]

    color_palette = category_colors([label for _, label in color_pairs])
    x_display = _display_name(x_column)
    y_display = _display_name(y_column)
    color_display = _display_name(color_column) if color_column else None
    traces: list[go.Scattergl] = []
    for _, color_label in color_pairs:
        if color_column:
            subset = data.loc[
                pd.Series(color_labels, index=data.index).eq(color_label)
            ].copy()
        else:
            subset = data.copy()

        customdata = [
            [
                format_value(x_value, spec.x_format),
                format_value(y_value, spec.y_format),
                color_label,
            ]
            for x_value, y_value in zip(
                subset[x_column], subset[y_column], strict=True
            )
        ]
        color = color_palette.get(color_label, PALETTE["indigo"])
        if color_column:
            hovertemplate = (
                f"{x_display}: %{{customdata[0]}}<br>"
                f"{y_display}: %{{customdata[1]}}<br>"
                f"{color_display}: %{{customdata[2]}}<extra></extra>"
            )
            name = color_label
        else:
            hovertemplate = (
                f"{x_display}: %{{customdata[0]}}<br>"
                f"{y_display}: %{{customdata[1]}}<extra></extra>"
            )
            name = f"{y_display} vs {x_display}"

        traces.append(
            go.Scattergl(
                x=[_native(value) for value in subset[x_column]],
                y=[_native(value) for value in subset[y_column]],
                mode="markers",
                name=name,
                customdata=customdata,
                hovertemplate=hovertemplate,
                marker={
                    "color": color,
                    "size": 7,
                    "opacity": 0.72,
                    "line": {"width": 0},
                },
            )
        )

    title = f"{y_display} vs {x_display}"
    if color_column:
        title += f", colored by {color_display}"
    if spec.title is not None:
        title = spec.title
    layout = base_layout(
        title,
        x_title=x_display,
        y_title=y_display,
        showlegend=bool(color_column),
        legend_title=color_display,
    )
    layout["xaxis"].update(tick_format(spec.x_format))
    layout["yaxis"].update(tick_format(spec.y_format))
    fig = go.Figure(data=traces, layout=layout)
    _attach_common(
        fig,
        prepared,
        categories=[label for _, label in color_pairs] if color_column else None,
        category_field=color_column,
    )
    return fig


# ---------------------------------------------------------------------------
# Box
# ---------------------------------------------------------------------------


def _build_box(prepared: PreparedChartData) -> go.Figure:
    """Build a box plot using Plotly's linear quartile method.

    Plotly computes quartiles by linear interpolation (the common "type 7"
    method). This is set explicitly via ``quartilemethod='linear'`` so the
    rendered summary is stable and documented.
    """
    data = prepared.data.copy()
    spec = prepared.applied_spec
    y_column = spec.y
    if y_column is None:
        raise ValueError("Box chart requires a 'y' column.")
    _require_columns(data, [y_column])

    x_column = spec.x
    color_column = spec.color
    if x_column:
        _require_columns(data, [x_column])
    if color_column:
        _require_columns(data, [color_column])

    x_missing_label = unique_missing_label(data[x_column]) if x_column else MISSING_LABEL
    x_labels = (
        _labels(data[x_column], missing_label=x_missing_label)
        if x_column
        else [""] * len(data)
    )
    color_missing_label = (
        unique_missing_label(data[color_column]) if color_column else MISSING_LABEL
    )
    color_labels = (
        _labels(data[color_column], missing_label=color_missing_label)
        if color_column
        else [""] * len(data)
    )
    x_categories = list(dict.fromkeys(x_labels)) if x_column else []
    color_categories = list(dict.fromkeys(color_labels)) if color_column else []
    color_palette = category_colors(color_categories or x_categories)

    x_display = _display_name(x_column) if x_column else None
    y_display = _display_name(y_column)
    color_display = _display_name(color_column) if color_column else None
    title = f"Distribution of {y_display}"
    if x_column:
        title += f" by {x_display}"
    if color_column:
        title += f", split by {color_display}"
    if spec.title is not None:
        title = spec.title

    traces: list[go.Box] = []
    if x_column and color_column:
        for x_label in x_categories:
            for color_label in color_categories:
                mask = pd.Series(x_labels, index=data.index).eq(x_label) & pd.Series(
                    color_labels, index=data.index
                ).eq(color_label)
                subset = data.loc[mask]
                if subset.empty:
                    continue
                traces.append(
                    _box_trace(
                        subset,
                        y_column=y_column,
                        y_label=y_display,
                        x_value=x_label,
                        name=f"{x_label} / {color_label}",
                        color=color_palette[color_label],
                        legend_group=color_label,
                        numeric_format=spec.y_format,
                    )
                )
    elif x_column:
        for x_label in x_categories:
            subset = data.loc[pd.Series(x_labels, index=data.index).eq(x_label)]
            traces.append(
                _box_trace(
                    subset,
                    y_column=y_column,
                    y_label=y_display,
                    x_value=x_label,
                    name=x_label,
                    color=color_palette[x_label],
                    numeric_format=spec.y_format,
                )
            )
    elif color_column:
        for color_label in color_categories:
            subset = data.loc[
                pd.Series(color_labels, index=data.index).eq(color_label)
            ]
            traces.append(
                _box_trace(
                    subset,
                    y_column=y_column,
                    y_label=y_display,
                    x_value=None,
                    name=color_label,
                    color=color_palette[color_label],
                    legend_group=color_label,
                    numeric_format=spec.y_format,
                )
            )
    else:
        traces.append(
            _box_trace(
                data,
                y_column=y_column,
                y_label=y_display,
                x_value=None,
                name=y_display,
                color=PALETTE["indigo"],
                numeric_format=spec.y_format,
            )
        )

    layout = base_layout(
        title,
        x_title=x_display,
        y_title=y_display,
        showlegend=bool(color_column),
        legend_title=color_display,
    )
    layout["yaxis"].update(tick_format(spec.y_format))
    if x_column:
        layout["xaxis"] = axis_layout(
            x_display,
            axis_type="category",
            category_order="array",
            category_array=x_categories,
        )
    fig = go.Figure(data=traces, layout=layout)
    _attach_common(
        fig,
        prepared,
        categories=x_categories if x_column else None,
        category_field=x_column,
    )
    return fig


def _box_trace(
    data: pd.DataFrame,
    *,
    y_column: str,
    y_label: str,
    x_value: str | None,
    name: str,
    color: str,
    legend_group: str | None = None,
    numeric_format: Any | None = None,
) -> go.Box:
    x_values = [x_value] * len(data) if x_value is not None else None
    values = [_native(value) for value in data[y_column]]
    formatted = [format_value(value, numeric_format) for value in data[y_column]]
    if x_value is not None:
        hovertemplate = (
            f"<b>%{{x}}</b><br>{y_label}: %{{customdata}}<extra></extra>"
        )
    else:
        hovertemplate = f"<b>{name}</b><br>{y_label}: %{{customdata}}<extra></extra>"
    return go.Box(
        x=x_values,
        y=values,
        customdata=formatted,
        name=name,
        legendgroup=legend_group,
        boxpoints="outliers",
        quartilemethod="linear",
        line={"color": color, "width": 1.5},
        fillcolor=rgba(color, 0.18),
        marker={"color": color, "size": 5, "opacity": 0.8},
        hovertemplate=hovertemplate,
    )


# ---------------------------------------------------------------------------
# Correlation heatmap
# ---------------------------------------------------------------------------


def _build_correlation(prepared: PreparedChartData) -> go.Figure:
    data = prepared.data.copy()
    spec = prepared.applied_spec
    columns = list(spec.columns)
    if len(columns) < 2:
        raise ValueError("Correlation heatmap requires at least two columns.")
    if not data.columns.empty:
        key_column = data.columns[0]
        _require_columns(data, [key_column])
        matrix = data.set_index(key_column).reindex(index=columns, columns=columns)
    else:  # pragma: no cover - validated above.
        raise ValueError("Correlation heatmap prepared data has no columns.")

    display_columns = [_display_name(column) for column in columns]
    z: list[list[float | None]] = []
    text: list[list[str]] = []
    customdata: list[list[list[str]]] = []
    for row_name, row_display in zip(columns, display_columns, strict=True):
        z_row: list[float | None] = []
        text_row: list[str] = []
        custom_row: list[list[str]] = []
        for column_name, column_display in zip(
            columns, display_columns, strict=True
        ):
            value = matrix.at[row_name, column_name]
            missing = is_missing(value)
            number = None if missing else float(value)
            display = "" if missing else f"{number:.2f}"
            z_row.append(number)
            text_row.append(display)
            custom_row.append(
                [row_display, column_display, "undefined" if missing else display]
            )
        z.append(z_row)
        text.append(text_row)
        customdata.append(custom_row)

    trace = go.Heatmap(
        z=z,
        x=display_columns,
        y=display_columns,
        colorscale=list(DIVERGING_COLORSCALE),
        zmin=-1.0,
        zmax=1.0,
        zmid=0.0,
        hoverongaps=True,
        customdata=customdata,
        text=text,
        texttemplate="%{text}",
        textfont={"color": "#F8FAFC", "size": 12},
        hovertemplate=(
            "<b>%{customdata[0]}</b> vs <b>%{customdata[1]}</b><br>"
            "Pearson r: %{customdata[2]}<extra></extra>"
        ),
        colorbar={
            "title": {"text": "Pearson r", "font": {"color": PALETTE["muted"]}},
            "tickfont": {"color": PALETTE["muted"], "size": 11},
            "outlinecolor": "rgba(0, 0, 0, 0)",
        },
    )

    layout = base_layout(spec.title or "Pearson correlation matrix", height=560)
    layout["xaxis"] = axis_layout(None, axis_type="category", tickangle=-30)
    layout["yaxis"] = axis_layout(
        None,
        axis_type="category",
        scaleanchor="x",
        autorange="reversed",
    )
    fig = go.Figure(data=[trace], layout=layout)
    _attach_common(fig, prepared)
    return fig


# ---------------------------------------------------------------------------
# Donut
# ---------------------------------------------------------------------------


def _build_donut(prepared: PreparedChartData) -> go.Figure:
    data = prepared.data.copy()
    spec = prepared.applied_spec
    x_column = spec.x
    if x_column is None:
        raise ValueError("Donut chart requires an 'x' column.")
    _require_columns(data, [x_column, VALUE_COLUMN])

    missing_label = unique_missing_label(data[x_column])
    labels = _labels(data[x_column], missing_label=missing_label)
    if len(set(labels)) != len(labels):
        raise ValueError(
            "Donut chart requires one aggregated value per category label. "
            "Color grouping is not supported for donut charts; use a bar chart "
            "instead of silently combining rows."
        )

    values = pd.to_numeric(data[VALUE_COLUMN], errors="coerce")
    if values.isna().any():
        raise ValueError("Donut chart cannot display missing slice values.")
    negative_count = int((values < 0).sum())
    if negative_count:
        raise ValueError(
            f"Donut chart cannot display {negative_count} negative slice value(s)."
        )
    total = float(values.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Donut chart has a zero or undefined slice total.")

    color_palette = category_colors(labels)
    metric = _title_metric(spec)
    title = spec.title or f"{_top_prefix(spec)}{metric} share by {_display_name(x_column)}"
    formatted_values = [format_value(value, spec.value_format) for value in values]

    trace = go.Pie(
        labels=labels,
        values=[_native(value) for value in values],
        hole=0.62,
        sort=False,
        textinfo="label+percent",
        customdata=[
            [label, _native(value), formatted]
            for label, value, formatted in zip(
                labels, values, formatted_values, strict=True
            )
        ],
        hovertemplate=(
            "<b>%{label}</b><br>"
            f"{metric}: %{{customdata[2]}}<br>"
            "Share: %{percent:.1%}<extra></extra>"
        ),
        marker={
            "colors": [color_palette[label] for label in labels],
            "line": {"color": "rgba(0, 0, 0, 0)", "width": 0},
        },
        textfont={"color": "#F8FAFC", "size": 12},
    )

    layout = base_layout(title, showlegend=False)
    layout["uniformtext"] = {"mode": "hide", "minsize": 10}
    fig = go.Figure(data=[trace], layout=layout)

    additive = (spec.aggregation or "count_rows") in ADDITIVE_AGGREGATIONS
    if additive:
        fig.add_annotation(
            x=0.5,
            y=0.53,
            xref="paper",
            yref="paper",
            text=(
                f"<b>{format_value(total, spec.value_format)}</b><br>"
                "<span style='font-size:11px;color:#64748B'>Displayed total</span>"
            ),
            showarrow=False,
            font={"color": PALETTE["text"], "size": 18, "family": FONT_FAMILY},
            align="center",
        )
    else:
        fig.add_annotation(
            x=0.5,
            y=0.53,
            xref="paper",
            yref="paper",
            text=(
                "<span style='font-size:11px;color:#64748B'>"
                "Percentages of displayed slices"
                "</span>"
            ),
            showarrow=False,
            font={"color": PALETTE["muted"], "size": 12},
            align="center",
        )

    annotations = []
    if spec.color:
        annotations.append(
            f"'{spec.color}' does not define donut slices; '{x_column}' defines them."
        )
    if spec.top_n is not None:
        annotations.append(
            "Percentages refer to displayed categories only; Top N was applied."
        )
    if not additive:
        annotations.append(
            "The selected metric is non-additive; no overall business total is shown."
        )

    _attach_common(
        fig,
        prepared,
        categories=labels,
        category_field=x_column,
        additive_metric=additive,
        displayed_total=total if additive else None,
        displayed_total_formatted=format_value(total, spec.value_format) if additive else None,
        annotation_notes=annotations,
    )
    for note in annotations:
        fig.add_annotation(
            x=0.0,
            y=-0.14,
            xref="paper",
            yref="paper",
            xanchor="left",
            text=note,
            showarrow=False,
            font={"color": PALETTE["muted"], "size": 11},
        )
    return fig
