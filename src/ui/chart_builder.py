"""Pure helpers for the Visualizations chart builder UI.

This module contains testable logic for chart configuration, column
compatibility, filter/spec construction, and export payloads. It intentionally
keeps Streamlit rendering concerns out of the data-shaping logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
    pandas_dtype,
)

from src.visualization import ChartSpec, FilterSpec, histogram_bins
from src.visualization.dtypes import is_decimal_series

CHART_TYPE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("bar", "Bar Chart"),
    ("line", "Line Chart"),
    ("histogram", "Histogram"),
    ("scatter", "Scatter Plot"),
    ("box", "Box Plot"),
    ("correlation_heatmap", "Correlation Heatmap"),
    ("donut", "Donut Chart"),
)

CHART_TYPE_LABELS = {value: label for value, label in CHART_TYPE_OPTIONS}
CHART_TYPE_VALUES = {label: value for value, label in CHART_TYPE_OPTIONS}

CHART_TYPE_DESCRIPTIONS: dict[str, str] = {
    "bar": "Compare aggregated values across categories. Best for rankings and grouped comparisons.",
    "line": "Show how a metric changes over an ordered or time axis. Best for trends.",
    "histogram": "Show the distribution of a numeric column using deterministic bins.",
    "scatter": "Explore the relationship between two numeric variables, with optional grouping.",
    "box": "Compare numeric distributions and outliers across groups.",
    "correlation_heatmap": "Inspect Pearson correlations across multiple numeric columns.",
    "donut": "Show how an aggregated total is split across categories. Best for a small number of parts.",
}

AGGREGATION_LABELS: dict[str, str] = {
    "sum": "Sum",
    "mean": "Mean",
    "median": "Median",
    "count_rows": "Count rows",
    "count_non_null": "Count non-null",
    "min": "Minimum",
    "max": "Maximum",
    "nunique": "Distinct count",
    "none": "None (raw values)",
}

SORT_LABELS: dict[str, str] = {
    "none": "No sorting",
    "x_asc": "X ascending",
    "x_desc": "X descending",
    "y_asc": "Value ascending",
    "y_desc": "Value descending",
}

TIME_GRAIN_LABELS: dict[str, str] = {
    "day": "Daily",
    "week": "Weekly",
    "month": "Monthly",
    "quarter": "Quarterly",
    "year": "Yearly",
}

FILTER_KIND_LABELS: dict[str, str] = {
    "category_include": "Category include",
    "category_exclude": "Category exclude",
    "number_range": "Numeric range",
    "date_range": "Date range",
    "missing": "Missing values",
}

NUMERIC_FORMAT_LABELS: dict[str, str] = {
    "auto": "Automatic",
    "integer": "Integer",
    "decimal": "Decimal",
    "percentage": "Percentage (0-1 fraction)",
    "percentage_points": "Percentage points (already ×100)",
    "currency": "Currency",
}

DATE_POLICY_LABELS: dict[str, str] = {
    "coerce_drop": "Drop invalid dates (report them)",
    "raise": "Show an error when dates are invalid",
}

IDENTIFIER_NAME_TOKENS = {"id", "uuid", "guid", "identifier"}


@dataclass(frozen=True, slots=True)
class ColumnGroups:
    """Column names grouped by broad UI compatibility."""

    numeric: list[str]
    categorical: list[str]
    datetime: list[str]
    all: list[str]


def _dtype_from_metadata(name: str, dtype_map: dict[str, Any]) -> Any:
    value = dtype_map.get(name)
    if value is None:
        return None
    try:
        return pandas_dtype(str(value))
    except (TypeError, ValueError):
        return str(value)


def is_numeric_column(series: pd.Series, *, dtype_hint: Any = None) -> bool:
    # DuckDB DECIMAL columns are object series of Decimal values. Metadata
    # reports dtype 'object', so inspect the series before falling back to hints.
    if is_decimal_series(series):
        return True
    dtype = dtype_hint if dtype_hint is not None else series.dtype
    try:
        parsed = pandas_dtype(dtype) if not hasattr(dtype, "kind") else dtype
    except (TypeError, ValueError):
        return False
    return bool(is_numeric_dtype(parsed) and not is_bool_dtype(parsed))


def is_datetime_column(series: pd.Series, *, dtype_hint: Any = None) -> bool:
    dtype = dtype_hint if dtype_hint is not None else series.dtype
    try:
        parsed = pandas_dtype(dtype) if not hasattr(dtype, "kind") else dtype
    except (TypeError, ValueError):
        return False
    return bool(is_datetime64_any_dtype(parsed))


def is_categorical_column(series: pd.Series, *, dtype_hint: Any = None) -> bool:
    dtype = dtype_hint if dtype_hint is not None else series.dtype
    if is_decimal_series(series):
        return False
    try:
        parsed = pandas_dtype(dtype) if not hasattr(dtype, "kind") else dtype
    except (TypeError, ValueError):
        return True
    if is_numeric_column(series, dtype_hint=parsed) or is_datetime_column(series, dtype_hint=parsed):
        return False
    if isinstance(parsed, pd.CategoricalDtype) or is_bool_dtype(parsed):
        return True
    return bool(is_object_dtype(parsed) or is_string_dtype(parsed))


def is_probably_identifier(name: str, series: pd.Series | None = None) -> bool:
    """Heuristic to avoid defaulting ID columns as business measures."""
    normalized = str(name).strip().lower()
    if not normalized:
        return False
    if normalized == "id" or normalized.endswith("_id") or normalized.startswith("id_"):
        return True
    if any(token in normalized for token in ("uuid", "guid", "identifier")):
        return True
    if series is not None and is_numeric_column(series):
        non_null = series.dropna()
        if not non_null.empty and non_null.nunique() == len(non_null):
            # High-cardinality unique numeric columns are usually identifiers.
            return normalized.endswith("id") or normalized.startswith("id") or "code" in normalized
    return False


def get_column_groups(df: pd.DataFrame, metadata: dict[str, Any] | None = None) -> ColumnGroups:
    """Classify dataset columns for chart builder controls."""
    dtype_map = (metadata or {}).get("dtypes", {})
    numeric: list[str] = []
    categorical: list[str] = []
    datetime_cols: list[str] = []

    for column in df.columns:
        name = str(column)
        series = df[column]
        dtype_hint = _dtype_from_metadata(name, dtype_map)
        if is_numeric_column(series, dtype_hint=dtype_hint):
            numeric.append(name)
        elif is_datetime_column(series, dtype_hint=dtype_hint):
            datetime_cols.append(name)

        if is_categorical_column(series, dtype_hint=dtype_hint):
            categorical.append(name)

    return ColumnGroups(
        numeric=numeric,
        categorical=categorical,
        datetime=datetime_cols,
        all=[str(column) for column in df.columns],
    )


def default_numeric_metric(numeric_columns: list[str], df: pd.DataFrame) -> str | None:
    """Pick a sensible default numeric metric, avoiding obvious identifiers."""
    for name in numeric_columns:
        if not is_probably_identifier(name, df[name]):
            return name
    return numeric_columns[0] if numeric_columns else None


def default_category_column(categorical_columns: list[str]) -> str | None:
    return categorical_columns[0] if categorical_columns else None


def default_datetime_column(datetime_columns: list[str]) -> str | None:
    return datetime_columns[0] if datetime_columns else None


def available_aggregations(
    *,
    numeric_metric_available: bool,
    include_none: bool = False,
) -> list[str]:
    """Aggregations compatible with the current metric selection.

    ``include_none`` adds the explicit non-aggregated raw-value plotting mode
    used for already aggregated SQL results.
    """
    if numeric_metric_available:
        options = ["sum", "mean", "median", "count_rows", "count_non_null", "min", "max", "nunique"]
        if include_none:
            options.append("none")
        return options
    return ["count_rows", "count_non_null", "nunique"]


def chart_uses_metric(chart_type: str, aggregation: str | None) -> bool:
    if chart_type in {"histogram", "scatter", "correlation_heatmap"}:
        return False
    if chart_type == "box":
        return True
    return aggregation != "count_rows"


def build_numeric_format(
    *,
    kind: str,
    precision: int | None,
    currency_symbol: str,
) -> dict[str, Any] | None:
    """Build a ChartSpec numeric_format dict, or None for automatic formatting."""
    if kind == "auto":
        return None
    payload: dict[str, Any] = {"kind": kind}
    if precision is not None:
        payload["precision"] = int(precision)
    if kind == "currency":
        payload["currency_symbol"] = currency_symbol
    return payload

def filter_columns_for_kind(kind: str, groups: ColumnGroups) -> list[str]:
    if kind == "number_range":
        return groups.numeric
    if kind == "date_range":
        # Datetime columns are always valid; convertible object/string columns can be used
        # when explicit conversion is enabled in the spec.
        return groups.datetime + [c for c in groups.categorical if c not in groups.datetime]
    return groups.all


def build_filter_spec(
    *,
    kind: str,
    column: str,
    values: list[Any] | None = None,
    min_value: Any | None = None,
    max_value: Any | None = None,
    include_missing: bool = False,
    missing_mode: str | None = None,
) -> dict[str, Any] | None:
    """Build a JSON-compatible FilterSpec dict.

    Returns None when the filter is incomplete (e.g. no values/range selected),
    so the UI can ignore it without producing invalid specs.
    """
    payload: dict[str, Any] = {"kind": kind, "column": column}
    if kind in {"category_include", "category_exclude"}:
        selected = list(values or [])
        if not selected:
            return None
        payload["values"] = selected
    elif kind in {"number_range", "date_range"}:
        if min_value is None and max_value is None:
            return None
        if min_value is not None:
            payload["min_value"] = min_value
        if max_value is not None:
            payload["max_value"] = max_value
        if include_missing:
            payload["include_missing"] = True
    elif kind == "missing":
        payload["missing_mode"] = missing_mode or "only_missing"
    return payload


def build_chart_spec(config: dict[str, Any]) -> dict[str, Any]:
    """Build a ChartSpec dict from UI config.

    The config is a plain dict produced by the UI. Unknown/irrelevant keys are
    ignored; only fields relevant to the selected chart type are emitted.
    """
    chart_type = str(config["chart_type"])
    spec: dict[str, Any] = {"chart_type": chart_type}

    def set_if(key: str, value: Any) -> None:
        if value is None:
            return
        if isinstance(value, str) and value == "":
            return
        spec[key] = value

    set_if("title", (config.get("title") or "").strip() or None)
    set_if("x", config.get("x"))
    set_if("y", config.get("y"))
    set_if("color", config.get("color"))
    set_if("aggregation", config.get("aggregation"))
    set_if("sort", config.get("sort"))
    set_if("time_grain", config.get("time_grain"))
    set_if("date_column", config.get("date_column"))
    set_if("corr_method", config.get("corr_method") or "pearson")

    bins = config.get("bins")
    if bins is not None:
        spec["bins"] = int(bins)
    top_n = config.get("top_n")
    if top_n is not None:
        spec["top_n"] = int(top_n)

    columns = config.get("columns")
    if columns:
        spec["columns"] = list(columns)

    filters = config.get("filters") or []
    if filters:
        spec["filters"] = list(filters)

    spec["convert_dates"] = bool(config.get("convert_dates", False))
    spec["date_invalid_policy"] = config.get("date_invalid_policy", "coerce_drop")
    spec["include_missing_groups"] = bool(config.get("include_missing_groups", True))

    for name in ("value_format", "x_format", "y_format"):
        fmt = config.get(name)
        if fmt:
            spec[name] = fmt

    # Remove irrelevant fields per chart type to keep specs clean.
    allowed = {
        "bar": {"chart_type", "title", "x", "y", "color", "aggregation", "filters", "sort", "top_n", "include_missing_groups", "value_format"},
        "line": {"chart_type", "title", "x", "y", "color", "aggregation", "filters", "sort", "time_grain", "date_column", "convert_dates", "date_invalid_policy", "include_missing_groups", "value_format"},
        "histogram": {"chart_type", "title", "x", "color", "filters", "bins", "include_missing_groups", "x_format"},
        "scatter": {"chart_type", "title", "x", "y", "color", "filters", "include_missing_groups", "x_format", "y_format"},
        "box": {"chart_type", "title", "x", "y", "color", "filters", "include_missing_groups", "y_format"},
        "correlation_heatmap": {"chart_type", "title", "columns", "corr_method", "filters"},
        "donut": {"chart_type", "title", "x", "y", "aggregation", "filters", "sort", "top_n", "include_missing_groups", "value_format"},
    }[chart_type]
    return {key: value for key, value in spec.items() if key in allowed}


def validate_chart_spec_dict(spec: dict[str, Any], df: pd.DataFrame):
    """Validate using the existing engine validation (no duplicate logic)."""
    from src.visualization.validation import validate_chart_spec

    return validate_chart_spec(spec, df)


def spec_signature(spec: dict[str, Any]) -> str:
    """Stable signature for detecting config changes."""
    import json

    return json.dumps(spec, sort_keys=True, ensure_ascii=False, default=str)


def underlying_data_for_display(prepared) -> pd.DataFrame:
    """Return the actual data users should inspect/export for a chart."""
    spec = prepared.applied_spec
    if spec.chart_type == "histogram":
        return histogram_bins(prepared)
    return prepared.data.copy(deep=True)


def export_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def export_html_bytes(fig, *, title: str) -> bytes:
    """Create a standalone offline HTML chart export.

    Preparation warnings (including truncated source warnings) are rendered as a
    visible banner as well as being present in the figure metadata, so exported
    charts remain self-contained and transparent.
    """
    html = fig.to_html(
        include_plotlyjs=True,
        full_html=True,
        config={"responsive": True, "displaylogo": False},
    )
    # Ensure a readable title in the browser tab.
    safe_title = (title or "chart").replace("<", "").replace(">", "")
    if "<title>" not in html.lower():
        html = html.replace("<head>", f"<head><title>{safe_title}</title>", 1)

    meta = getattr(getattr(fig, "layout", None), "meta", None) or {}
    warnings = meta.get("warnings") or []
    if warnings:
        import html as html_lib

        items = "".join(f"<li>{html_lib.escape(str(item))}</li>" for item in warnings)
        banner = (
            '<div style="max-width:960px;margin:16px auto;padding:12px 18px;'
            'background:#FFFBEB;border:1px solid #F59E0B;border-radius:8px;'
            'color:#92400E;font-family:Inter,Arial,sans-serif;font-size:13px;">'
            "<strong>Chart preparation warnings</strong>"
            f"<ul style=\"margin:6px 0 0;padding-left:20px;\">{items}</ul></div>"
        )
        html = html.replace("<body>", f"<body>{banner}", 1)
    return html.encode("utf-8")


def build_report_items(report) -> list[tuple[str, str]]:
    """Select relevant, non-noisy report details for display."""
    items: list[tuple[str, str]] = [
        ("Input rows", f"{report.rows_input:,}"),
        ("Rows after filters", f"{report.rows_after_filters:,}"),
        ("Rows used", f"{report.rows_used:,}"),
        ("Output rows", f"{report.rows_output:,}"),
    ]

    excluded = report.rows_input - report.rows_after_filters
    if excluded:
        items.append(("Rows excluded by filters", f"{excluded:,}"))
    if report.invalid_dates_dropped:
        items.append(("Invalid/missing dates dropped", f"{report.invalid_dates_dropped:,}"))
    if report.categories_excluded:
        items.append(("Categories excluded (Top N)", f"{report.categories_excluded:,}"))

    missing = {k: v for k, v in (report.missing_values_excluded or {}).items() if v}
    if missing:
        formatted = ", ".join(f"{key}: {value:,}" for key, value in missing.items())
        items.append(("Missing values excluded", formatted))

    inf = {k: v for k, v in (report.infinite_values_converted or {}).items() if v}
    if inf:
        formatted = ", ".join(f"{key}: {value:,}" for key, value in inf.items())
        items.append(("Infinite values converted", formatted))

    if report.dataset_duplicate_rows is not None:
        items.append(("Dataset duplicate rows", f"{report.dataset_duplicate_rows:,}"))
    if report.remaining_duplicate_rows is not None:
        items.append(("Duplicates remaining after filters", f"{report.remaining_duplicate_rows:,}"))
    if report.duplicate_notice:
        items.append(("Duplicate notice", report.duplicate_notice))

    return items
