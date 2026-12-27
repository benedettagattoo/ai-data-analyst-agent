"""Validation for chart specifications against a pandas DataFrame.

This module performs semantic validation that depends on dataset structure and
column dtypes. Structural validation (unknown keys, basic runtime types, enum
values) is handled by ``spec.ChartSpec.from_dict``; this module rechecks key
constraints defensively and adds data-aware rules.

No chart generation or data mutation happens here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_categorical_dtype,
    is_datetime64_any_dtype,
    is_object_dtype,
    is_string_dtype,
)

from src.visualization.dtypes import is_numeric_measure_series
from src.visualization.spec import (
    AGGREGATIONS,
    CHART_TYPES,
    CORR_METHODS,
    DATE_INVALID_POLICIES,
    NUMERIC_AGGREGATIONS,
    SORT_ORDERS,
    TIME_GRAINS,
    VALUE_FORMATS,
    ChartSpec,
    FilterSpec,
    NumericFormat,
)


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """A structured validation message.

    Attributes:
        code: Stable machine-readable identifier.
        message: Human-readable explanation.
        field: Optional spec field related to the issue.
    """

    code: str
    message: str
    field: str | None = None


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Result of validating a chart specification.

    ``errors`` block chart creation. ``warnings`` indicate risky but allowed
    configs (Phase 1 uses warnings sparingly; most issues are errors).
    """

    errors: tuple[ValidationIssue, ...] = ()
    warnings: tuple[ValidationIssue, ...] = ()

    @property
    def ok(self) -> bool:
        """Return True when there are no validation errors."""
        return len(self.errors) == 0


def _err(errors: list[ValidationIssue], code: str, message: str, field: str | None = None) -> None:
    errors.append(ValidationIssue(code=code, message=message, field=field))


def _warn(warnings: list[ValidationIssue], code: str, message: str, field: str | None = None) -> None:
    warnings.append(ValidationIssue(code=code, message=message, field=field))


def _is_datetime(dtype: Any) -> bool:
    return is_datetime64_any_dtype(dtype)


def _is_explicitly_convertible_date(dtype: Any) -> bool:
    """Return True for text-like dtypes allowed for opt-in date conversion."""
    return is_object_dtype(dtype) or is_string_dtype(dtype) or is_categorical_dtype(dtype)


def _date_column_used_by_filter(spec: ChartSpec) -> bool:
    return any(
        f.kind == "date_range" and f.column == spec.date_column
        for f in spec.filters
    )


def _validate_no_time_fields(spec: ChartSpec, errors: list[ValidationIssue]) -> None:
    """Reject time fields on charts that do not support them."""
    if spec.time_grain is not None:
        _err(errors, "invalid_field_for_chart", "time_grain is only valid for line charts.", field="time_grain")
    # date_column is allowed outside line charts only for an opt-in converted
    # date_range filter on that explicitly selected column.
    if spec.date_column is not None and not (spec.convert_dates and _date_column_used_by_filter(spec)):
        _err(errors, "invalid_field_for_chart", "date_column is only valid for line charts or opt-in date filters.", field="date_column")


def _validate_column_exists(df: pd.DataFrame, column: str, *, field: str, errors: list[ValidationIssue]) -> bool:
    if column not in df.columns:
        _err(
            errors,
            "unknown_column",
            f"Column '{column}' was not found in the dataset.",
            field=field,
        )
        return False
    return True


def _validate_filter_spec(
    filter_spec: FilterSpec,
    df: pd.DataFrame,
    *,
    spec: ChartSpec,
    index: int,
    errors: list[ValidationIssue],
) -> None:
    prefix = f"filters[{index}]"
    if not _validate_column_exists(df, filter_spec.column, field=f"{prefix}.column", errors=errors):
        return

    series = df[filter_spec.column]
    dtype = series.dtype

    if filter_spec.kind in {"category_include", "category_exclude"}:
        # Values are JSON-compatible scalars; membership check is deferred to Phase 2.
        return

    if filter_spec.kind == "number_range":
        if not is_numeric_measure_series(series):
            _err(
                errors,
                "invalid_filter_type",
                f"number_range filter requires a numeric column; '{filter_spec.column}' is {dtype}.",
                field=prefix,
            )
            return
        for name in ("min_value", "max_value"):
            value = getattr(filter_spec, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                _err(
                    errors,
                    "invalid_filter_bound",
                    f"{prefix}.{name} must be a number for a numeric range filter.",
                    field=f"{prefix}.{name}",
                )
        return

    if filter_spec.kind == "date_range":
        # Object strings require explicit opt-in conversion of the selected date column.
        if not _is_datetime(dtype):
            opt_in = (
                spec.convert_dates
                and spec.date_column == filter_spec.column
                and _is_explicitly_convertible_date(dtype)
            )
            if not opt_in:
                _err(
                    errors,
                    "invalid_filter_type",
                    (
                        f"date_range filter requires a datetime column; '{filter_spec.column}' is {dtype}. "
                        "Set convert_dates=True and select date_column explicitly to convert date strings; "
                        "object strings are not auto-converted."
                    ),
                    field=prefix,
                )
                return
        for name in ("min_value", "max_value"):
            value = getattr(filter_spec, name)
            if value is None:
                continue
            if not isinstance(value, str):
                _err(
                    errors,
                    "invalid_filter_bound",
                    f"{prefix}.{name} must be an ISO date/datetime string for a date_range filter.",
                    field=f"{prefix}.{name}",
                )
                continue
            try:
                parsed = pd.to_datetime(value, errors="raise")
            except Exception:
                _err(
                    errors,
                    "invalid_filter_bound",
                    f"{prefix}.{name} is not a valid date/datetime value: {value!r}.",
                    field=f"{prefix}.{name}",
                )
                continue
            if pd.isna(parsed):
                _err(
                    errors,
                    "invalid_filter_bound",
                    f"{prefix}.{name} is not a valid date/datetime value: {value!r}.",
                    field=f"{prefix}.{name}",
                )
        return

    if filter_spec.kind == "missing":
        # Any column can be checked for missing/non-missing.
        return


def _validate_common_fields(spec: ChartSpec, df: pd.DataFrame, errors: list[ValidationIssue]) -> None:
    if spec.chart_type not in CHART_TYPES:
        _err(errors, "invalid_chart_type", f"Unsupported chart_type '{spec.chart_type}'.", field="chart_type")
    if spec.sort not in SORT_ORDERS:
        _err(errors, "invalid_sort", f"Unsupported sort '{spec.sort}'.", field="sort")
    if spec.aggregation is not None and spec.aggregation not in AGGREGATIONS:
        _err(errors, "invalid_aggregation", f"Unsupported aggregation '{spec.aggregation}'.", field="aggregation")
    if spec.time_grain is not None and spec.time_grain not in TIME_GRAINS:
        _err(errors, "invalid_time_grain", f"Unsupported time_grain '{spec.time_grain}'.", field="time_grain")
    if spec.corr_method not in CORR_METHODS:
        _err(errors, "invalid_corr_method", f"Unsupported correlation method '{spec.corr_method}'.", field="corr_method")
    if spec.date_invalid_policy not in DATE_INVALID_POLICIES:
        _err(errors, "invalid_date_invalid_policy", f"Unsupported date_invalid_policy '{spec.date_invalid_policy}'.", field="date_invalid_policy")
    if not isinstance(spec.convert_dates, bool):
        _err(errors, "invalid_convert_dates", "convert_dates must be a boolean.", field="convert_dates")
    if not isinstance(spec.include_missing_groups, bool):
        _err(errors, "invalid_include_missing_groups", "include_missing_groups must be a boolean.", field="include_missing_groups")
    for name in ("value_format", "x_format", "y_format"):
        numeric_format = getattr(spec, name)
        if numeric_format is None:
            continue
        if not isinstance(numeric_format, NumericFormat):
            _err(errors, "invalid_numeric_format", f"{name} must be a NumericFormat.", field=name)
            continue
        if numeric_format.kind not in VALUE_FORMATS:
            _err(errors, "invalid_numeric_format", f"{name}.kind must be one of: {', '.join(VALUE_FORMATS)}.", field=name)
        if numeric_format.precision is not None and (
            isinstance(numeric_format.precision, bool)
            or not isinstance(numeric_format.precision, int)
            or not 0 <= numeric_format.precision <= 12
        ):
            _err(errors, "invalid_numeric_format", f"{name}.precision must be an integer between 0 and 12.", field=name)
    if spec.convert_dates and spec.date_column is None:
        _err(
            errors,
            "missing_date_column",
            "convert_dates=True requires an explicit date_column selection.",
            field="date_column",
        )

    # Defensive runtime checks (from_dict already enforces these).
    if spec.top_n is not None and (isinstance(spec.top_n, bool) or not isinstance(spec.top_n, int) or spec.top_n <= 0):
        _err(errors, "invalid_top_n", "top_n must be a positive integer.", field="top_n")
    if spec.bins is not None and (isinstance(spec.bins, bool) or not isinstance(spec.bins, int) or spec.bins <= 0):
        _err(errors, "invalid_bins", "bins must be a positive integer.", field="bins")

    for name in ("x", "y", "color", "date_column"):
        value = getattr(spec, name)
        if value is not None and (not isinstance(value, str) or not value):
            _err(errors, "invalid_field", f"{name} must be a non-empty string when provided.", field=name)

    for field in ("x", "y", "color", "date_column"):
        col = getattr(spec, field)
        if isinstance(col, str) and col:
            _validate_column_exists(df, col, field=field, errors=errors)

    if not isinstance(spec.columns, tuple) or not all(isinstance(c, str) for c in spec.columns):
        _err(errors, "invalid_columns", "columns must be a list of strings.", field="columns")
    else:
        for col in spec.columns:
            _validate_column_exists(df, col, field="columns", errors=errors)

    for i, f in enumerate(spec.filters):
        if not isinstance(f, FilterSpec):
            _err(errors, "invalid_filter", f"filters[{i}] must be a FilterSpec.", field=f"filters[{i}]")
            continue
        _validate_filter_spec(f, df, spec=spec, index=i, errors=errors)


def _validate_aggregation_for_column(
    *,
    aggregation: str | None,
    y: str | None,
    df: pd.DataFrame,
    chart_type: str,
    errors: list[ValidationIssue],
) -> None:
    if aggregation is None:
        return

    if aggregation not in AGGREGATIONS:
        _err(errors, "invalid_aggregation", f"Unsupported aggregation '{aggregation}'.", field="aggregation")
        return

    if aggregation == "count_rows":
        # No y required.
        return

    if y is None:
        _err(
            errors,
            "missing_y_for_aggregation",
            f"Aggregation '{aggregation}' requires a 'y' column.",
            field="y",
        )
        return

    if y not in df.columns:
        return  # column existence reported elsewhere

    series = df[y]
    dtype = series.dtype
    if aggregation in NUMERIC_AGGREGATIONS or aggregation == "none":
        if not is_numeric_measure_series(series):
            kind = "boolean" if is_bool_dtype(dtype) else str(dtype)
            label = (
                "Raw value mode ('none')" if aggregation == "none"
                else f"Aggregation '{aggregation}'"
            )
            _err(
                errors,
                "invalid_aggregation_dtype",
                (
                    f"{label} requires a numeric 'y' column; "
                    f"'{y}' is {kind}. Boolean columns are not treated as numeric measures."
                ),
                field="y",
            )
        return

    if aggregation == "count_non_null":
        # Any existing column is allowed (numeric/categorical/boolean/datetime).
        return

    if aggregation == "nunique":
        # Any existing column is allowed (numeric/categorical/boolean/datetime).
        return

    # Defensive fallback.
    _err(errors, "invalid_aggregation", f"Unsupported aggregation '{aggregation}'.", field="aggregation")


def _validate_bar(spec: ChartSpec, df: pd.DataFrame, errors: list[ValidationIssue]) -> None:
    if spec.x is None:
        _err(errors, "missing_x", "Bar chart requires an 'x' column.", field="x")
    if spec.bins is not None:
        _err(errors, "invalid_field_for_chart", "bins is only valid for histogram charts.", field="bins")
    if spec.columns:
        _err(errors, "invalid_field_for_chart", "columns is only valid for correlation_heatmap charts.", field="columns")
    _validate_no_time_fields(spec, errors)
    _validate_aggregation_for_column(aggregation=spec.aggregation, y=spec.y, df=df, chart_type="bar", errors=errors)
    # Top N ranking semantics are data/aggregation-dependent and are enforced in Phase 2.
    # We still validate basic shape: top_n requires x and an aggregation/metric context.
    if spec.top_n is not None and spec.x is None:
        _err(errors, "invalid_top_n", "top_n requires an 'x' column.", field="top_n")
    if spec.top_n is not None and spec.aggregation in (None, "none") and spec.y is not None:
        # ambiguous: "top by raw y" without aggregation is not supported in this spec.
        _err(
            errors,
            "invalid_top_n",
            "top_n requires an aggregation so categories can be ranked deterministically.",
            field="aggregation",
        )


def _validate_line(spec: ChartSpec, df: pd.DataFrame, errors: list[ValidationIssue]) -> None:
    if spec.x is None:
        _err(errors, "missing_x", "Line chart requires an 'x' column.", field="x")
    if spec.y is None and spec.aggregation != "count_rows":
        _err(errors, "missing_y", "Line chart requires a 'y' column (or aggregation='count_rows').", field="y")
    if spec.bins is not None:
        _err(errors, "invalid_field_for_chart", "bins is only valid for histogram charts.", field="bins")
    if spec.columns:
        _err(errors, "invalid_field_for_chart", "columns is only valid for correlation_heatmap charts.", field="columns")

    _validate_aggregation_for_column(aggregation=spec.aggregation, y=spec.y, df=df, chart_type="line", errors=errors)

    if spec.aggregation == "none" and spec.time_grain is not None:
        _err(
            errors,
            "invalid_raw_time_grain",
            "Time aggregation requires an aggregation and cannot be combined with aggregation='none'.",
            field="time_grain",
        )

    if spec.time_grain is not None:
        date_col = spec.date_column or spec.x
        if date_col is None:
            _err(
                errors,
                "missing_date_column",
                "Line charts with time_grain require 'date_column' or a datetime 'x' column.",
                field="date_column",
            )
        elif date_col in df.columns:
            dtype = df[date_col].dtype
            if not _is_datetime(dtype):
                opt_in = (
                    spec.convert_dates
                    and spec.date_column is not None
                    and _is_explicitly_convertible_date(dtype)
                )
                if not opt_in:
                    _err(
                        errors,
                        "invalid_date_column",
                        (
                            f"Line chart time aggregation requires a datetime column; '{date_col}' is {dtype}. "
                            "Set convert_dates=True and select date_column explicitly to convert date strings; "
                            "arbitrary text columns are not auto-converted."
                        ),
                        field="date_column" if spec.date_column is not None else "x",
                    )
    elif spec.date_column is not None and not _date_column_used_by_filter(spec):
        # date_column is only meaningful without time_grain for opt-in date filters.
        _err(
            errors,
            "invalid_field_combination",
            "date_column is only supported with time_grain or an opt-in date_range filter.",
            field="date_column",
        )

    if spec.top_n is not None:
        _err(errors, "invalid_field_for_chart", "top_n is not supported for line charts in Phase 1.", field="top_n")


def _validate_histogram(spec: ChartSpec, df: pd.DataFrame, errors: list[ValidationIssue]) -> None:
    if spec.x is None:
        _err(errors, "missing_x", "Histogram requires an 'x' column.", field="x")
    elif spec.x in df.columns:
        series = df[spec.x]
        if not is_numeric_measure_series(series):
            _err(
                errors,
                "invalid_histogram_x",
                f"Histogram requires a numeric 'x' column; '{spec.x}' is {series.dtype}.",
                field="x",
            )
    if spec.y is not None:
        _err(errors, "invalid_field_for_chart", "Histogram does not accept a 'y' column.", field="y")
    if spec.aggregation is not None:
        _err(errors, "invalid_field_for_chart", "Histogram does not accept an aggregation.", field="aggregation")
    if spec.top_n is not None:
        _err(errors, "invalid_field_for_chart", "top_n is not supported for histograms.", field="top_n")
    if spec.columns:
        _err(errors, "invalid_field_for_chart", "columns is only valid for correlation_heatmap charts.", field="columns")
    _validate_no_time_fields(spec, errors)


def _validate_scatter(spec: ChartSpec, df: pd.DataFrame, errors: list[ValidationIssue]) -> None:
    if spec.x is None:
        _err(errors, "missing_x", "Scatter plot requires an 'x' column.", field="x")
    if spec.y is None:
        _err(errors, "missing_y", "Scatter plot requires a 'y' column.", field="y")
    for field in ("x", "y"):
        col = getattr(spec, field)
        if isinstance(col, str) and col in df.columns:
            series = df[col]
            if not is_numeric_measure_series(series):
                _err(
                    errors,
                    "invalid_scatter_column",
                    f"Scatter plot requires numeric '{field}' column; '{col}' is {series.dtype}.",
                    field=field,
                )
    if spec.aggregation is not None:
        _err(errors, "invalid_field_for_chart", "Scatter plot does not accept an aggregation.", field="aggregation")
    if spec.bins is not None:
        _err(errors, "invalid_field_for_chart", "bins is only valid for histogram charts.", field="bins")
    if spec.top_n is not None:
        _err(errors, "invalid_field_for_chart", "top_n is not supported for scatter plots.", field="top_n")
    if spec.columns:
        _err(errors, "invalid_field_for_chart", "columns is only valid for correlation_heatmap charts.", field="columns")
    _validate_no_time_fields(spec, errors)


def _validate_box(spec: ChartSpec, df: pd.DataFrame, errors: list[ValidationIssue]) -> None:
    if spec.y is None:
        _err(errors, "missing_y", "Box plot requires a numeric 'y' column.", field="y")
    elif spec.y in df.columns:
        series = df[spec.y]
        if not is_numeric_measure_series(series):
            _err(
                errors,
                "invalid_box_y",
                f"Box plot requires a numeric 'y' column; '{spec.y}' is {series.dtype}.",
                field="y",
            )
    if spec.aggregation is not None:
        _err(errors, "invalid_field_for_chart", "Box plot does not accept an aggregation.", field="aggregation")
    if spec.bins is not None:
        _err(errors, "invalid_field_for_chart", "bins is only valid for histogram charts.", field="bins")
    if spec.top_n is not None:
        _err(errors, "invalid_field_for_chart", "top_n is not supported for box plots in Phase 1.", field="top_n")
    if spec.columns:
        _err(errors, "invalid_field_for_chart", "columns is only valid for correlation_heatmap charts.", field="columns")
    _validate_no_time_fields(spec, errors)


def _validate_correlation_heatmap(spec: ChartSpec, df: pd.DataFrame, errors: list[ValidationIssue]) -> None:
    if spec.x is not None or spec.y is not None:
        _err(errors, "invalid_field_for_chart", "correlation_heatmap does not use x/y; use 'columns'.", field="x")
    if spec.color is not None:
        _err(errors, "invalid_field_for_chart", "correlation_heatmap does not support color.", field="color")
    if spec.aggregation is not None:
        _err(errors, "invalid_field_for_chart", "correlation_heatmap does not accept an aggregation.", field="aggregation")
    if spec.top_n is not None or spec.bins is not None:
        _err(errors, "invalid_field_for_chart", "top_n/bins are not valid for correlation_heatmap.", field="top_n")
    _validate_no_time_fields(spec, errors)
    if len(spec.columns) < 2:
        _err(
            errors,
            "missing_columns",
            "Correlation heatmap requires at least two numeric columns in 'columns'.",
            field="columns",
        )
        return
    if len(set(spec.columns)) != len(spec.columns):
        _err(errors, "duplicate_columns", "Correlation heatmap columns must be distinct.", field="columns")
    for col in spec.columns:
        if col in df.columns:
            series = df[col]
            if not is_numeric_measure_series(series):
                _err(
                    errors,
                    "invalid_heatmap_column",
                    f"Correlation heatmap requires numeric columns; '{col}' is {series.dtype}.",
                    field="columns",
                )


def _validate_donut(spec: ChartSpec, df: pd.DataFrame, errors: list[ValidationIssue]) -> None:
    if spec.x is None:
        _err(errors, "missing_x", "Donut chart requires an 'x' (label) column.", field="x")
    if spec.bins is not None:
        _err(errors, "invalid_field_for_chart", "bins is only valid for histogram charts.", field="bins")
    if spec.columns:
        _err(errors, "invalid_field_for_chart", "columns is only valid for correlation_heatmap charts.", field="columns")
    _validate_no_time_fields(spec, errors)
    _validate_aggregation_for_column(aggregation=spec.aggregation, y=spec.y, df=df, chart_type="donut", errors=errors)
    if spec.top_n is not None and spec.aggregation in (None, "none") and spec.y is not None:
        _err(
            errors,
            "invalid_top_n",
            "top_n requires an aggregation so slices can be ranked deterministically.",
            field="aggregation",
        )


def validate_chart_spec(spec: ChartSpec | dict[str, Any], df: pd.DataFrame) -> ValidationResult:
    """Validate a chart specification against a pandas DataFrame.

    Args:
        spec: A ``ChartSpec`` instance or a raw dict that can be parsed by
            ``ChartSpec.from_dict``.
        df: Dataset to validate against.

    Returns:
        ``ValidationResult`` containing structured errors and warnings.

    Notes:
        - This function does not modify ``df``.
        - It performs structural + semantic validation. Data-dependent checks that
          require filtering/aggregation (for example, negative aggregated donut
          slice totals or whether a date column can be coerced) are deferred to
          the Phase 2 preparation layer and should be surfaced there.
        - For donut charts, future preparation must raise a clear error when
          aggregated slice values are negative (no silent exclusion/abs).
        - For future Top N, ranking must be based on distinct x-axis categories
          using the requested aggregation before splitting by color.
    """
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []

    if not isinstance(df, pd.DataFrame):
        _err(errors, "invalid_dataframe", "df must be a pandas DataFrame.")
        return ValidationResult(errors=tuple(errors), warnings=tuple(warnings))

    if isinstance(spec, dict):
        try:
            spec_obj = ChartSpec.from_dict(spec)
        except (TypeError, ValueError) as exc:
            _err(errors, "invalid_spec", str(exc))
            return ValidationResult(errors=tuple(errors), warnings=tuple(warnings))
    elif isinstance(spec, ChartSpec):
        spec_obj = spec
    else:
        _err(errors, "invalid_spec", "spec must be a ChartSpec or a dict.")
        return ValidationResult(errors=tuple(errors), warnings=tuple(warnings))

    _validate_common_fields(spec_obj, df, errors)

    # Empty dataset check: valid structure can still be unusable for plotting.
    if df.empty:
        _err(errors, "empty_dataset", "Dataset is empty; cannot create a chart.")

    # Chart-specific rules.
    if spec_obj.chart_type == "bar":
        _validate_bar(spec_obj, df, errors)
    elif spec_obj.chart_type == "line":
        _validate_line(spec_obj, df, errors)
    elif spec_obj.chart_type == "histogram":
        _validate_histogram(spec_obj, df, errors)
    elif spec_obj.chart_type == "scatter":
        _validate_scatter(spec_obj, df, errors)
    elif spec_obj.chart_type == "box":
        _validate_box(spec_obj, df, errors)
    elif spec_obj.chart_type == "correlation_heatmap":
        _validate_correlation_heatmap(spec_obj, df, errors)
    elif spec_obj.chart_type == "donut":
        _validate_donut(spec_obj, df, errors)
    else:
        _err(errors, "invalid_chart_type", f"Unsupported chart_type '{spec_obj.chart_type}'.", field="chart_type")

    # Light, useful warning for common ambiguity (not an error).
    if spec_obj.chart_type in {"bar", "donut"} and spec_obj.y is None and spec_obj.aggregation is None:
        _warn(
            warnings,
            "default_count_rows",
            "No y/aggregation provided; Phase 2 should default to count_rows for this chart type.",
            field="aggregation",
        )

    return ValidationResult(errors=tuple(errors), warnings=tuple(warnings))


def assert_valid_chart_spec(spec: ChartSpec | dict[str, Any], df: pd.DataFrame) -> ChartSpec:
    """Validate and return a parsed ChartSpec, raising ValueError on errors."""
    result = validate_chart_spec(spec, df)
    if result.ok:
        return spec if isinstance(spec, ChartSpec) else ChartSpec.from_dict(spec)
    details = "; ".join(issue.message for issue in result.errors)
    raise ValueError(f"Invalid chart specification: {details}")
