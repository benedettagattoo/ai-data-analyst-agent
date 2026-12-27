"""Data preparation for the visualization engine.

This module validates a chart specification, applies filters to a working copy,
performs chart-specific transformations/aggregations, and returns a compact
``PreparedChartData`` object with a transparent ``PreparationReport``.

The original DataFrame is never modified. No Plotly or Streamlit code is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_categorical_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)

from src.data_loader import count_duplicate_rows
from src.visualization.aggregations import VALUE_COLUMN, apply_aggregation
from src.visualization.filters import apply_filters, count_infinite_values
from src.visualization.spec import (
    ChartSpec,
    FilterSpec,
)
from src.visualization.validation import validate_chart_spec

PERIOD_ALIASES = {
    "day": "D",
    "week": "W-SUN",
    "month": "M",
    "quarter": "Q",
    "year": "Y",
}

TRUNCATED_SOURCE_WARNING = (
    "This chart is based on a truncated SQL result and may not represent "
    "the complete query output."
)


@dataclass(frozen=True, slots=True)
class PreparationReport:
    """Transparent record of data preparation.

    Key fields:
        rows_input: Rows in the original DataFrame.
        rows_before_filters: Rows after explicit date conversion drops.
        rows_after_filters: Rows after all filters.
        rows_used: Original observations that contributed to the final data.
        rows_output: Rows in the final chart-ready DataFrame. For aggregated
            charts this is the number of output groups, not observations.
        rows_removed_by_filters: Rows removed per filter kind.
        rows_removed_by_filter_index: Rows removed per filter position.
        missing_values_excluded: Missing values excluded, keyed by reason.
            Aggregated/line grouping uses ``grouping``; raw-plot grouping uses
            ``grouping:<column>``; required numeric measurements use
            ``plot:x``, ``plot:y``, or ``plot:x_and_y``.
        infinite_values_converted: +/- infinity conversions, keyed by column.
        invalid_dates_dropped: Invalid date strings removed during opt-in
            conversion with ``date_invalid_policy='coerce_drop'``.
        categories_excluded: Distinct x categories removed by Top N.
        grouping_missing_policy: ``include`` or ``exclude``.
        dataset_duplicate_rows: Fully duplicated rows in the source dataset, from
            supplied metadata when available. ``None`` when unknown.
        remaining_duplicate_rows: Fully duplicated rows still present in the
            filtered chart input. Duplicates are never removed automatically.
        duplicate_count_source: ``metadata`` when the dataset count was reused,
            otherwise ``computed``.
        duplicate_notice: Ready-to-display informational notice when duplicates
            are present. This is not an exclusion warning.
        source_name: Optional name of the active chart source.
        source_truncated: True when the source was truncated by a row limit.
        source_row_limit: Row limit applied to a truncated source, if known.
        warnings: Human-readable notes about transformations and limitations.
    """

    rows_input: int
    rows_before_filters: int
    rows_after_filters: int
    rows_used: int
    rows_output: int
    rows_removed_by_filters: dict[str, int] = field(default_factory=dict)
    rows_removed_by_filter_index: dict[int, int] = field(default_factory=dict)
    missing_values_excluded: dict[str, int] = field(default_factory=dict)
    infinite_values_converted: dict[str, int] = field(default_factory=dict)
    invalid_dates_dropped: int = 0
    categories_excluded: int = 0
    grouping_missing_policy: str = "include"
    dataset_duplicate_rows: int | None = None
    remaining_duplicate_rows: int | None = None
    duplicate_count_source: str | None = None
    duplicate_notice: str | None = None
    source_name: str | None = None
    source_truncated: bool = False
    source_row_limit: int | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PreparedChartData:
    """Chart-ready data plus the applied specification and preparation report."""

    data: pd.DataFrame
    applied_spec: ChartSpec
    report: PreparationReport


@dataclass(slots=True)
class _Context:
    """Mutable accumulators used while preparing one chart."""

    warnings: list[str] = field(default_factory=list)
    missing_values_excluded: dict[str, int] = field(default_factory=dict)
    infinite_values_converted: dict[str, int] = field(default_factory=dict)
    categories_excluded: int = 0
    invalid_dates_dropped: int = 0

    def add_missing(self, key: str, count: int) -> None:
        if count:
            self.missing_values_excluded[key] = (
                self.missing_values_excluded.get(key, 0) + int(count)
            )


def _add_warning_once(warnings: list[str], message: str) -> None:
    if message not in warnings:
        warnings.append(message)


def _apply_defaults(
    spec: ChartSpec,
    *,
    existing_warnings: list[str],
) -> ChartSpec:
    """Apply explicit defaults and return the normalized spec."""
    if spec.chart_type in {"bar", "donut"} and spec.y is None and spec.aggregation is None:
        message = (
            "No y/aggregation was provided; defaulting to count_rows for this chart type."
        )
        _add_warning_once(existing_warnings, message)
        return replace(spec, aggregation="count_rows")
    return spec


def _is_explicitly_convertible(dtype: Any) -> bool:
    return (
        is_object_dtype(dtype)
        or is_string_dtype(dtype)
        or is_categorical_dtype(dtype)
    )


def _numeric_columns_to_clean(df: pd.DataFrame, spec: ChartSpec) -> list[str]:
    """Return numeric columns where +/- infinity must be normalized."""
    candidates: list[str] = []
    if spec.chart_type in {"histogram", "scatter"} and spec.x:
        candidates.append(spec.x)
    if spec.chart_type in {"scatter", "box"} or spec.y:
        if spec.y:
            candidates.append(spec.y)
    if spec.chart_type == "correlation_heatmap":
        candidates.extend(spec.columns)
    for filter_spec in spec.filters:
        if filter_spec.kind == "number_range":
            candidates.append(filter_spec.column)

    result: list[str] = []
    for column in candidates:
        if (
            column
            and column in df.columns
            and is_numeric_dtype(df[column].dtype)
            and column not in result
        ):
            result.append(column)
    return result


def _clean_infinities(
    working: pd.DataFrame,
    spec: ChartSpec,
    context: _Context,
) -> pd.DataFrame:
    for column in _numeric_columns_to_clean(working, spec):
        series = working[column]
        numeric = pd.to_numeric(series, errors="coerce").to_numpy(
            dtype="float64", na_value=np.nan
        )
        inf_mask = pd.Series(np.isinf(numeric), index=series.index)
        count = count_infinite_values(series)
        if not count:
            continue
        working[column] = series.mask(inf_mask)
        context.infinite_values_converted[column] = count
        context.warnings.append(
            f"Converted {count} infinite value(s) in '{column}' to missing; "
            "they are excluded from numeric calculations."
        )
    return working


def _convert_explicit_date_column(
    working: pd.DataFrame,
    spec: ChartSpec,
    context: _Context,
) -> tuple[pd.DataFrame, int]:
    """Convert only the explicitly selected date column."""
    if not spec.convert_dates or spec.date_column is None:
        return working, 0

    column = spec.date_column
    if column not in working.columns:
        raise ValueError(f"date_column '{column}' was not found.")
    original = working[column]
    if is_datetime64_any_dtype(original.dtype):
        return working, 0
    if not _is_explicitly_convertible(original.dtype):
        raise ValueError(
            f"Explicit date conversion is not allowed for '{column}' with dtype {original.dtype}."
        )

    # Always coerce first so invalid-date errors use one clear, engine-level
    # message instead of leaking pandas parser details.
    converted = pd.to_datetime(original, errors="coerce")

    invalid_mask = converted.isna() & original.notna()
    invalid_count = int(invalid_mask.sum())
    missing_count = int(original.isna().sum())
    context.add_missing(f"date:{column}", missing_count)

    if invalid_count and spec.date_invalid_policy == "raise":
        raise ValueError(
            f"Found {invalid_count} invalid date value(s) in '{column}'. "
            "Use date_invalid_policy='coerce_drop' to exclude and report them."
        )

    working = working.copy(deep=True)
    working[column] = converted
    if converted.isna().any():
        dropped = int(converted.isna().sum())
        context.invalid_dates_dropped += invalid_count
        working = working.loc[converted.notna()].copy(deep=True)
        context.warnings.append(
            f"Dropped {dropped} row(s) with invalid or missing dates in '{column}'; "
            f"{invalid_count} were invalid date strings and {missing_count} were missing."
        )
    return working, invalid_count


def _bucket_dates(series: pd.Series, time_grain: str) -> pd.Series:
    """Return period start timestamps for the requested time grain."""
    if not is_datetime64_any_dtype(series.dtype):
        raise TypeError(f"time aggregation requires a datetime series, got {series.dtype}.")
    alias = PERIOD_ALIASES[time_grain]
    periods = series.dt.to_period(alias)
    result = periods.dt.start_time
    if time_grain == "week":
        # W-SUN periods end on Sunday and start_time is the Monday boundary.
        result = periods.dt.start_time
    return result


def _sort_frame(
    df: pd.DataFrame,
    *,
    x_column: str,
    value_column: str,
    color_column: str | None,
    sort: str,
    preserve_order_when_none: bool = False,
) -> pd.DataFrame:
    """Sort chart data deterministically using the shared sort vocabulary."""
    if df.empty:
        return df.reset_index(drop=True)
    if sort == "none" and preserve_order_when_none:
        return df.reset_index(drop=True)

    tie_columns: list[tuple[str, bool]] = []
    if sort == "x_desc":
        tie_columns.append((x_column, False))
    elif sort == "y_asc":
        tie_columns.append((value_column, True))
    elif sort == "y_desc":
        tie_columns.append((value_column, False))
    else:
        tie_columns.append((x_column, True))

    if color_column:
        tie_columns.append((color_column, True))
    if value_column not in [column for column, _ in tie_columns]:
        tie_columns.append((value_column, True))
    if x_column not in [column for column, _ in tie_columns]:
        tie_columns.append((x_column, True))

    columns = [column for column, _ in tie_columns]
    ascending = [ascending for _, ascending in tie_columns]

    sortable = df.copy(deep=True)
    try:
        return sortable.sort_values(
            columns,
            ascending=ascending,
            na_position="last",
            kind="mergesort",
        ).reset_index(drop=True)
    except TypeError:
        # Mixed-type category labels cannot be ordered natively. Use a stable
        # string key only for sorting; values themselves are unchanged.
        temp = "__viz_sort_x"
        sortable[temp] = sortable[x_column].astype(str)
        columns = [temp if column == x_column else column for column in columns]
        return sortable.sort_values(
            columns,
            ascending=ascending,
            na_position="last",
            kind="mergesort",
        ).drop(columns=[temp]).reset_index(drop=True)


def _isin_include_na(series: pd.Series, values: list[Any]) -> pd.Series:
    """Membership test that handles NaN/NaT values explicitly."""
    regular = [value for value in values if not bool(pd.isna(value))]
    has_missing = any(bool(pd.isna(value)) for value in values)
    mask = series.isin(regular)
    if has_missing:
        mask = mask | series.isna()
    return mask


def _apply_top_n(
    data: pd.DataFrame,
    *,
    ranking: pd.DataFrame,
    spec: ChartSpec,
    context: _Context,
) -> pd.DataFrame:
    """Keep top N distinct x categories using the overall aggregated metric."""
    if spec.top_n is None or spec.x is None or data.empty or ranking.empty:
        return data

    ranked = _sort_frame(
        ranking,
        x_column=spec.x,
        value_column=VALUE_COLUMN,
        color_column=None,
        sort="y_desc",
    )
    selected = ranked.head(spec.top_n)[spec.x].tolist()
    context.categories_excluded = len(ranked) - len(selected)
    keep = _isin_include_na(data[spec.x], selected)
    return data.loc[keep].copy(deep=True)


def _warn_plot_precision(series: pd.Series, context: _Context) -> None:
    """Document float64 plotting limitations without converting stored values."""
    from decimal import Decimal

    non_null = series.dropna()
    if non_null.empty:
        return
    has_decimal = non_null.map(lambda value: isinstance(value, Decimal)).any()
    large_int = False
    if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
        try:
            numeric = pd.to_numeric(non_null, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
            large_int = bool(np.nanmax(np.abs(numeric)) > 2**53)
        except (TypeError, ValueError, OverflowError):
            large_int = False
    if not (has_decimal or large_int):
        return
    _add_warning_once(
        context.warnings,
        (
            "Plotly renders numeric values as 64-bit floats; high-precision Decimal "
            "or very large integer values may be rounded in the chart. The prepared "
            "data and CSV exports preserve the original source values."
        ),
    )


def _prepare_raw_metric(
    working: pd.DataFrame,
    spec: ChartSpec,
    context: _Context,
    *,
    is_donut: bool,
) -> tuple[pd.DataFrame, int, pd.DataFrame]:
    """Plot existing numeric values directly, without grouping or aggregation.

    The original row order is preserved when ``sort='none'``. Original column
    dtypes and values (including Decimal and nullable integers) are kept in the
    prepared data; any float conversion for Plotly happens only in the renderer.
    """
    if spec.y is None:
        raise ValueError("Raw value mode requires a numeric 'y' column.")
    frame = working
    group_columns = [spec.x] if spec.x else []
    color_column = spec.color if spec.color and not is_donut else None
    if color_column:
        group_columns.append(color_column)

    missing_group_rows = int(frame[group_columns].isna().any(axis=1).sum()) if group_columns else 0
    if not spec.include_missing_groups and missing_group_rows:
        frame = frame.loc[~frame[group_columns].isna().any(axis=1)].copy(deep=True)
        context.add_missing("grouping", missing_group_rows)
    elif missing_group_rows:
        context.warnings.append(
            f"Retained {missing_group_rows} row(s) with missing grouping values as their own group."
        )

    rows_used = len(frame)
    metric_missing = int(frame[spec.y].isna().sum())
    if metric_missing:
        _add_warning_once(
            context.warnings,
            (
                f"Metric column '{spec.y}' has {metric_missing} missing value(s); "
                "missing values are not replaced with zero."
            ),
        )
    _warn_plot_precision(frame[spec.y], context)

    columns = list(dict.fromkeys([
        column for column in (spec.x, spec.y, color_column) if column
    ]))
    data = frame[columns].copy(deep=True)
    data[VALUE_COLUMN] = frame[spec.y].copy(deep=True)
    if is_donut:
        _validate_donut_values(data, spec, context)

    if spec.sort != "none":
        data = _sort_frame(
            data,
            x_column=spec.x or "",
            value_column=VALUE_COLUMN,
            color_column=color_column,
            sort=spec.sort,
            preserve_order_when_none=True,
        )
    else:
        data = data.reset_index(drop=True)
    return data, rows_used, data


def _prepare_aggregated(
    working: pd.DataFrame,
    spec: ChartSpec,
    context: _Context,
    *,
    is_donut: bool,
) -> tuple[pd.DataFrame, int, pd.DataFrame]:
    """Prepare bar/donut charts. Returns (data, rows_used, overall_ranking)."""
    frame = working
    group_columns = [spec.x] if spec.x else []
    if spec.color and not is_donut:
        group_columns.append(spec.color)
    if is_donut and spec.color:
        context.warnings.append(
            "Donut preparation uses 'x' as slice labels; 'color' is ignored."
        )

    missing_group_rows = int(frame[group_columns].isna().any(axis=1).sum()) if group_columns else 0
    if not spec.include_missing_groups:
        if missing_group_rows:
            drop_mask = frame[group_columns].isna().any(axis=1)
            frame = frame.loc[~drop_mask].copy(deep=True)
            context.add_missing("grouping", missing_group_rows)
    elif missing_group_rows:
        context.warnings.append(
            f"Retained {missing_group_rows} row(s) with missing grouping values as their own group."
        )

    rows_used = len(frame)
    value_column = None if spec.aggregation == "count_rows" else spec.y
    if value_column and spec.aggregation != "count_rows":
        metric_missing = int(frame[value_column].isna().sum())
        if metric_missing:
            _add_warning_once(
                context.warnings,
                (
                    f"Metric column '{value_column}' has {metric_missing} missing value(s); "
                    "aggregations follow explicit pandas semantics and do not treat them as zero."
                ),
            )

    data = apply_aggregation(
        frame,
        group_by=group_columns,
        value_column=value_column,
        aggregation=spec.aggregation or "count_rows",
    )
    ranking = apply_aggregation(
        frame,
        group_by=[spec.x] if spec.x else [],
        value_column=value_column,
        aggregation=spec.aggregation or "count_rows",
    )

    if is_donut:
        _validate_donut_values(ranking, spec, context)

    if spec.top_n is not None:
        total_before = float(pd.to_numeric(ranking[VALUE_COLUMN], errors="coerce").sum())
        data = _apply_top_n(data, ranking=ranking, spec=spec, context=context)
        if context.categories_excluded:
            ranked = _sort_frame(
                ranking,
                x_column=spec.x or "",
                value_column=VALUE_COLUMN,
                color_column=None,
                sort="y_desc",
            )
            displayed_total = float(
                pd.to_numeric(ranked.head(spec.top_n)[VALUE_COLUMN], errors="coerce").sum()
            )
            message = (
                f"Top N displays {displayed_total:,.2f} of {total_before:,.2f} total "
                f"across {spec.top_n} of {len(ranked)} x categories; "
                f"{context.categories_excluded} categories were excluded."
            )
            if is_donut:
                message += " Donut percentages are based on the displayed total only."
            context.warnings.append(message)

    data = _sort_frame(
        data,
        x_column=spec.x or "",
        value_column=VALUE_COLUMN,
        color_column=spec.color if not is_donut else None,
        sort=spec.sort,
    )
    return data, rows_used, ranking


def _validate_donut_values(ranking: pd.DataFrame, spec: ChartSpec, context: _Context) -> None:
    """Reject negative/zero-total donut distributions before Top N truncation."""
    if ranking.empty:
        raise ValueError("Donut chart has no data to display.")

    numeric = pd.to_numeric(ranking[VALUE_COLUMN], errors="coerce")
    negative_count = int((numeric < 0).sum())
    if negative_count:
        raise ValueError(
            f"Donut chart cannot display {negative_count} negative aggregated slice value(s). "
            "Negative values were not excluded or converted to absolute values."
        )

    total = float(numeric.sum())
    if not np.isfinite(total) or total == 0:
        raise ValueError(
            "Donut chart has a zero total (or an undefined total) across all slices; "
            "there is nothing to display."
        )
    context.warnings.append(
        f"Donut total across all x categories is {total:,.2f}."
    )


def _prepare_line(
    working: pd.DataFrame,
    spec: ChartSpec,
    context: _Context,
) -> tuple[pd.DataFrame, int]:
    frame = working
    if spec.time_grain is not None:
        date_column = spec.date_column or spec.x
        if date_column is None or date_column not in frame.columns:
            raise ValueError("Line chart time aggregation requires a valid date column.")
        frame = frame.copy(deep=True)
        frame[spec.x] = _bucket_dates(frame[date_column], spec.time_grain)

    group_columns = [spec.x] if spec.x else []
    if spec.color:
        group_columns.append(spec.color)
    value_column = None if spec.aggregation == "count_rows" else spec.y
    if value_column and spec.aggregation != "count_rows":
        metric_missing = int(frame[value_column].isna().sum())
        if metric_missing:
            _add_warning_once(
                context.warnings,
                (
                    f"Metric column '{value_column}' has {metric_missing} missing value(s); "
                    "aggregations follow explicit pandas semantics and do not treat them as zero."
                ),
            )

    missing_group_rows = int(frame[group_columns].isna().any(axis=1).sum()) if group_columns else 0
    if not spec.include_missing_groups and missing_group_rows:
        frame = frame.loc[~frame[group_columns].isna().any(axis=1)].copy(deep=True)
        context.add_missing("grouping", missing_group_rows)
    elif missing_group_rows:
        context.warnings.append(
            f"Retained {missing_group_rows} row(s) with missing grouping values as their own group."
        )

    rows_used = len(frame)
    data = apply_aggregation(
        frame,
        group_by=group_columns,
        value_column=value_column,
        aggregation=spec.aggregation or "count_rows",
    )
    sort = "x_asc" if spec.time_grain is not None else spec.sort
    data = _sort_frame(
        data,
        x_column=spec.x or "",
        value_column=VALUE_COLUMN,
        color_column=spec.color,
        sort=sort,
    )
    return data, rows_used


def _prepare_raw_plot(
    working: pd.DataFrame,
    spec: ChartSpec,
    context: _Context,
) -> tuple[pd.DataFrame, int]:
    if spec.chart_type == "histogram":
        required = [spec.x] if spec.x else []
        group_columns = [spec.color] if spec.color else []
        key = "plot:x"
    elif spec.chart_type == "scatter":
        required = [column for column in (spec.x, spec.y) if column]
        group_columns = [spec.color] if spec.color else []
        key = "plot:x_and_y"
    else:  # box
        # 'x' is a categorical grouping field for box plots; only 'y' is a
        # required numeric measurement.
        required = [spec.y] if spec.y else []
        group_columns = [column for column in (spec.x, spec.color) if column]
        key = "plot:y"

    # Copy before extending: aliasing this list would silently turn grouping
    # columns into required numeric fields.
    columns = list(required) + list(group_columns)

    valid = pd.Series(True, index=working.index)
    for column in required:
        valid &= working[column].notna()
    context.add_missing(key, int((~valid).sum()))
    valid = _apply_raw_grouping_policy(
        working,
        group_columns,
        valid,
        spec.include_missing_groups,
        context,
    )

    data = working.loc[valid, list(dict.fromkeys(columns))].copy(deep=True)
    return data.reset_index(drop=True), len(data)


def _apply_raw_grouping_policy(
    working: pd.DataFrame,
    group_columns: list[str],
    valid: pd.Series,
    include_missing_groups: bool,
    context: _Context,
) -> pd.Series:
    """Apply missing-group policy to raw plots without touching numeric validity."""
    if not group_columns:
        return valid

    missing_mask = pd.Series(False, index=working.index)
    for column in group_columns:
        missing_mask |= working[column].isna()
    missing_mask &= valid
    missing_rows = int(missing_mask.sum())
    if not missing_rows:
        return valid

    labels = ", ".join(f"'{column}'" for column in group_columns)
    if include_missing_groups:
        context.warnings.append(
            f"Retained {missing_rows} row(s) with missing grouping value(s) in "
            f"{labels} as their own group."
        )
        return valid

    for column in group_columns:
        column_count = int((working[column].isna() & valid).sum())
        if column_count:
            context.add_missing(f"grouping:{column}", column_count)
    context.warnings.append(
        f"Excluded {missing_rows} row(s) with missing grouping value(s) in {labels}."
    )
    return valid & ~missing_mask


def _prepare_correlation(
    working: pd.DataFrame,
    spec: ChartSpec,
    context: _Context,
) -> tuple[pd.DataFrame, int]:
    columns = list(spec.columns)
    frame = working[columns].copy(deep=True)

    for column in columns:
        if frame[column].nunique(dropna=True) <= 1:
            context.warnings.append(
                f"Column '{column}' is constant; correlations involving it are undefined (NaN)."
            )

    for position, first in enumerate(columns):
        for second in columns[position + 1 :]:
            pairs = frame[[first, second]].dropna()
            if len(pairs) < 2:
                context.warnings.append(
                    f"Columns '{first}' and '{second}' have fewer than two paired observations; "
                    "their correlation is undefined (NaN)."
                )

    matrix = frame.corr(method="pearson", min_periods=2)
    matrix = matrix.reindex(index=columns, columns=columns)
    if matrix.isna().any().any():
        context.warnings.append(
            "Undefined correlations remain NaN; they were not replaced with zero."
        )

    data = matrix.reset_index().rename(columns={"index": "column"})
    return data, len(frame)


def _duplicate_counts(
    df: pd.DataFrame,
    working: pd.DataFrame,
    spec: ChartSpec,
    dataset_metadata: dict[str, Any] | None,
) -> tuple[int, int, str, str | None]:
    """Return dataset/remaining duplicate counts and an informational notice.

    Existing ``get_dataset_metadata`` output is reused when it contains a valid
    ``duplicate_rows`` value. A full-frame duplicate scan happens only when that
    metadata is absent; a filtered frame is scanned separately because filtering
    can change the duplicate count.
    """
    metadata_count: int | None = None
    if isinstance(dataset_metadata, dict):
        value = dataset_metadata.get("duplicate_rows")
        if (
            isinstance(value, (int, np.integer))
            and not isinstance(value, bool)
            and value >= 0
        ):
            metadata_count = int(value)

    source = "metadata" if metadata_count is not None else "computed"
    dataset_count = metadata_count if metadata_count is not None else count_duplicate_rows(df)

    filtered = bool(spec.filters) or len(working) != len(df)
    remaining_count = count_duplicate_rows(working) if filtered else dataset_count

    notice: str | None = None
    if dataset_count or remaining_count:
        notice = (
            f"Dataset contains {dataset_count} fully duplicated row(s); "
            f"{remaining_count} remain in the chart input after filtering. "
            "Duplicates were retained."
        )
    return dataset_count, remaining_count, source, notice


def prepare_chart_data(
    df: pd.DataFrame,
    spec: ChartSpec | dict[str, Any],
    *,
    dataset_metadata: dict[str, Any] | None = None,
) -> PreparedChartData:
    """Validate and prepare chart-ready data from a specification.

    Args:
        df: Source DataFrame. It is never modified.
        spec: ``ChartSpec`` instance or JSON-compatible dict.
        dataset_metadata: Optional existing ``get_dataset_metadata`` output. Its
            ``duplicate_rows`` value is reused to avoid a full-frame duplicate
            calculation on every chart render.

    Returns:
        ``PreparedChartData`` with chart-ready data, the applied (normalized)
        specification, and a transparent preparation report.

    Raises:
        TypeError: If inputs have invalid runtime types.
        ValueError: If the spec is invalid, dates cannot be converted under the
            selected policy, or a donut distribution is invalid.
    """
    validation = validate_chart_spec(spec, df)
    if not validation.ok:
        details = "; ".join(issue.message for issue in validation.errors)
        raise ValueError(f"Invalid chart specification: {details}")

    if isinstance(spec, ChartSpec):
        spec_obj = replace(spec)
    else:
        spec_obj = ChartSpec.from_dict(spec)

    warnings = [issue.message for issue in validation.warnings]
    source_name: str | None = None
    source_truncated = False
    source_row_limit: int | None = None
    if isinstance(dataset_metadata, dict):
        raw_name = dataset_metadata.get("source_name")
        if isinstance(raw_name, str) and raw_name:
            source_name = raw_name
        source_truncated = dataset_metadata.get("source_truncated") is True
        raw_limit = dataset_metadata.get("source_row_limit")
        if isinstance(raw_limit, (int, np.integer)) and not isinstance(raw_limit, bool):
            source_row_limit = int(raw_limit)
    if source_truncated:
        _add_warning_once(warnings, TRUNCATED_SOURCE_WARNING)

    spec_obj = _apply_defaults(spec_obj, existing_warnings=warnings)
    if spec_obj.time_grain is not None and spec_obj.sort not in {"x_asc", "none"}:
        _add_warning_once(
            warnings,
            "Time-series results are sorted chronologically by x.",
        )
        spec_obj = replace(spec_obj, sort="x_asc")

    context = _Context(warnings=warnings)
    rows_input = len(df)
    working = df.copy(deep=True)
    working = _clean_infinities(working, spec_obj, context)
    working, invalid_dates_dropped = _convert_explicit_date_column(
        working, spec_obj, context
    )
    rows_before_filters = len(working)

    working, filter_summary = apply_filters(working, spec_obj.filters)
    rows_after_filters = filter_summary.rows_after

    dataset_duplicates, remaining_duplicates, duplicate_source, duplicate_notice = (
        _duplicate_counts(df, working, spec_obj, dataset_metadata)
    )

    if rows_after_filters == 0:
        context.warnings.append("No rows remain after filters; chart data is empty.")

    if spec_obj.chart_type in {"bar", "donut"}:
        if spec_obj.aggregation == "none":
            data, rows_used, _ = _prepare_raw_metric(
                working,
                spec_obj,
                context,
                is_donut=spec_obj.chart_type == "donut",
            )
        else:
            data, rows_used, _ = _prepare_aggregated(
                working,
                spec_obj,
                context,
                is_donut=spec_obj.chart_type == "donut",
            )
    elif spec_obj.chart_type == "line":
        if spec_obj.aggregation == "none":
            data, rows_used, _ = _prepare_raw_metric(
                working,
                spec_obj,
                context,
                is_donut=False,
            )
        else:
            data, rows_used = _prepare_line(working, spec_obj, context)
    elif spec_obj.chart_type in {"histogram", "scatter", "box"}:
        data, rows_used = _prepare_raw_plot(working, spec_obj, context)
    elif spec_obj.chart_type == "correlation_heatmap":
        data, rows_used = _prepare_correlation(working, spec_obj, context)
    else:  # pragma: no cover - validation guards this.
        raise ValueError(f"Unsupported chart type: {spec_obj.chart_type}")

    report_warnings = list(context.warnings) + list(filter_summary.notes)
    # Preserve order while removing duplicates.
    report_warnings = list(dict.fromkeys(report_warnings))

    report = PreparationReport(
        rows_input=rows_input,
        rows_before_filters=rows_before_filters,
        rows_after_filters=rows_after_filters,
        rows_used=rows_used,
        rows_output=len(data),
        rows_removed_by_filters=dict(filter_summary.rows_removed_by_kind),
        rows_removed_by_filter_index=dict(filter_summary.rows_removed_by_index),
        missing_values_excluded=dict(context.missing_values_excluded),
        infinite_values_converted=dict(context.infinite_values_converted),
        invalid_dates_dropped=invalid_dates_dropped,
        categories_excluded=context.categories_excluded,
        grouping_missing_policy="include" if spec_obj.include_missing_groups else "exclude",
        dataset_duplicate_rows=dataset_duplicates,
        remaining_duplicate_rows=remaining_duplicates,
        duplicate_count_source=duplicate_source,
        duplicate_notice=duplicate_notice,
        source_name=source_name,
        source_truncated=source_truncated,
        source_row_limit=source_row_limit,
        warnings=tuple(report_warnings),
    )

    return PreparedChartData(
        data=data.reset_index(drop=True),
        applied_spec=spec_obj,
        report=report,
    )
