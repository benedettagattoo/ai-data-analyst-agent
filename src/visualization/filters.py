"""Declarative filtering utilities for the visualization engine.

Filters are applied to a working copy of the DataFrame before aggregation.
The original DataFrame is never modified.

Behavior notes:
- Multiple filters are combined with AND logic.
- Category comparisons preserve the native dtype of the column. Requested
  values are coerced to that dtype where possible; the column itself is not
  converted to strings.
- Category filters exclude missing values by default. This is intentional:
  missing labels should be handled explicitly through a ``missing`` filter.
- Numeric and date ranges are inclusive. Date-only upper bounds include the
  entire final calendar day.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype

from src.visualization.spec import FilterSpec


@dataclass(frozen=True, slots=True)
class FilterReport:
    """Summary of filter execution.

    Attributes:
        rows_before: Rows entering filtering.
        rows_after: Rows remaining after all filters.
        rows_removed_by_index: Rows removed by each filter position.
        rows_removed_by_kind: Rows removed grouped by filter kind.
        notes: Human-readable behavior notes, such as missing-value handling.
    """

    rows_before: int
    rows_after: int
    rows_removed_by_index: dict[int, int] = field(default_factory=dict)
    rows_removed_by_kind: dict[str, int] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


def _coerce_category_values(series: pd.Series, values: Iterable[Any]) -> list[Any]:
    """Coerce requested category values to the series' native dtype."""
    values_list = list(values)
    try:
        coerced = pd.Series(values_list, dtype=series.dtype)
        return coerced.tolist()
    except (TypeError, ValueError):
        # If coercion is impossible, compare with the raw JSON-compatible values.
        return values_list


def _mask_category(series: pd.Series, filter_spec: FilterSpec) -> pd.Series:
    values = _coerce_category_values(series, filter_spec.values or ())
    matched = series.isin(values) & series.notna()
    if filter_spec.kind == "category_include":
        return matched
    return (~matched) & series.notna()


def _mask_number_range(series: pd.Series, filter_spec: FilterSpec) -> pd.Series:
    if not is_numeric_dtype(series.dtype):
        raise TypeError(
            f"number_range filter requires a numeric column; got {series.dtype}."
        )

    mask = pd.Series(True, index=series.index)
    if filter_spec.min_value is not None:
        mask &= series >= filter_spec.min_value
    if filter_spec.max_value is not None:
        mask &= series <= filter_spec.max_value

    if filter_spec.include_missing is True:
        return mask | series.isna()
    return mask & series.notna()


def _is_date_only(value: str) -> bool:
    """Return True for an ISO date string such as 2024-12-31."""
    return len(value) == 10 and value[4] == "-" and value[7] == "-"


def _mask_date_range(series: pd.Series, filter_spec: FilterSpec) -> pd.Series:
    if not is_datetime64_any_dtype(series.dtype):
        raise TypeError(
            "date_range filter requires a datetime column; explicit date "
            "conversion must be requested in the chart specification."
        )

    mask = pd.Series(True, index=series.index)
    if filter_spec.min_value is not None:
        lower = pd.to_datetime(filter_spec.min_value, errors="raise")
        mask &= series >= lower
    if filter_spec.max_value is not None:
        upper = pd.to_datetime(filter_spec.max_value, errors="raise")
        if isinstance(filter_spec.max_value, str) and _is_date_only(filter_spec.max_value):
            # Include the whole final calendar day, independent of time precision.
            mask &= series < (upper.normalize() + pd.offsets.Day(1))
        else:
            mask &= series <= upper

    if filter_spec.include_missing is True:
        return mask | series.isna()
    return mask & series.notna()


def _mask_missing(series: pd.Series, filter_spec: FilterSpec) -> pd.Series:
    if filter_spec.missing_mode == "only_missing":
        return series.isna()
    if filter_spec.missing_mode == "only_non_missing":
        return series.notna()
    raise ValueError(f"Unsupported missing_mode: {filter_spec.missing_mode!r}.")


def _build_mask(df: pd.DataFrame, filter_spec: FilterSpec) -> pd.Series:
    if filter_spec.column not in df.columns:
        raise ValueError(f"Filter column '{filter_spec.column}' was not found.")

    series = df[filter_spec.column]
    if filter_spec.kind in {"category_include", "category_exclude"}:
        return _mask_category(series, filter_spec)
    if filter_spec.kind == "number_range":
        return _mask_number_range(series, filter_spec)
    if filter_spec.kind == "date_range":
        return _mask_date_range(series, filter_spec)
    if filter_spec.kind == "missing":
        return _mask_missing(series, filter_spec)
    raise ValueError(f"Unsupported filter kind: {filter_spec.kind!r}.")


def apply_filters(
    df: pd.DataFrame,
    filters: Iterable[FilterSpec],
) -> tuple[pd.DataFrame, FilterReport]:
    """Apply declarative filters to a working copy of ``df``.

    Args:
        df: Source DataFrame. It is not modified.
        filters: Iterable of FilterSpec objects. Applied in order; combined
            with AND logic.

    Returns:
        A tuple of ``(filtered_df, report)``.

    Raises:
        TypeError: If ``df`` is not a DataFrame or a filter has an invalid type.
        ValueError: If a filter references an unknown column or has unsupported
            options.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df must be a pandas DataFrame, got {type(df).__name__}.")

    working = df.copy(deep=True)
    rows_before = len(working)
    rows_removed_by_index: dict[int, int] = {}
    rows_removed_by_kind: dict[str, int] = {}
    notes: list[str] = []

    for index, filter_spec in enumerate(filters):
        if not isinstance(filter_spec, FilterSpec):
            raise TypeError(
                f"filters[{index}] must be a FilterSpec, got {type(filter_spec).__name__}."
            )
        before = len(working)
        mask = _build_mask(working, filter_spec)
        working = working.loc[mask].copy(deep=True)
        removed = before - len(working)
        rows_removed_by_index[index] = removed
        rows_removed_by_kind[filter_spec.kind] = (
            rows_removed_by_kind.get(filter_spec.kind, 0) + removed
        )

        if filter_spec.kind in {"category_include", "category_exclude"}:
            notes.append(
                f"filters[{index}] ({filter_spec.column}): missing category values are excluded by default."
            )
        if filter_spec.kind in {"number_range", "date_range"} and filter_spec.include_missing is True:
            notes.append(
                f"filters[{index}] ({filter_spec.column}): missing values were retained."
            )

    return working, FilterReport(
        rows_before=rows_before,
        rows_after=len(working),
        rows_removed_by_index=rows_removed_by_index,
        rows_removed_by_kind=rows_removed_by_kind,
        notes=tuple(notes),
    )


def count_infinite_values(series: pd.Series) -> int:
    """Count +/- infinity values in a numeric series without mutating it."""
    if not is_numeric_dtype(series.dtype) or series.empty:
        return 0
    numeric = pd.to_numeric(series, errors="coerce").to_numpy(
        dtype="float64", na_value=np.nan
    )
    return int(np.isinf(numeric).sum())
