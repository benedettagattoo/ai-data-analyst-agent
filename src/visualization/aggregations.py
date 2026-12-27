"""Pandas-backed aggregation helpers for the visualization engine.

All functions are intentionally explicit: supported aggregations are listed,
not generated from user input. No evaluation or dynamic code execution is used.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from src.visualization.spec import AGGREGATE_FUNCTIONS

VALUE_COLUMN = "value"


def supported_aggregations() -> tuple[str, ...]:
    """Return the supported aggregation function names.

    ``aggregation='none'`` is a non-aggregated plotting mode handled by
    ``prepare_chart_data`` and is intentionally not a groupby reduction.
    """
    return AGGREGATE_FUNCTIONS


def _validate_arguments(
    df: pd.DataFrame,
    *,
    group_by: Sequence[str],
    value_column: str | None,
    aggregation: str,
) -> list[str]:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df must be a pandas DataFrame, got {type(df).__name__}.")
    if aggregation not in AGGREGATE_FUNCTIONS:
        raise ValueError(
            f"Unsupported aggregation {aggregation!r}. "
            f"Supported: {', '.join(AGGREGATE_FUNCTIONS)}."
        )

    groups = list(group_by)
    for column in groups:
        if column not in df.columns:
            raise ValueError(f"Group column '{column}' was not found.")

    if aggregation != "count_rows" and value_column is None:
        raise ValueError(f"Aggregation '{aggregation}' requires a value_column.")
    if value_column is not None and value_column not in df.columns:
        raise ValueError(f"Value column '{value_column}' was not found.")
    return groups


def apply_aggregation(
    df: pd.DataFrame,
    *,
    group_by: Sequence[str],
    value_column: str | None,
    aggregation: str,
) -> pd.DataFrame:
    """Aggregate rows using an explicit, supported aggregation.

    Args:
        df: Working DataFrame. It is not modified.
        group_by: Columns to group by. An empty sequence produces one result row.
        value_column: Column to aggregate. Not required for ``count_rows``.
        aggregation: One of the names in :func:`supported_aggregations`.

    Returns:
        A DataFrame with the grouping columns plus a ``value`` column.

    Statistical rules:
        - ``count_rows`` uses ``groupby.size()``.
        - ``count_non_null`` uses ``groupby.count()``.
        - ``nunique`` excludes missing target values.
        - ``sum`` uses ``min_count=1`` so all-missing groups remain NaN.
    """
    groups = _validate_arguments(
        df,
        group_by=group_by,
        value_column=value_column,
        aggregation=aggregation,
    )
    output_columns = [*groups, VALUE_COLUMN]

    if not groups:
        series = df[value_column] if value_column is not None else None
        value = _aggregate_ungrouped(df, series, aggregation)
        return pd.DataFrame({VALUE_COLUMN: [value]})[output_columns]

    if df.empty:
        return pd.DataFrame(columns=output_columns)

    grouped = df.groupby(groups, dropna=False, sort=False, observed=True)

    if aggregation == "count_rows":
        result = grouped.size().reset_index(name=VALUE_COLUMN)
    elif aggregation == "count_non_null":
        result = grouped[value_column].count().reset_index(name=VALUE_COLUMN)
    elif aggregation == "nunique":
        result = grouped[value_column].nunique(dropna=True).reset_index(name=VALUE_COLUMN)
    elif aggregation == "sum":
        result = grouped[value_column].sum(min_count=1).reset_index(name=VALUE_COLUMN)
    elif aggregation == "mean":
        result = grouped[value_column].mean().reset_index(name=VALUE_COLUMN)
    elif aggregation == "median":
        result = grouped[value_column].median().reset_index(name=VALUE_COLUMN)
    elif aggregation == "min":
        result = grouped[value_column].min().reset_index(name=VALUE_COLUMN)
    elif aggregation == "max":
        result = grouped[value_column].max().reset_index(name=VALUE_COLUMN)
    else:  # pragma: no cover - guarded by _validate_arguments.
        raise ValueError(f"Unsupported aggregation {aggregation!r}.")

    return result[output_columns]


def _aggregate_ungrouped(
    df: pd.DataFrame,
    series: pd.Series | None,
    aggregation: str,
) -> float | int:
    if aggregation == "count_rows":
        return len(df)
    assert series is not None
    if aggregation == "count_non_null":
        return int(series.count())
    if aggregation == "nunique":
        return int(series.nunique(dropna=True))
    if aggregation == "sum":
        return series.sum(min_count=1)
    if aggregation == "mean":
        return series.mean()
    if aggregation == "median":
        return series.median()
    if aggregation == "min":
        return series.min()
    if aggregation == "max":
        return series.max()
    raise ValueError(f"Unsupported aggregation {aggregation!r}.")
