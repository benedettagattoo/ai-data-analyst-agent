"""Deterministic dataset inspection tools.

These tools reuse the existing public profiling and schema APIs and never return
raw dataset rows or individual categorical values.
"""

from __future__ import annotations

from numbers import Integral
from typing import Any

import pandas as pd

from ..context import AnalysisContext
from ..schemas import ToolDefinition
from ..tool_schemas import ToolError, ToolExecutionData
from src.data_loader import (
    count_duplicate_rows,
    get_dataset_metadata,
    get_descriptive_statistics,
    get_missing_values,
)
from src.sql_engine import DEFAULT_TABLE_NAME, get_schema
from src.visualization.dtypes import is_numeric_measure_series

MAX_PROFILE_COLUMNS = 100
NUMERIC_STAT_KEYS = ("count", "mean", "std", "min", "25%", "50%", "75%", "max")

DATASET_SCHEMA_DEFINITION = ToolDefinition(
    name="get_dataset_schema",
    description=(
        "Return the registered SQL table name, dataset dimensions, column names, "
        "pandas/DuckDB column types and missing-value counts. Does not return raw rows."
    ),
    parameters={
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
)

DATASET_PROFILE_DEFINITION = ToolDefinition(
    name="get_dataset_profile",
    description=(
        "Return compact dataset profiling information (dimensions, missing values, "
        "duplicate row count, numerical descriptive statistics and categorical "
        "cardinality) for all columns or an explicit list of columns. Raw rows and "
        "individual categorical values are omitted."
    ),
    parameters={
        "type": "object",
        "properties": {
            "columns": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of column names to profile; omit to profile all columns.",
                "maxItems": 500,
            }
        },
        "required": [],
        "additionalProperties": False,
    },
)


def get_dataset_schema_tool(args: dict[str, Any], context: AnalysisContext) -> ToolExecutionData:
    """Return schema metadata produced by the existing ``sql_engine.get_schema`` API."""
    schema = get_schema(context.dataset, table_name=DEFAULT_TABLE_NAME)
    return ToolExecutionData(
        data={
            "table_name": schema.table_name,
            "rows": int(schema.row_count),
            "column_count": len(schema.columns),
            "column_names": [column.name for column in schema.columns],
            "column_details": [
                {
                    "name": column.name,
                    "pandas_dtype": column.pandas_dtype,
                    "duckdb_type": column.duckdb_type,
                }
                for column in schema.columns
            ],
            "missing_values": {
                column.name: int(column.observed_missing_count) for column in schema.columns
            },
            "omitted_information": ["raw_rows", "sample_values"],
        }
    )


def get_dataset_profile_tool(args: dict[str, Any], context: AnalysisContext) -> ToolExecutionData:
    """Return compact profiling information for all or selected columns."""
    df = context.dataset
    all_columns = [str(column) for column in df.columns]
    warnings: list[str] = []

    requested = args.get("columns")
    if requested is None or requested == []:
        selected = list(all_columns)
        if requested == []:
            warnings.append("Empty columns list; profiled all dataset columns.")
    else:
        if not isinstance(requested, list) or not all(isinstance(c, str) for c in requested):
            raise ToolError("INVALID_ARGUMENT_TYPE", "columns must be a list of strings.")
        unknown = [column for column in requested if column not in df.columns]
        if unknown:
            raise ToolError(
                "UNKNOWN_COLUMN",
                f"Unknown column(s): {', '.join(unknown[:10])}.",
                {"unknown_columns": unknown[:10]},
            )
        duplicates = sorted({column for column in requested if requested.count(column) > 1})
        if duplicates:
            raise ToolError(
                "DUPLICATE_COLUMN",
                f"Duplicate requested column(s): {', '.join(duplicates[:10])}.",
            )
        selected = list(requested)

    omitted_by_selection: list[str] = []
    if len(selected) > MAX_PROFILE_COLUMNS:
        omitted_by_selection = selected[MAX_PROFILE_COLUMNS:]
        selected = selected[:MAX_PROFILE_COLUMNS]
        warnings.append(
            f"Profiled the first {MAX_PROFILE_COLUMNS} requested columns; "
            f"{len(omitted_by_selection)} column(s) were omitted to keep the response compact."
        )

    subset = df[selected]
    missing_values = get_missing_values(subset)
    metadata = context.dataset_metadata or get_dataset_metadata(df)
    duplicate_rows = _duplicate_rows(metadata, df)

    # Reuse precomputed descriptive statistics when available and covering the
    # selected columns; otherwise compute them once on the selected subset.
    statistics = context.descriptive_statistics
    if (
        not isinstance(statistics, dict)
        or any(column not in statistics for column in selected)
    ):
        statistics = get_descriptive_statistics(subset)

    numeric_statistics: dict[str, dict[str, Any]] = {}
    categorical_cardinality: dict[str, dict[str, int]] = {}
    for column in selected:
        series = subset[column]
        missing = int(missing_values.get(column, 0))
        non_null = int(len(series) - missing)
        if is_numeric_measure_series(series):
            column_stats = statistics.get(column)
            if isinstance(column_stats, dict):
                numeric_statistics[column] = {
                    key: column_stats[key]
                    for key in NUMERIC_STAT_KEYS
                    if key in column_stats
                }
            numeric_statistics[column]["missing"] = missing
        else:
            categorical_cardinality[column] = {
                "count": non_null,
                "missing": missing,
                "cardinality": int(series.nunique(dropna=True)),
            }

    omitted_info = [
        "raw_rows",
        "individual_categorical_values",
        "duplicate_row_values",
    ]
    if omitted_by_selection:
        omitted_info.append("requested_columns_beyond_limit")
    if len(numeric_statistics) + len(categorical_cardinality) < len(all_columns):
        omitted_info.append("unselected_columns")

    return ToolExecutionData(
        data={
            "dataset_id": context.dataset_id,
            "rows": int(metadata.get("rows", len(df))),
            "column_count": int(metadata.get("columns", len(all_columns))),
            "selected_columns": selected,
            "columns_omitted": [c for c in all_columns if c not in selected],
            "duplicate_rows": int(duplicate_rows),
            "duplicate_rows_scope": "full_dataset",
            "missing_values_total": int(sum(missing_values.values())),
            "missing_values": missing_values,
            "numeric_statistics": numeric_statistics,
            "categorical_cardinality": categorical_cardinality,
            "omitted_information": omitted_info,
        },
        warnings=tuple(warnings),
    )


def _duplicate_rows(metadata: dict[str, Any], df: pd.DataFrame) -> int:
    value = metadata.get("duplicate_rows")
    if isinstance(value, Integral) and not isinstance(value, bool):
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            pass
    return count_duplicate_rows(df)
