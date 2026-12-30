"""Deterministic chart tool backed by the existing visualization engine.

The real Plotly figure and prepared DataFrame are stored locally in the
``AnalysisContext``. The model receives only compact chart metadata.
"""

from __future__ import annotations

from typing import Any

from ..context import ORIGINAL_DATASET_SOURCE, SQL_RESULT_SOURCE, VALID_CHART_SOURCES, AnalysisContext
from ..schemas import ToolDefinition
from ..tool_schemas import ToolError, ToolExecutionData, sanitize_text
from src.visualization import build_chart
from src.visualization.spec import (
    AGGREGATIONS,
    CHART_TYPES,
    CORR_METHODS,
    DATE_INVALID_POLICIES,
    FILTER_KINDS,
    MISSING_FILTER_MODES,
    SORT_ORDERS,
    TIME_GRAINS,
    VALUE_FORMATS,
    ChartSpec,
)
from src.visualization.prepare import TRUNCATED_SOURCE_WARNING

_FORMAT_SCHEMA = {
    "type": ["object", "null"],
    "properties": {
        "kind": {"type": "string", "enum": list(VALUE_FORMATS)},
        "precision": {"type": ["integer", "null"], "minimum": 0, "maximum": 12},
        "currency_symbol": {"type": "string", "maxLength": 16},
    },
    "additionalProperties": False,
}

# Compact advertised format: no currency_symbol (still accepted by validation).
_MODEL_FORMAT_SCHEMA = {
    "type": ["object", "null"],
    "properties": {
        "kind": {
            "type": "string",
            "enum": list(VALUE_FORMATS),
            "description": "percentage=fraction; percentage_points=already ×100.",
        },
        "precision": {"type": ["integer", "null"], "minimum": 0, "maximum": 12},
    },
    "additionalProperties": False,
}

_FILTER_SCHEMA = {
    "type": "object",
    "properties": {
        "column": {"type": "string"},
        "kind": {"type": "string", "enum": list(FILTER_KINDS)},
        "values": {"type": ["array", "null"], "maxItems": 200},
        "min_value": {"type": ["number", "string", "null"]},
        "max_value": {"type": ["number", "string", "null"]},
        "include_missing": {"type": ["boolean", "null"]},
        "missing_mode": {
            "type": ["string", "null"],
            "enum": [*MISSING_FILTER_MODES, None],
        },
    },
    "required": ["column", "kind"],
    "additionalProperties": False,
}

CHART_SPEC_PROPERTIES: dict[str, Any] = {
    "chart_type": {"type": "string", "enum": list(CHART_TYPES)},
    "x": {"type": ["string", "null"]},
    "y": {"type": ["string", "null"]},
    "color": {"type": ["string", "null"]},
    "aggregation": {"type": ["string", "null"], "enum": [*AGGREGATIONS, None]},
    "filters": {"type": "array", "items": _FILTER_SCHEMA, "maxItems": 20},
    "sort": {"type": "string", "enum": list(SORT_ORDERS)},
    "top_n": {"type": ["integer", "null"], "minimum": 1},
    "title": {"type": ["string", "null"], "maxLength": 200},
    "time_grain": {"type": ["string", "null"], "enum": [*TIME_GRAINS, None]},
    "date_column": {"type": ["string", "null"]},
    "bins": {"type": ["integer", "null"], "minimum": 1},
    "columns": {"type": "array", "items": {"type": "string"}, "maxItems": 100},
    "corr_method": {"type": "string", "enum": list(CORR_METHODS)},
    "convert_dates": {"type": "boolean"},
    "date_invalid_policy": {"type": "string", "enum": list(DATE_INVALID_POLICIES)},
    "include_missing_groups": {"type": "boolean"},
    "value_format": _FORMAT_SCHEMA,
    "x_format": _FORMAT_SCHEMA,
    "y_format": _FORMAT_SCHEMA,
}

_FULL_CREATE_CHART_PARAMETERS = {
    "type": "object",
    "properties": {
        "source": {"type": "string", "enum": list(VALID_CHART_SOURCES)},
        "sql_result_id": {"type": ["string", "null"]},
        "chart_spec": {
            "type": "object",
            "properties": CHART_SPEC_PROPERTIES,
            "required": ["chart_type"],
            "additionalProperties": False,
        },
    },
    "required": ["source", "chart_spec"],
    "additionalProperties": False,
}

# Model-facing compact schema: common analytical options. Validation still uses
# the full ChartSpec schema (``validation_parameters``) so advanced options
# (filters, date handling, bins, correlation, etc.) remain fully supported and
# strictly validated when supplied.
CREATE_CHART_DEFINITION = ToolDefinition(
    name="create_chart",
    description=(
        "Render a Plotly chart from 'original_dataset' or an execute_sql result_id; "
        "use aggregation='none' for aggregated SQL metrics."
    ),
    parameters={
        "type": "object",
        "properties": {
            "source": {"type": "string", "enum": list(VALID_CHART_SOURCES)},
            "sql_result_id": {"type": "string"},
            "chart_spec": {
                "type": "object",
                "properties": {
                    "chart_type": CHART_SPEC_PROPERTIES["chart_type"],
                    "x": CHART_SPEC_PROPERTIES["x"],
                    "y": CHART_SPEC_PROPERTIES["y"],
                    "color": CHART_SPEC_PROPERTIES["color"],
                    "aggregation": CHART_SPEC_PROPERTIES["aggregation"],
                    "title": CHART_SPEC_PROPERTIES["title"],
                    "sort": CHART_SPEC_PROPERTIES["sort"],
                    "top_n": CHART_SPEC_PROPERTIES["top_n"],
                    "value_format": _MODEL_FORMAT_SCHEMA,
                    "x_format": _MODEL_FORMAT_SCHEMA,
                    "y_format": _MODEL_FORMAT_SCHEMA,
                },
                "required": ["chart_type"],
                "additionalProperties": False,
            },
        },
        "required": ["source", "chart_spec"],
        "additionalProperties": False,
    },
    validation_parameters=_FULL_CREATE_CHART_PARAMETERS,
)


def create_chart_tool(args: dict[str, Any], context: AnalysisContext) -> ToolExecutionData:
    """Prepare and render a real Plotly figure, storing it locally in ``context``."""
    source = args.get("source")
    if source not in VALID_CHART_SOURCES:
        raise ToolError("INVALID_SOURCE", "source must be 'original_dataset' or 'sql_result'.")
    spec_dict = args.get("chart_spec")
    if not isinstance(spec_dict, dict):
        raise ToolError("INVALID_ARGUMENT_TYPE", "chart_spec must be an object.")

    result_id = args.get("sql_result_id")
    if source == ORIGINAL_DATASET_SOURCE and result_id is not None:
        raise ToolError(
            "UNEXPECTED_ARGUMENT",
            "sql_result_id is only valid when source='sql_result'.",
        )
    if source == SQL_RESULT_SOURCE:
        if not isinstance(result_id, str) or not result_id:
            raise ToolError(
                "MISSING_RESULT_ID",
                "source='sql_result' requires the result_id returned by execute_sql.",
            )
        result = context.get_sql_result(result_id)
        df = result.dataframe
        if df is None:
            raise ToolError("EMPTY_SQL_RESULT", "The stored SQL result has no data to chart.")
        # Independent SQL metadata: never reuse the original dataset's metadata.
        metadata: dict[str, Any] | None = {
            "source_name": "sql_result",
            "source_truncated": bool(result.truncated),
            "source_row_limit": result.limit_applied,
        }
        source_id = result_id
    else:
        df = context.dataset
        metadata = context.dataset_metadata
        source_id = context.dataset_id

    try:
        spec = ChartSpec.from_dict(spec_dict)
        figure, prepared = build_chart(df, spec, dataset_metadata=metadata)
    except (TypeError, ValueError) as exc:
        raise ToolError("INVALID_CHART_SPEC", sanitize_text(str(exc))) from None

    warnings = [sanitize_text(text, max_length=400) for text in prepared.report.warnings]
    chart_id, eviction_warnings = context.add_chart_artifact(
        source=source,
        source_id=source_id,
        spec=prepared.applied_spec,
        figure=figure,
        prepared=prepared,
        warnings=tuple(warnings),
    )
    warnings.extend(eviction_warnings)
    if prepared.report.source_truncated and TRUNCATED_SOURCE_WARNING not in warnings:
        warnings.append(TRUNCATED_SOURCE_WARNING)

    title = None
    layout_title = figure.layout.title
    if layout_title is not None:
        raw_title = layout_title.text
        if isinstance(raw_title, str) and raw_title:
            title = raw_title
    title = title or prepared.applied_spec.title

    selected_columns: dict[str, Any] = {}
    applied = prepared.applied_spec
    for name, value in (
        ("x", applied.x),
        ("y", applied.y),
        ("color", applied.color),
        ("date_column", applied.date_column),
    ):
        if isinstance(value, str) and value:
            selected_columns[name] = value
    if applied.columns:
        selected_columns["columns"] = list(applied.columns)

    artifact_refs = {"chart_id": chart_id}
    if source == SQL_RESULT_SOURCE and result_id:
        artifact_refs["result_id"] = result_id

    return ToolExecutionData(
        data={
            "chart_id": chart_id,
            "chart_type": applied.chart_type,
            "title": title,
            "source": source,
            "source_id": source_id,
            "selected_columns": selected_columns,
            "plotted_row_count": int(len(prepared.data)),
            "preparation_warnings": warnings,
            "truncation": {
                "source_truncated": bool(prepared.report.source_truncated),
                "source_row_limit": prepared.report.source_row_limit,
                "preview_truncated": False,
                "rows_input": int(prepared.report.rows_input),
                "rows_used": int(prepared.report.rows_used),
                "rows_output": int(prepared.report.rows_output),
                "categories_excluded": int(prepared.report.categories_excluded),
            },
            "artifact_storage": "local_context_only",
        },
        warnings=tuple(warnings),
        artifact_refs=artifact_refs,
    )
