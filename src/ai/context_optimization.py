"""Token-efficient, evidence-preserving provider request construction.

Tool definitions and model-facing tool messages are reduced only in clearly
determined phases or by removing duplicated metadata. All numerical evidence,
completeness/truncation metadata, identifiers and warning text are preserved.
Nothing here inspects the user question for keywords or executes tools.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .schemas import ToolDefinition
from .tool_schemas import compact_json

# One-shot inspection tools: once a successful result is already in the run's
# conversation, advertising them again is unnecessary. Never disable SQL,
# charting or error recovery based on the question or a guessed phase.
ONE_SHOT_INSPECTION_TOOLS = frozenset({"get_dataset_schema", "get_dataset_profile"})


def select_tools(
    definitions: Sequence[ToolDefinition],
    *,
    completed_tools: frozenset[str] | set[str],
) -> tuple[ToolDefinition, ...]:
    """Advertise only analytical tools still needed in the observed phase."""
    obsolete = ONE_SHOT_INSPECTION_TOOLS.intersection(completed_tools)
    return tuple(definition for definition in definitions if definition.name not in obsolete)


def _compact_schema_data(data: dict[str, Any]) -> dict[str, Any]:
    """Replace duplicated column_details with a compact SQL type mapping."""
    compact = dict(data)
    details = data.get("column_details")
    if isinstance(details, list):
        types: dict[str, str] = {}
        for item in details:
            if isinstance(item, Mapping):
                name = item.get("name")
                dtype = item.get("duckdb_type") or item.get("pandas_dtype")
                if isinstance(name, str) and name and isinstance(dtype, str) and dtype:
                    types[name] = dtype
        if types:
            compact.pop("column_details", None)
            compact["column_types"] = types
    if not compact.get("omitted_information"):
        compact.pop("omitted_information", None)
    return compact


def _compact_sql_data(data: dict[str, Any], *, include_dataset_metadata: bool) -> dict[str, Any]:
    """Keep exact previews and completeness fields; drop repeated dataset metadata."""
    compact = dict(data)
    compact.pop("execution_duration_seconds", None)
    if not compact.get("omitted_information"):
        compact.pop("omitted_information", None)
    if not include_dataset_metadata:
        compact.pop("dataset_rows", None)
        compact.pop("dataset_quality", None)
    return compact


def _compact_chart_data(data: dict[str, Any]) -> dict[str, Any]:
    """Return a compact chart confirmation with the resolved configuration."""
    compact: dict[str, Any] = {}
    for key in ("chart_id", "chart_type", "title", "source", "source_id", "resolved_config", "reuse_notice"):
        if key in data:
            compact[key] = data[key]
    if not compact.get("resolved_config") and "plotted_row_count" in data:
        compact["plotted_row_count"] = data["plotted_row_count"]
    truncation = data.get("truncation")
    if isinstance(truncation, Mapping):
        meaningful = any(
            truncation.get(key)
            for key in ("source_truncated", "preview_truncated", "categories_excluded")
        ) or (
            truncation.get("rows_input") != truncation.get("rows_used")
            or truncation.get("rows_used") != truncation.get("rows_output")
        )
        if meaningful:
            compact["truncation"] = dict(truncation)
        elif data.get("preparation_warnings"):
            compact["truncation"] = {"rows_output": truncation.get("rows_output")}
    return compact


def _compact_data(data: Any, *, tool_name: Any, include_dataset_metadata: bool) -> Any:
    if not isinstance(data, dict):
        return data
    if tool_name == "get_dataset_schema":
        return _compact_schema_data(data)
    if tool_name == "execute_sql":
        return _compact_sql_data(data, include_dataset_metadata=include_dataset_metadata)
    if tool_name == "create_chart":
        return _compact_chart_data(data)
    compact = dict(data)
    if not compact.get("omitted_information"):
        compact.pop("omitted_information", None)
    if not compact.get("columns_omitted"):
        compact.pop("columns_omitted", None)
    return compact


def compact_tool_message(
    payload: Mapping[str, Any],
    *,
    include_dataset_metadata: bool = True,
) -> str:
    """Serialize a budget-enforced ``ToolResult.to_dict()`` for the model.

    Operational timing and empty/null metadata are omitted; numerical evidence,
    identifiers, associations, warnings and completeness fields stay intact.
    """
    message = dict(payload)
    message.pop("duration", None)
    # ``truncated`` and ``warnings`` are always retained so completeness checks
    # can distinguish a compact success from a deterministically truncated one.
    for key in ("error", "omitted", "artifact_refs"):
        if not message.get(key):
            message.pop(key, None)
    message.setdefault("warnings", [])
    message.setdefault("truncated", False)
    message["data"] = _compact_data(
        message.get("data"),
        tool_name=message.get("tool_name"),
        include_dataset_metadata=include_dataset_metadata,
    )
    return compact_json(message)
