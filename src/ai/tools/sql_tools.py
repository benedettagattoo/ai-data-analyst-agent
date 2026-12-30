"""Deterministic SQL tool backed exclusively by the existing SQL engine.

Execution limits are trusted application configuration, never model arguments.
Full permitted result frames stay in the local ``AnalysisContext`` for chart
generation; only a compact, JSON-safe preview is returned to the model.
"""

from __future__ import annotations

from numbers import Integral
from typing import Any

from ..context import AnalysisContext
from ..schemas import ToolDefinition
from ..tool_schemas import ToolError, ToolExecutionData, sanitize_text
from src.data_loader import count_duplicate_rows
from src.sql_engine import (
    DEFAULT_TABLE_NAME,
    SqlQueryRequest,
    execute_query,
)

AI_SQL_MAX_ROWS = 100
AI_SQL_TIMEOUT_SECONDS = 5.0
AI_SQL_PREVIEW_ROWS = 20

EXECUTE_SQL_DEFINITION = ToolDefinition(
    name="execute_sql",
    description=(
        "Run one read-only SELECT on 'dataset'; return result_id, completeness "
        "metadata and a compact preview. Full result stays local for charting."
    ),
    parameters={
        "type": "object",
        "properties": {
            "sql": {"type": "string", "minLength": 1, "maxLength": 20000}
        },
        "required": ["sql"],
        "additionalProperties": False,
    },
)


def execute_sql_tool(
    args: dict[str, Any],
    context: AnalysisContext,
    *,
    max_rows: int = AI_SQL_MAX_ROWS,
    timeout_seconds: float = AI_SQL_TIMEOUT_SECONDS,
    preview_rows: int = AI_SQL_PREVIEW_ROWS,
) -> ToolExecutionData:
    """Run ``SqlQueryRequest`` through ``src.sql_engine.execute_query``."""
    sql = args.get("sql")
    if not isinstance(sql, str):
        raise ToolError("INVALID_ARGUMENT_TYPE", "sql must be a string.")
    if not sql.strip():
        raise ToolError("EMPTY_QUERY", "Enter a SQL query to run.")

    request = SqlQueryRequest(
        sql=sql,
        max_rows=max_rows,
        timeout_seconds=timeout_seconds,
    )
    # Always route through the public worker-isolated SQL engine; never create a
    # separate DuckDB connection here and never weaken engine restrictions.
    result = execute_query(context.dataset, request, table_name=DEFAULT_TABLE_NAME)

    if not result.ok:
        error = result.error
        code = error.code if error is not None and isinstance(error.code, str) else "SQL_ERROR"
        message = (
            error.message
            if error is not None and isinstance(error.message, str)
            else "SQL query could not be executed."
        )
        details = error.details if error is not None and isinstance(error.details, dict) else None
        raise ToolError(code, message, details) from None

    df = result.dataframe
    if df is None:
        raise ToolError("SQL_ERROR", "SQL query returned no result data.")

    preview_payload = result.to_dict(include_rows=True, row_limit=preview_rows)
    preview = preview_payload.get("rows") or []
    warnings = [sanitize_engine_warning(text) for text in result.warnings]
    if result.truncated:
        warnings.append(
            f"SQL result was truncated by the engine at {result.limit_applied} rows; "
            "the query was not re-run with a higher limit."
        )
    if result.row_count > len(preview):
        warnings.append(
            f"Model-facing preview shows {len(preview)} of {result.row_count} rows; "
            "the full permitted result is stored locally for chart generation."
        )
    result_id = context.record_sql_result(result, warnings=warnings)
    warnings = [sanitize_text(text, max_length=400) for text in warnings]

    data: dict[str, Any] = {
        "executed_sql": result.sql,
        "result_id": result_id,
        "returned_row_count": int(result.row_count),
        "columns": list(result.columns),
        "column_types": {
            str(column): str(df[column].dtype)
            for column in result.columns
            if column in df.columns
        },
        "preview_rows": preview,
        "preview_row_count": len(preview),
        "preview_limit": int(preview_rows),
        "execution_duration_seconds": round(result.execution_ms / 1000.0, 6),
        "engine_truncated": bool(result.truncated),
        "preview_truncated": bool(result.row_count > len(preview)),
        "limit_applied": result.limit_applied,
        "omitted_information": (
            ["rows_beyond_preview_limit"] if result.row_count > len(preview) else []
        ),
        **_completeness_fields(result, len(preview)),
    }
    metadata = context.dataset_metadata if isinstance(context.dataset_metadata, dict) else {}
    dataset_rows = metadata.get("rows")
    if not isinstance(dataset_rows, Integral) or isinstance(dataset_rows, bool):
        dataset_rows = len(context.dataset)
    data["dataset_rows"] = max(0, int(dataset_rows))
    duplicate_rows = metadata.get("duplicate_rows")
    if not isinstance(duplicate_rows, Integral) or isinstance(duplicate_rows, bool):
        duplicate_rows = count_duplicate_rows(context.dataset)
    data["dataset_quality"] = {
        "duplicate_rows": max(0, int(duplicate_rows)),
        "duplicates_removed": False,
        "duplicate_impact_on_query": "unknown",
    }

    return ToolExecutionData(
        data=data,
        warnings=tuple(warnings),
        artifact_refs={"result_id": result_id} if result_id else {},
    )


def _completeness_fields(result: SqlQueryResult, preview_row_count: int) -> dict[str, Any]:
    """Describe completeness of the query result, never of the original dataset."""
    returned = int(result.row_count)
    if result.truncated:
        # The engine fetched max_rows+1 to detect truncation; true total is unknown.
        status = "engine_truncated"
        complete = False
        unseen: int | None = None
        statement = (
            f"Engine-truncated query result. Only the first {returned} permitted rows are "
            "available; total result size is unknown."
        )
    elif returned > preview_row_count:
        status = "preview_truncated"
        complete = False
        unseen = returned - preview_row_count
        statement = (
            f"Preview-truncated query result. {preview_row_count} of {returned} returned rows "
            f"are shown; {unseen} returned rows are omitted."
        )
    else:
        status = "complete"
        complete = True
        unseen = 0
        statement = (
            "Complete query result. The query returned 0 rows. No result rows exist."
            if returned == 0
            else f"Complete query result. All {returned} returned rows are shown. "
            "No additional result rows exist."
        )
    return {
        "result_complete": complete,
        "unseen_result_rows": unseen,
        "completeness_status": status,
        "completeness_statement": statement,
    }


def sanitize_engine_warning(text: object) -> str:
    """Keep engine warnings short and free of credentials or local paths."""
    return sanitize_text(text, max_length=400)
