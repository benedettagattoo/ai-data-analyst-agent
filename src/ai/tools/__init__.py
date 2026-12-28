"""Phase 2 deterministic analytical tools and allowlist registry.

The tool layer is independent of Streamlit and LLM providers. It exposes four
explicitly registered tools: ``get_dataset_schema``, ``get_dataset_profile``,
``execute_sql`` and ``create_chart``.

Security note: the SQL engine's worker-process isolation, statement checks and
restrictive DuckDB settings are defense-in-depth controls for controlled local
use; they do not provide a complete public deployment sandbox.
"""

from __future__ import annotations

from functools import partial

from ..tool_schemas import (
    DEFAULT_MODEL_OUTPUT_BUDGET_BYTES,
    MAX_ARGUMENT_PAYLOAD_BYTES,
    ToolError,
    ToolExecutionData,
    ToolResult,
)
from .chart_tools import CREATE_CHART_DEFINITION, create_chart_tool
from .dataset_tools import (
    DATASET_PROFILE_DEFINITION,
    DATASET_SCHEMA_DEFINITION,
    get_dataset_profile_tool,
    get_dataset_schema_tool,
)
from .registry import ToolHandler, ToolRegistry, ToolRegistryConfig
from .sql_tools import (
    AI_SQL_MAX_ROWS,
    AI_SQL_PREVIEW_ROWS,
    AI_SQL_TIMEOUT_SECONDS,
    EXECUTE_SQL_DEFINITION,
    execute_sql_tool,
)

__all__ = [
    "AI_SQL_MAX_ROWS",
    "AI_SQL_PREVIEW_ROWS",
    "AI_SQL_TIMEOUT_SECONDS",
    "CREATE_CHART_DEFINITION",
    "DATASET_PROFILE_DEFINITION",
    "DATASET_SCHEMA_DEFINITION",
    "DEFAULT_MODEL_OUTPUT_BUDGET_BYTES",
    "EXECUTE_SQL_DEFINITION",
    "MAX_ARGUMENT_PAYLOAD_BYTES",
    "ToolError",
    "ToolExecutionData",
    "ToolHandler",
    "ToolRegistry",
    "ToolRegistryConfig",
    "ToolResult",
    "build_default_registry",
    "create_chart_tool",
    "get_dataset_profile_tool",
    "get_dataset_schema_tool",
    "execute_sql_tool",
]


def build_default_registry(
    *,
    output_budget_bytes: int = DEFAULT_MODEL_OUTPUT_BUDGET_BYTES,
    max_argument_payload_bytes: int = MAX_ARGUMENT_PAYLOAD_BYTES,
    sql_max_rows: int = AI_SQL_MAX_ROWS,
    sql_timeout_seconds: float = AI_SQL_TIMEOUT_SECONDS,
    sql_preview_rows: int = AI_SQL_PREVIEW_ROWS,
) -> ToolRegistry:
    """Construct the allowlist registry with conservative AI-tool defaults."""
    config = ToolRegistryConfig(
        output_budget_bytes=output_budget_bytes,
        max_argument_payload_bytes=max_argument_payload_bytes,
        sql_max_rows=sql_max_rows,
        sql_timeout_seconds=sql_timeout_seconds,
        sql_preview_rows=sql_preview_rows,
    )
    registry = ToolRegistry(config=config)
    registry.register(DATASET_SCHEMA_DEFINITION, get_dataset_schema_tool)
    registry.register(DATASET_PROFILE_DEFINITION, get_dataset_profile_tool)
    registry.register(
        EXECUTE_SQL_DEFINITION,
        partial(
            execute_sql_tool,
            max_rows=config.sql_max_rows,
            timeout_seconds=config.sql_timeout_seconds,
            preview_rows=config.sql_preview_rows,
        ),
    )
    registry.register(CREATE_CHART_DEFINITION, create_chart_tool)
    return registry
