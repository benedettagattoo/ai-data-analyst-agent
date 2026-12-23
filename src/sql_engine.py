"""DuckDB-backed SQL execution for the AI Data Analyst.

Phase 2 executes analytical queries against a single registered Pandas
DataFrame (exposed as ``dataset``) in a fresh standalone worker process per
execution (``src.sql_engine_worker`` launched with ``python -m`` and a
``multiprocessing`` pipe). It is independent from Streamlit and designed for
future AI tool calling.

Timeout semantics:
- ``SqlQueryRequest.timeout_seconds`` defaults to 5.0s and may be up to 30.0s.
- The monotonic wall-clock deadline starts immediately before worker startup
  and covers worker startup, DataFrame/SQL transfer to the worker, DuckDB
  parsing/binding/planning/execution, and result transfer back to the parent.
- A worker that misses the deadline is terminated and a structured ``TIMEOUT``
  error is returned.

Resource limits (worker-side, early enforcement):
- DuckDB ``memory_limit = 512MB``, ``threads = 2`` (engine-level, NOT an
  absolute OS-level process memory ceiling).
- Default returned rows: 1000; hard maximum: 10000 (max_rows + 1 fetched).
- Maximum result columns: 200.
- Maximum result payload: 10 MiB, measured as the UTF-8 encoded JSON of the
  serialized result payload (columns, DuckDB type names, JSON-safe/tagged
  rows, row_count, truncated) using compact separators. Estimated during row
  collection and enforced before transfer to the parent.

Security note: worker-process isolation plus parser-based statement checks
and restrictive DuckDB settings are defense-in-depth controls for controlled
local development. This is NOT a complete operating-system sandbox (no
container/seccomp/network-isolation/OS-level cgroup limits) and must NOT be
treated as ready for public or multi-tenant deployment.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import pickle
import re
import select
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal

import duckdb
import numpy as np
import pandas as pd

SqlErrorCode = Literal[
    "EMPTY_QUERY",
    "INVALID_SQL",
    "INVALID_PARAMETER",
    "MULTI_STATEMENT",
    "UNSUPPORTED_OPERATION",
    "UNKNOWN_TABLE",
    "UNKNOWN_COLUMN",
    "INVALID_AGGREGATION",
    "EXTERNAL_ACCESS_DISABLED",
    "RESULT_TOO_LARGE",
    "RESOURCE_LIMIT",
    "TIMEOUT",
    "WORKER_ERROR",
    "EXECUTION_ERROR",
    "INTERNAL_ERROR",
]

DEFAULT_TABLE_NAME = "dataset"
DEFAULT_MAX_ROWS = 1000
HARD_MAX_ROWS = 10000
DEFAULT_MEMORY_LIMIT = "512MB"
DEFAULT_THREADS = 2
DEFAULT_TIMEOUT_SECONDS = 5.0
MAX_TIMEOUT_SECONDS = 30.0
MAX_RESULT_COLUMNS = 200
MAX_RESULT_PAYLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB (serialized JSON-safe result payload)

# Bounded waits so parent never blocks forever on IPC/cleanup.
_QUEUE_POLL_SECONDS = 0.1
_WORKER_JOIN_GRACE_SECONDS = 2.0
DEFAULT_WORKER_CALLABLE = "src.sql_engine_worker:run_sql_task"
MAX_IPC_MESSAGE_BYTES = MAX_RESULT_PAYLOAD_BYTES + 1024 * 1024

# Conservative allowlist for Phase 1. WITH ... SELECT is represented as SELECT.
ALLOWED_STATEMENT_TYPES = {duckdb.StatementType.SELECT}

# Settings required for local safety. Values are applied and then verified.
REQUIRED_SECURITY_SETTINGS: dict[str, str | int | bool] = {
    "enable_external_access": False,
    "allow_community_extensions": False,
    "allow_unsigned_extensions": False,
    "autoload_known_extensions": False,
    "autoinstall_known_extensions": False,
    "python_enable_replacements": False,
    "python_scan_all_frames": False,
    "memory_limit": DEFAULT_MEMORY_LIMIT,
    "threads": DEFAULT_THREADS,
}

_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SqlEngineError(RuntimeError):
    """Internal exception carrying a structured SQL error."""

    def __init__(self, error: "SqlError") -> None:
        super().__init__(error.message)
        self.error = error


@dataclass(slots=True)
class SqlError:
    """Structured, user-facing SQL error."""

    code: SqlErrorCode
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "details": _json_safe(self.details),
        }


@dataclass(slots=True)
class SqlColumnSchema:
    """Schema information for a single dataset column."""

    name: str
    pandas_dtype: str
    duckdb_type: str
    observed_missing_count: int
    sql_nullable: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "pandas_dtype": self.pandas_dtype,
            "duckdb_type": self.duckdb_type,
            "observed_missing_count": self.observed_missing_count,
            "sql_nullable": self.sql_nullable,
        }


@dataclass(slots=True)
class SqlSchema:
    """Schema for the registered analytical dataset."""

    table_name: str
    row_count: int
    columns: list[SqlColumnSchema]

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_name": self.table_name,
            "row_count": self.row_count,
            "columns": [column.to_dict() for column in self.columns],
        }

    def to_prompt_text(self) -> str:
        """Compact schema text suitable for future LLM context.

        Deliberately excludes row-level observations/sample values.
        """
        lines = [f"Table: {self.table_name} ({self.row_count} rows)", "Columns:"]
        for column in self.columns:
            nullability = (
                "nullable=unknown"
                if column.sql_nullable is None
                else f"nullable={'yes' if column.sql_nullable else 'no'}"
            )
            lines.append(
                f"- {column.name} ({column.duckdb_type}, pandas={column.pandas_dtype}, {nullability})"
            )
        return "\n".join(lines)


@dataclass(slots=True)
class SqlValidationResult:
    """Result of validating a SQL query before execution."""

    is_valid: bool
    sql: str
    statement_type: str | None = None
    errors: list[SqlError] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def error(self) -> SqlError | None:
        return self.errors[0] if self.errors else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "sql": self.sql,
            "statement_type": self.statement_type,
            "errors": [error.to_dict() for error in self.errors],
            "warnings": list(self.warnings),
        }


@dataclass(slots=True)
class SqlQueryRequest:
    """Parameters for a SQL query execution."""

    sql: str
    max_rows: int = DEFAULT_MAX_ROWS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if not isinstance(self.sql, str):
            raise TypeError("sql must be a string.")
        self.max_rows = _validate_max_rows_value(self.max_rows)
        self.timeout_seconds = _validate_timeout_seconds(self.timeout_seconds)


@dataclass(slots=True)
class SqlQueryResult:
    """Structured result of a SQL execution attempt."""

    ok: bool
    sql: str
    dataframe: pd.DataFrame | None
    columns: list[str]
    row_count: int
    execution_ms: float
    truncated: bool
    limit_applied: int | None
    error: SqlError | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self, *, include_rows: bool = False, row_limit: int = 20) -> dict[str, Any]:
        """Return JSON-compatible metadata.

        Rows are excluded by default to avoid serializing large result sets.

        JSON representation choices:
        - Decimals are serialized as strings to preserve exact numeric value.
        - Large integers remain JSON integers (no float coercion).
        - NaN/Infinity and missing values are normalized to ``null``.
        - Dates/timestamps/timedeltas are serialized as ISO-8601 strings.
        """
        row_limit = _validate_row_limit(row_limit)
        payload: dict[str, Any] = {
            "ok": self.ok,
            "sql": self.sql,
            "columns": list(self.columns),
            "row_count": self.row_count,
            "execution_ms": self.execution_ms,
            "truncated": self.truncated,
            "limit_applied": self.limit_applied,
            "error": self.error.to_dict() if self.error else None,
            "warnings": list(self.warnings),
        }
        if include_rows:
            if self.dataframe is None:
                payload["rows"] = None
            else:
                preview = self.dataframe.head(row_limit)
                records = preview.to_dict(orient="records")
                payload["rows"] = [_json_safe(record) for record in records]
        # Ensure strict JSON compatibility (no NaN/Infinity tokens).
        json.dumps(payload, allow_nan=False)
        return payload


def get_schema(df: pd.DataFrame, *, table_name: str = DEFAULT_TABLE_NAME) -> SqlSchema:
    """Return schema metadata for a DataFrame as exposed to DuckDB."""
    _validate_dataframe(df)
    _validate_table_name(table_name)
    connection = _create_configured_connection()
    try:
        _register_dataset(connection, df, table_name)
        return _extract_schema(connection, df, table_name)
    finally:
        connection.close()


def validate_query(
    sql: str,
    df: pd.DataFrame | None = None,
    *,
    table_name: str = DEFAULT_TABLE_NAME,
) -> SqlValidationResult:
    """Validate SQL for Phase 1 execution rules.

    The query is parsed with DuckDB's parser. If ``df`` is provided, the
    query is also bound against a temporary in-memory registration of that
    DataFrame to catch unknown columns/tables and unsupported constructs.

    Public behavior is preserved: this function creates its own configured
    in-memory connection and always closes it.
    """
    if not isinstance(sql, str):
        return SqlValidationResult(
            is_valid=False,
            sql=str(sql),
            errors=[SqlError("INVALID_PARAMETER", "SQL must be a text string.")],
        )

    normalized = sql.strip()
    if not normalized:
        return SqlValidationResult(
            is_valid=False,
            sql=sql,
            errors=[SqlError("EMPTY_QUERY", "Enter a SQL query to run.")],
        )

    try:
        _validate_table_name(table_name)
    except SqlEngineError as exc:
        return SqlValidationResult(is_valid=False, sql=normalized, errors=[exc.error])

    if df is None:
        return _validate_sql_text(normalized, table_name=table_name)

    try:
        _validate_dataframe(df)
    except SqlEngineError as exc:
        return SqlValidationResult(is_valid=False, sql=normalized, errors=[exc.error])

    connection = _create_configured_connection()
    try:
        _register_dataset(connection, df, table_name)
        return _validate_query_with_connection(connection, normalized, table_name=table_name)
    finally:
        connection.close()


def execute_query(
    df: pd.DataFrame,
    request: SqlQueryRequest | str,
    *,
    table_name: str = DEFAULT_TABLE_NAME,
) -> SqlQueryResult:
    """Execute a validated analytical SQL query against a DataFrame.

    Execution runs in a dedicated worker process (spawn context). The parent
    enforces a wall-clock deadline that covers worker startup, DataFrame/SQL
    transfer to the worker, parsing/binding/planning/execution in DuckDB, and
    result transfer back to the parent. The input DataFrame is never mutated.
    """
    started = time.perf_counter()
    sql_for_error = _request_sql_for_error(request)
    try:
        req = _coerce_request(request)
    except SqlEngineError as exc:
        return _error_result(sql_for_error, exc.error, started, None)
    except Exception as exc:  # noqa: BLE001
        return _error_result(sql_for_error, _map_exception(exc, sql_for_error, table_name), started, None)

    sql = req.sql.strip()
    try:
        _validate_dataframe(df)
        _validate_table_name(table_name)
        return _execute_in_worker(df, req, table_name=table_name, started=started)
    except SqlEngineError as exc:
        return _error_result(sql, exc.error, started, req.max_rows)
    except Exception as exc:  # noqa: BLE001 - mapped to structured user-facing error
        return _error_result(sql, _map_exception(exc, sql, table_name), started, req.max_rows)


def _request_sql_for_error(request: object) -> str:
    if isinstance(request, SqlQueryRequest):
        return request.sql if isinstance(request.sql, str) else str(request.sql)
    if isinstance(request, str):
        return request
    return str(request)


def _coerce_request(request: SqlQueryRequest | str) -> SqlQueryRequest:
    if isinstance(request, SqlQueryRequest):
        # Defensive re-validation at execution boundary for direct callers.
        sql = request.sql if isinstance(request.sql, str) else str(request.sql)
        max_rows = _validate_max_rows_value(request.max_rows)
        timeout_seconds = _validate_timeout_seconds(request.timeout_seconds)
        return SqlQueryRequest(sql=sql, max_rows=max_rows, timeout_seconds=timeout_seconds)
    if isinstance(request, str):
        return SqlQueryRequest(sql=request)
    raise SqlEngineError(
        SqlError(
            "INVALID_PARAMETER",
            "request must be a SQL string or SqlQueryRequest.",
            {"request_type": type(request).__name__},
        )
    )


def _validate_timeout_seconds(timeout_seconds: object) -> float:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise SqlEngineError(SqlError("INVALID_PARAMETER", "timeout_seconds must be a number."))
    value = float(timeout_seconds)
    if not math.isfinite(value):
        raise SqlEngineError(SqlError("INVALID_PARAMETER", "timeout_seconds must be a finite number."))
    if value <= 0:
        raise SqlEngineError(SqlError("INVALID_PARAMETER", "timeout_seconds must be greater than 0."))
    if value > MAX_TIMEOUT_SECONDS:
        raise SqlEngineError(
            SqlError("INVALID_PARAMETER", f"timeout_seconds cannot exceed {MAX_TIMEOUT_SECONDS} seconds.")
        )
    return value


def _validate_max_rows_value(max_rows: object) -> int:
    if isinstance(max_rows, bool) or not isinstance(max_rows, int):
        raise SqlEngineError(SqlError("INVALID_PARAMETER", "max_rows must be an integer."))
    if max_rows <= 0:
        raise SqlEngineError(SqlError("INVALID_PARAMETER", "max_rows must be greater than 0."))
    if max_rows > HARD_MAX_ROWS:
        raise SqlEngineError(
            SqlError("INVALID_PARAMETER", f"max_rows cannot exceed {HARD_MAX_ROWS}.")
        )
    return max_rows


def _validate_row_limit(row_limit: object) -> int:
    if isinstance(row_limit, bool) or not isinstance(row_limit, int):
        raise ValueError("row_limit must be an integer.")
    if row_limit < 0:
        raise ValueError("row_limit must be greater than or equal to 0.")
    if row_limit > HARD_MAX_ROWS:
        raise ValueError(f"row_limit cannot exceed {HARD_MAX_ROWS}.")
    return row_limit


def _validate_dataframe(df: object) -> None:
    if not isinstance(df, pd.DataFrame):
        raise SqlEngineError(
            SqlError(
                "INVALID_PARAMETER",
                f"df must be a pandas DataFrame, got {type(df).__name__}.",
            )
        )


def _validate_table_name(table_name: object) -> None:
    if not isinstance(table_name, str) or not _SAFE_IDENTIFIER_RE.fullmatch(table_name):
        raise SqlEngineError(
            SqlError(
                "INVALID_PARAMETER",
                "Table name must be a simple identifier.",
            )
        )
    if table_name != DEFAULT_TABLE_NAME:
        raise SqlEngineError(
            SqlError(
                "INVALID_PARAMETER",
                "Only the 'dataset' table is available in Phase 1.",
                {"table_name": table_name},
            )
        )


def _validate_sql_text(sql: str, *, table_name: str) -> SqlValidationResult:
    """Parse/validate SQL text without binding against a DataFrame."""
    try:
        statements = duckdb.extract_statements(sql)
    except Exception as exc:  # noqa: BLE001 - parser error mapped to user-facing result
        return SqlValidationResult(is_valid=False, sql=sql, errors=[_map_exception(exc, sql, table_name)])

    if len(statements) != 1:
        return SqlValidationResult(
            is_valid=False,
            sql=sql,
            errors=[
                SqlError(
                    "MULTI_STATEMENT",
                    "Only a single SQL statement is allowed.",
                    {"statement_count": len(statements)},
                )
            ],
        )

    statement = statements[0]
    statement_type_name = _statement_type_name(statement.type)
    if statement.type not in ALLOWED_STATEMENT_TYPES:
        return SqlValidationResult(
            is_valid=False,
            sql=sql,
            statement_type=statement_type_name,
            errors=[
                SqlError(
                    "UNSUPPORTED_OPERATION",
                    "Only read-only SELECT queries are allowed.",
                    {"statement_type": statement_type_name},
                )
            ],
        )

    return SqlValidationResult(is_valid=True, sql=sql, statement_type=statement_type_name)


def _validate_query_with_connection(
    connection: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    table_name: str,
) -> SqlValidationResult:
    """Validate SQL using an existing configured connection/registered dataset."""
    parsed = _validate_sql_text(sql, table_name=table_name)
    if not parsed.is_valid:
        return parsed

    try:
        _assert_query_references_only_dataset(connection, parsed.sql, table_name)
        connection.execute(f"EXPLAIN {parsed.sql}")
    except SqlEngineError as exc:
        return SqlValidationResult(
            is_valid=False,
            sql=parsed.sql,
            statement_type=parsed.statement_type,
            errors=[exc.error],
        )
    except Exception as exc:  # noqa: BLE001 - mapped to structured validation error
        return SqlValidationResult(
            is_valid=False,
            sql=parsed.sql,
            statement_type=parsed.statement_type,
            errors=[_map_exception(exc, parsed.sql, table_name)],
        )

    return parsed


def _statement_type_name(statement_type: Any) -> str:
    name = getattr(statement_type, "name", None)
    if isinstance(name, str):
        return name
    return str(statement_type)


def _create_configured_connection() -> duckdb.DuckDBPyConnection:
    """Create a fresh in-memory DuckDB connection with required safety settings."""
    try:
        connection = duckdb.connect(":memory:")
    except Exception as exc:  # noqa: BLE001
        raise SqlEngineError(_internal_error("Could not create a local SQL engine.")) from exc

    try:
        for name, value in REQUIRED_SECURITY_SETTINGS.items():
            _apply_setting(connection, name, value)
        # Lock config after applying required settings so later SQL cannot relax them.
        _apply_setting(connection, "lock_configuration", True)
        return connection
    except Exception:
        connection.close()
        raise


def _apply_setting(connection: duckdb.DuckDBPyConnection, name: str, value: object) -> None:
    """Apply and verify a DuckDB setting; fail closed on mismatch."""
    try:
        exists = connection.execute(
            "SELECT COUNT(*) FROM duckdb_settings() WHERE name = ?",
            [name],
        ).fetchone()
    except Exception as exc:  # noqa: BLE001
        raise SqlEngineError(
            SqlError(
                "INTERNAL_ERROR",
                "Could not verify required SQL engine settings.",
                {"setting": name},
            )
        ) from exc

    if not exists or int(exists[0]) == 0:
        raise SqlEngineError(
            SqlError(
                "INTERNAL_ERROR",
                "Required SQL engine setting is not supported by this DuckDB version.",
                {"setting": name},
            )
        )

    try:
        connection.execute(f"SET {name} = {_sql_literal(value)}")
    except Exception as exc:  # noqa: BLE001
        raise SqlEngineError(
            SqlError(
                "INTERNAL_ERROR",
                "Could not apply a required SQL engine safety setting.",
                {"setting": name},
            )
        ) from exc

    current = connection.execute(
        "SELECT value FROM duckdb_settings() WHERE name = ?",
        [name],
    ).fetchone()
    if current is None or not _setting_matches(name, current[0], value):
        raise SqlEngineError(
            SqlError(
                "INTERNAL_ERROR",
                "A required SQL engine safety setting could not be verified.",
                {"setting": name},
            )
        )


def _sql_literal(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        escaped = value.replace("'", "''")
        return f"'{escaped}'"
    raise TypeError(f"Unsupported setting value type: {type(value).__name__}")


def _setting_matches(name: str, actual: object, expected: object) -> bool:
    if isinstance(expected, bool):
        return str(actual).lower() in {"true", "1"} if expected else str(actual).lower() in {"false", "0"}
    if isinstance(expected, int):
        try:
            return int(str(actual)) == expected
        except ValueError:
            return False
    if name == "memory_limit":
        actual_bytes = _normalize_memory_value(str(actual))
        expected_bytes = _normalize_memory_value(str(expected))
        if isinstance(actual_bytes, int) and isinstance(expected_bytes, int):
            # Allow small rounding differences in DuckDB's reported value.
            tolerance = max(2 * 1024 * 1024, int(expected_bytes * 0.05))
            return abs(actual_bytes - expected_bytes) <= tolerance
        return actual_bytes == expected_bytes
    return str(actual).strip().lower() == str(expected).strip().lower()


def _normalize_memory_value(value: str) -> int | str:
    """Normalize memory setting strings for approximate comparison.

    DuckDB may echo memory limits using different units/rounding (e.g. 512MB
    can be reported as 488.2 MiB). We compare as bytes with tolerance.
    """
    raw = value.strip().lower().replace(" ", "")
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([a-z]+)?", raw)
    if not match:
        return raw
    number = float(match.group(1))
    unit = match.group(2) or "b"
    multipliers = {
        "b": 1,
        "byte": 1,
        "bytes": 1,
        "kb": 1000,
        "kib": 1024,
        "mb": 1000 ** 2,
        "mib": 1024 ** 2,
        "gb": 1000 ** 3,
        "gib": 1024 ** 3,
        "tb": 1000 ** 4,
        "tib": 1024 ** 4,
    }
    if unit not in multipliers:
        return raw
    return int(number * multipliers[unit])


def _register_dataset(connection: duckdb.DuckDBPyConnection, df: pd.DataFrame, table_name: str) -> None:
    # Register the DataFrame as a virtual relation. The DataFrame object is not
    # copied here; query execution uses DuckDB's read-only access path.
    connection.register(table_name, df)


def _extract_schema(
    connection: duckdb.DuckDBPyConnection,
    df: pd.DataFrame,
    table_name: str,
) -> SqlSchema:
    describe_rows = connection.execute(f"DESCRIBE {table_name}").fetchall()
    pragma_rows = connection.execute(f"PRAGMA table_info('{table_name}')").fetchall()
    pragma_by_name = {str(row[1]): row for row in pragma_rows}

    columns: list[SqlColumnSchema] = []
    for row in describe_rows:
        name = str(row[0])
        duckdb_type = str(row[1])
        sql_nullable: bool | None = None
        pragma = pragma_by_name.get(name)
        if pragma is not None:
            # PRAGMA table_info: cid, name, type, notnull, dflt_value, pk
            sql_nullable = not bool(pragma[3])
        pandas_dtype = str(df[name].dtype) if name in df.columns else "unknown"
        observed_missing_count = int(df[name].isna().sum()) if name in df.columns else 0
        columns.append(
            SqlColumnSchema(
                name=name,
                pandas_dtype=pandas_dtype,
                duckdb_type=duckdb_type,
                observed_missing_count=observed_missing_count,
                sql_nullable=sql_nullable,
            )
        )

    return SqlSchema(table_name=table_name, row_count=int(len(df)), columns=columns)


def _assert_query_references_only_dataset(
    connection: duckdb.DuckDBPyConnection,
    sql: str,
    table_name: str,
) -> None:
    """Restrict table references to the registered dataset and CTE names.

    Primary enforcement comes from parser-based single-statement SELECT-only
    validation, a fresh in-memory connection with only ``dataset`` registered,
    disabled external access / extension auto-loading / Python replacement scans,
    and locked DuckDB configuration.

    This defensive pass uses DuckDB tokenization to reject obvious external file
    reads and table references outside ``dataset``/CTEs. It is not the sole
    security control.
    """
    _reject_obvious_external_references(sql, table_name)
    _reject_disallowed_table_references(sql, table_name)
    # Binder/planner validation still runs via EXPLAIN/execution in the guarded connection.


def _reject_obvious_external_references(sql: str, table_name: str) -> None:
    """Reject obvious attempts to reference external files/functions/schemas."""
    lowered = sql.lower()
    blocked_patterns = [
        "read_csv", "read_parquet", "read_json", "read_blob", "read_text", "read_ndjson",
        "scan_csv", "scan_parquet", "parquet_scan", "csv_scan", "json_scan",
        "iceberg_scan", "delta_scan", "excel_scan",
        "http://", "https://", "s3://", "gs://", "azure://", "az://", "gcs://",
        "copy ", "export ", "import ", "attach ", "install ", "load ",
    ]
    for pattern in blocked_patterns:
        if pattern in lowered:
            raise SqlEngineError(
                SqlError(
                    "EXTERNAL_ACCESS_DISABLED",
                    "External file, extension, or network access is not allowed in SQL queries.",
                    {"blocked_pattern": pattern.strip()},
                )
            )

    # Disallow schema-qualified identifiers (schema.table / catalog.schema.table).
    # dataset.column is allowed for the registered table.
    try:
        tokens = duckdb.tokenize(sql)
    except Exception as exc:
        raise SqlEngineError(
            SqlError(
                "INVALID_SQL",
                "The SQL query could not be safely validated.",
                {"reason": "tokenization_failed"},
            )
        ) from exc

    for i, (pos, token_type) in enumerate(tokens):
        name = getattr(token_type, "name", str(token_type)).lower()
        if name != "identifier":
            continue
        if i + 2 >= len(tokens):
            continue
        pos2, _type2 = tokens[i + 1]
        _pos3, type3 = tokens[i + 2]
        name3 = getattr(type3, "name", str(type3)).lower()
        if sql[pos2:pos2 + 1] == "." and name3 == "identifier":
            left = sql[pos:pos2].strip().strip('"').lower()
            if left == table_name.lower():
                continue
            # alias.column is allowed syntactically; unknown aliases fail in binder.
            # Block common system schemas explicitly.
            if left in {"information_schema", "pg_catalog", "main", "temp", "system"}:
                raise SqlEngineError(
                    SqlError(
                        "UNKNOWN_TABLE",
                        "Only the local 'dataset' table is available.",
                        {"schema": left},
                    )
                )


def _reject_disallowed_table_references(sql: str, table_name: str) -> None:
    """Reject FROM/JOIN table references outside dataset and CTE names."""
    try:
        tokens = duckdb.tokenize(sql)
    except Exception as exc:
        raise SqlEngineError(
            SqlError(
                "INVALID_SQL",
                "The SQL query could not be safely validated.",
                {"reason": "tokenization_failed"},
            )
        ) from exc

    # Build token stream with string values.
    items: list[dict[str, Any]] = []
    for idx, (pos, token_type) in enumerate(tokens):
        end = tokens[idx + 1][0] if idx + 1 < len(tokens) else len(sql)
        text = sql[pos:end]
        stripped = text.strip()
        kind = getattr(token_type, "name", str(token_type)).lower()
        items.append({
            "text": text,
            "stripped": stripped,
            "kind": kind,
            "upper": stripped.upper(),
            "lower": stripped.lower(),
        })

    cte_names = _extract_cte_names(items)
    allowed = {table_name.lower()} | cte_names

    i = 0
    while i < len(items):
        tok = items[i]
        if tok["kind"] == "keyword" and tok["upper"] in {"FROM", "JOIN"}:
            j = i + 1
            # Handle FROM/JOIN LATERAL.
            if j < len(items) and items[j]["kind"] == "keyword" and items[j]["upper"] == "LATERAL":
                j += 1
            if j < len(items) and items[j]["text"] == "(":
                # Subquery or parenthesized source; internal refs are scanned globally.
                i = j + 1
                continue
            if j < len(items) and items[j]["kind"] == "identifier":
                # If next is '(', it's a table function call.
                if j + 1 < len(items) and items[j + 1]["text"] == "(":
                    raise SqlEngineError(
                        SqlError(
                            "EXTERNAL_ACCESS_DISABLED",
                            "Table functions are not allowed in SQL queries.",
                            {"function": items[j]["text"].strip().strip('"')},
                        )
                    )
                # schema.table or catalog.schema.table
                if j + 1 < len(items) and items[j + 1]["text"] == ".":
                    raise SqlEngineError(
                        SqlError(
                            "UNKNOWN_TABLE",
                            "Only the local 'dataset' table is available.",
                            {"table": items[j]["text"].strip().strip('"')},
                        )
                    )
                name = items[j]["text"].strip().strip('"').lower()
                if name not in allowed:
                    raise SqlEngineError(
                        SqlError(
                            "UNKNOWN_TABLE",
                            f"Table '{items[j]['text'].strip().strip(chr(34))}' is not available. Use '{table_name}'.",
                            {"table": items[j]["text"].strip().strip('"')},
                        )
                    )
        i += 1


def _extract_cte_names(items: list[dict[str, Any]]) -> set[str]:
    """Extract CTE names from a WITH clause using token positions."""
    names: set[str] = set()
    if not items or not (items[0]["kind"] == "keyword" and items[0]["upper"] == "WITH"):
        return names
    i = 1
    if i < len(items) and items[i]["kind"] == "keyword" and items[i]["upper"] == "RECURSIVE":
        i += 1
    while i < len(items):
        tok = items[i]
        if tok["kind"] == "keyword" and tok["upper"] in {"SELECT", "INSERT", "UPDATE", "DELETE"}:
            break
        if tok["kind"] == "identifier":
            name = tok["text"].strip().strip('"').lower()
            # Look ahead for optional column list then AS
            k = i + 1
            if k < len(items) and items[k]["text"] == "(":
                depth = 0
                while k < len(items):
                    if items[k]["text"] == "(":
                        depth += 1
                    elif items[k]["text"] == ")":
                        depth -= 1
                        if depth == 0:
                            k += 1
                            break
                    k += 1
            if k < len(items) and items[k]["kind"] == "keyword" and items[k]["upper"] == "AS":
                names.add(name)
                # skip AS and the CTE body parens
                k += 1
                if k < len(items) and items[k]["text"] == "(":
                    depth = 0
                    while k < len(items):
                        if items[k]["text"] == "(":
                            depth += 1
                        elif items[k]["text"] == ")":
                            depth -= 1
                            if depth == 0:
                                k += 1
                                break
                        k += 1
                # if next is comma, continue for another CTE
                if k < len(items) and items[k]["text"] == ",":
                    i = k + 1
                    continue
                i = k
                continue
        i += 1
    return names


def _fetch_capped_dataframe(
    cursor: duckdb.DuckDBPyConnection,
    max_rows: int,
) -> tuple[pd.DataFrame, bool]:
    """Fetch at most ``max_rows`` rows and detect truncation.

    Delegates to the shared capped collector used by the worker path.
    Fetches at most ``max_rows + 1`` rows total (no full materialization).
    """
    rows, columns, duckdb_types, truncated = _collect_capped_rows(cursor, max_rows)
    return _rows_to_dataframe(rows, columns, duckdb_types), truncated


def _rows_to_dataframe(
    rows: list[tuple[Any, ...]],
    columns: list[str],
    duckdb_types: list[str],
) -> pd.DataFrame:
    """Build a DataFrame while preserving SQL result types where practical."""
    if not columns:
        return pd.DataFrame()
    data = {column: [row[index] for row in rows] for index, column in enumerate(columns)}
    return _build_typed_dataframe(data, columns, duckdb_types)


def _build_typed_dataframe(
    data: dict[str, list[Any]],
    columns: list[str],
    duckdb_types: list[str],
) -> pd.DataFrame:
    """Construct a DataFrame with nullable pandas dtypes from DuckDB types."""
    frame_data: dict[str, Any] = {}
    for index, column in enumerate(columns):
        values = data[column]
        duckdb_type = duckdb_types[index] if index < len(duckdb_types) else ""
        dtype = _pandas_dtype_for_duckdb_type(duckdb_type)
        if dtype is None:
            frame_data[column] = values
            continue
        try:
            # Use pandas nullable extension arrays directly to avoid float64
            # intermediate conversion for mixed int/None values (which loses
            # precision for integers > 2^53).
            frame_data[column] = pd.array(values, dtype=dtype)
        except Exception:
            frame_data[column] = values
    return pd.DataFrame(frame_data, columns=columns)


def _pandas_dtype_for_duckdb_type(duckdb_type: str) -> str | None:
    """Map DuckDB result types to pandas nullable dtypes when beneficial."""
    normalized = duckdb_type.strip().upper()
    # Decimal/numeric: keep Python Decimal objects (object dtype) for exactness.
    if normalized.startswith("DECIMAL") or normalized.startswith("NUMERIC"):
        return None
    if normalized in {"TINYINT", "INT1"}:
        return "Int8"
    if normalized in {"SMALLINT", "INT2", "SHORT"}:
        return "Int16"
    if normalized in {"INTEGER", "INT4", "INT", "SIGNED"}:
        return "Int32"
    if normalized in {"BIGINT", "INT8", "LONG"}:
        return "Int64"
    if normalized in {"UTINYINT"}:
        return "UInt8"
    if normalized in {"USMALLINT"}:
        return "UInt16"
    if normalized in {"UINTEGER"}:
        return "UInt32"
    if normalized in {"UBIGINT"}:
        return "UInt64"
    # HUGEINT/UHUGEINT can exceed 64-bit; keep Python ints to avoid overflow.
    if normalized in {"HUGEINT", "UHUGEINT"}:
        return None
    if normalized in {"BOOLEAN", "BOOL"}:
        return "boolean"
    return None


def _json_safe(value: Any) -> Any:
    """Convert values to strict JSON-compatible Python types.

    Notes:
    - Decimal -> string (exact, no binary float rounding).
    - Large integers remain Python ints (JSON integers).
    - NaN/inf and missing values -> None (strict JSON via allow_nan=False).
    - Dates/timestamps/timedeltas -> ISO-8601 strings.
    """
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is pd.NA or value is pd.NaT:
        return None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        # Preserve exact decimal representation (no binary float coercion).
        if not value.is_finite():
            return None
        return format(value, "f")
    if isinstance(value, (datetime, date, pd.Timestamp)):
        if isinstance(value, pd.Timestamp) and pd.isna(value):
            return None
        return value.isoformat()
    if isinstance(value, pd.Timedelta):
        return value.isoformat()
    if isinstance(value, np.datetime64):
        ts = pd.Timestamp(value)
        return None if pd.isna(ts) else ts.isoformat()
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return str(value)



# ---------------------------------------------------------------------------
# Worker-process execution (Phase 2 isolation)
# ---------------------------------------------------------------------------


def _execute_in_worker(
    df: pd.DataFrame,
    request: SqlQueryRequest,
    *,
    table_name: str,
    started: float,
    worker_callable: str = DEFAULT_WORKER_CALLABLE,
) -> SqlQueryResult:
    """Run query in a fresh standalone worker process with a wall-clock deadline.

    The deadline starts before worker launch and covers worker startup,
    task serialization/transfer, DuckDB parsing/binding/planning/execution,
    and result serialization/transfer back to the parent.
    """
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=True)
    # Non-blocking I/O is required so select() + deadline checks bound every
    # write/read chunk instead of os.write() blocking on a large task transfer.
    os.set_blocking(parent_conn.fileno(), False)
    os.set_blocking(child_conn.fileno(), False)
    deadline = time.monotonic() + float(request.timeout_seconds)
    process: subprocess.Popen[bytes] | None = None

    try:
        process = _launch_worker(child_conn, worker_callable)
    except Exception as exc:  # noqa: BLE001
        _cleanup_process(process, parent_conn, child_conn)
        return _error_result(
            request.sql,
            SqlError(
                "WORKER_ERROR",
                "The SQL worker could not be started.",
                {"type": type(exc).__name__},
            ),
            started,
            request.max_rows,
        )
    finally:
        # Parent must not retain the child's end of the pipe.
        child_conn.close()

    try:
        task = (df, request.sql, request.max_rows, table_name)
        send_status = _send_framed_message(parent_conn, task, deadline)
        if send_status == "timeout":
            return _timeout_result(request, started)
        if send_status == "eof":
            return _error_result(
                request.sql,
                SqlError("WORKER_ERROR", "The SQL worker exited before accepting the query.", {}),
                started,
                request.max_rows,
            )

        recv_status, message = _recv_framed_message(parent_conn, process, deadline)
        if recv_status == "timeout":
            return _timeout_result(request, started)
        if recv_status == "eof":
            return _error_result(
                request.sql,
                SqlError(
                    "WORKER_ERROR",
                    "The SQL worker exited before returning a result.",
                    {"exitcode": process.poll()},
                ),
                started,
                request.max_rows,
            )

        if not isinstance(message, dict):
            return _error_result(
                request.sql,
                SqlError("WORKER_ERROR", "The SQL worker returned an invalid response.", {}),
                started,
                request.max_rows,
            )

        status = message.get("status")
        if status == "ok":
            payload = message.get("payload")
            if not isinstance(payload, dict):
                return _error_result(
                    request.sql,
                    SqlError("WORKER_ERROR", "The SQL worker returned an invalid result.", {}),
                    started,
                    request.max_rows,
                )
            return _result_from_worker_payload(payload, request, started)

        if status == "error":
            err = _error_from_worker_payload(message.get("error"))
            return _error_result(request.sql, err, started, request.max_rows)

        return _error_result(
            request.sql,
            SqlError("WORKER_ERROR", "The SQL worker returned an unknown response.", {}),
            started,
            request.max_rows,
        )
    except SqlEngineError as exc:
        return _error_result(request.sql, exc.error, started, request.max_rows)
    except Exception as exc:  # noqa: BLE001
        return _error_result(
            request.sql,
            SqlError("WORKER_ERROR", "The SQL worker failed unexpectedly.", {"type": type(exc).__name__}),
            started,
            request.max_rows,
        )
    finally:
        _cleanup_process(process, parent_conn, None)


def _timeout_result(request: SqlQueryRequest, started: float) -> SqlQueryResult:
    return _error_result(
        request.sql,
        SqlError(
            "TIMEOUT",
            f"Query exceeded the {request.timeout_seconds:g}s time limit and was stopped.",
            {"timeout_seconds": request.timeout_seconds},
        ),
        started,
        request.max_rows,
    )


def _launch_worker(child_conn: Any, worker_callable: str) -> subprocess.Popen[bytes]:
    """Launch the dedicated worker interpreter with the IPC pipe fd."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = os.environ.copy()
    existing_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = project_root + (os.pathsep + existing_path if existing_path else "")
    fd = int(child_conn.fileno())
    cmd = [sys.executable, "-m", "src.sql_engine_worker", str(fd), worker_callable]
    return subprocess.Popen(
        cmd,
        pass_fds=(fd,),
        close_fds=True,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _send_framed_message(conn: Any, obj: Any, deadline: float | None) -> str:
    """Send a length-framed pickled message with bounded deadline checks."""
    if deadline is not None and time.monotonic() >= deadline:
        return "timeout"
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    if deadline is not None and time.monotonic() >= deadline:
        return "timeout"
    frame = struct.pack("!Q", len(data)) + data
    view = memoryview(frame)
    fd = conn.fileno()
    while view:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "timeout"
            wait = min(_QUEUE_POLL_SECONDS, remaining)
        else:
            wait = _QUEUE_POLL_SECONDS
        try:
            _, writable, _ = select.select([], [fd], [], wait)
        except (OSError, ValueError):
            return "eof"
        if not writable:
            continue
        try:
            written = os.write(fd, view)
            if written <= 0:
                return "eof"
            view = view[written:]
        except BlockingIOError:
            continue
        except OSError:
            return "eof"
    return "ok"


def _recv_framed_message(
    conn: Any,
    process: subprocess.Popen[bytes] | None,
    deadline: float | None,
) -> tuple[str, Any]:
    """Receive a length-framed pickled message with bounded deadline checks."""
    header = _recv_exact(conn.fileno(), 8, process, deadline)
    if header is None:
        return ("timeout" if (deadline is not None and time.monotonic() >= deadline) else "eof"), None
    length = struct.unpack("!Q", header)[0]
    if length > MAX_IPC_MESSAGE_BYTES:
        raise SqlEngineError(
            SqlError("RESULT_TOO_LARGE", "Query result is too large to transfer safely.")
        )
    body = _recv_exact(conn.fileno(), length, process, deadline)
    if body is None:
        return ("timeout" if (deadline is not None and time.monotonic() >= deadline) else "eof"), None
    try:
        return "ok", pickle.loads(body)
    except Exception as exc:  # noqa: BLE001
        raise SqlEngineError(
            SqlError(
                "WORKER_ERROR",
                "The SQL worker returned data that could not be read.",
                {"type": type(exc).__name__},
            )
        ) from exc


def _recv_exact(
    fd: int,
    count: int,
    process: subprocess.Popen[bytes] | None,
    deadline: float | None,
) -> bytes | None:
    """Read exactly ``count`` bytes; return None on deadline or EOF."""
    chunks: list[bytes] = []
    remaining_bytes = count
    while remaining_bytes > 0:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            wait = min(_QUEUE_POLL_SECONDS, remaining)
        else:
            wait = _QUEUE_POLL_SECONDS
        try:
            readable, _, _ = select.select([fd], [], [], wait)
        except (OSError, ValueError):
            return None
        if not readable:
            if process is not None and process.poll() is not None:
                return None
            continue
        try:
            chunk = os.read(fd, min(remaining_bytes, 65536))
        except BlockingIOError:
            continue
        except OSError:
            return None
        if not chunk:
            return None
        chunks.append(chunk)
        remaining_bytes -= len(chunk)
    return b"".join(chunks)


def _cleanup_process(
    process: subprocess.Popen[bytes] | None,
    parent_conn: Any | None,
    child_conn: Any | None,
) -> None:
    if process is not None:
        try:
            if process.poll() is None:
                _terminate_process(process)
            else:
                process.wait(timeout=_WORKER_JOIN_GRACE_SECONDS)
        except Exception:
            pass
    for conn in (parent_conn, child_conn):
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _terminate_process(process: subprocess.Popen[bytes]) -> None:
    try:
        process.terminate()
    except Exception:
        pass
    try:
        process.wait(timeout=_WORKER_JOIN_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except Exception:
            pass
        try:
            process.wait(timeout=_WORKER_JOIN_GRACE_SECONDS)
        except Exception:
            pass


def _error_from_worker_payload(payload: object) -> SqlError:
    if not isinstance(payload, dict):
        return SqlError("WORKER_ERROR", "The SQL worker returned an invalid error payload.")
    code = payload.get("code")
    message = payload.get("message")
    details = payload.get("details")
    allowed = {
        "EMPTY_QUERY", "INVALID_SQL", "INVALID_PARAMETER", "MULTI_STATEMENT", "UNSUPPORTED_OPERATION",
        "UNKNOWN_TABLE", "UNKNOWN_COLUMN", "INVALID_AGGREGATION", "EXTERNAL_ACCESS_DISABLED",
        "RESULT_TOO_LARGE", "RESOURCE_LIMIT", "TIMEOUT", "WORKER_ERROR", "EXECUTION_ERROR", "INTERNAL_ERROR",
    }
    if not isinstance(code, str) or code not in allowed:
        code = "WORKER_ERROR"
    if not isinstance(message, str) or not message:
        message = "The SQL worker reported an error."
    if not isinstance(details, dict):
        details = {}
    return SqlError(code, message, details)  # type: ignore[arg-type]


def _result_from_worker_payload(payload: dict[str, Any], request: SqlQueryRequest, started: float) -> SqlQueryResult:
    columns = payload.get("columns")
    rows = payload.get("rows")
    duckdb_types = payload.get("duckdb_types")
    truncated = bool(payload.get("truncated", False))
    if not isinstance(columns, list) or not all(isinstance(c, str) for c in columns):
        raise SqlEngineError(SqlError("WORKER_ERROR", "The SQL worker returned invalid columns."))
    if not isinstance(rows, list):
        raise SqlEngineError(SqlError("WORKER_ERROR", "The SQL worker returned invalid rows."))
    if not isinstance(duckdb_types, list) or not all(isinstance(t, str) for t in duckdb_types):
        duckdb_types = [""] * len(columns)

    # Rebuild DataFrame in parent (preserves nullable ints/decimals/timestamps from JSON-safe values).
    data: dict[str, list[Any]] = {col: [] for col in columns}
    for row in rows:
        if not isinstance(row, list) or len(row) != len(columns):
            raise SqlEngineError(SqlError("WORKER_ERROR", "The SQL worker returned malformed row data."))
        for col, value in zip(columns, row, strict=False):
            data[col].append(_restore_worker_value(value))

    dataframe = _build_typed_dataframe(data, columns, duckdb_types)

    return SqlQueryResult(
        ok=True,
        sql=request.sql.strip(),
        dataframe=dataframe,
        columns=columns,
        row_count=int(len(dataframe)),
        execution_ms=(time.perf_counter() - started) * 1000,
        truncated=truncated,
        limit_applied=request.max_rows,
        error=None,
    )


def _restore_worker_value(value: Any) -> Any:
    """Restore typed values from worker JSON-safe transport payload."""
    if isinstance(value, dict) and "__sql_type__" in value:
        kind = value.get("__sql_type__")
        raw = value.get("value")
        if kind == "decimal" and isinstance(raw, str):
            try:
                return Decimal(raw)
            except Exception:
                return raw
        if kind == "datetime" and isinstance(raw, str):
            try:
                return datetime.fromisoformat(raw)
            except Exception:
                return raw
        if kind == "date" and isinstance(raw, str):
            try:
                return date.fromisoformat(raw)
            except Exception:
                return raw
        if kind == "time" and isinstance(raw, str):
            # Keep as ISO string; pandas will display consistently.
            return raw
        if kind == "bytes" and isinstance(raw, str):
            try:
                return bytes.fromhex(raw)
            except Exception:
                return raw
        return raw
    return value


def _run_query_in_worker(*, df: pd.DataFrame, sql: str, max_rows: int, table_name: str) -> dict[str, Any]:
    """Execute query inside worker process with guarded DuckDB config."""
    if not isinstance(sql, str):
        raise SqlEngineError(SqlError("INVALID_PARAMETER", "SQL must be a text string."))
    normalized = sql.strip()
    if not normalized:
        raise SqlEngineError(SqlError("EMPTY_QUERY", "Enter a SQL query to run."))
    _validate_dataframe(df)
    _validate_table_name(table_name)
    _validate_max_rows_value(max_rows)

    connection = _create_configured_connection()
    try:
        _register_dataset(connection, df, table_name)
        validation = _validate_query_with_connection(connection, normalized, table_name=table_name)
        if not validation.is_valid:
            assert validation.error is not None
            raise SqlEngineError(validation.error)

        cursor = connection.execute(validation.sql)
        rows, columns, duckdb_types, truncated = _collect_capped_rows(cursor, max_rows)
        payload_rows = [[_serialize_worker_value(v) for v in row] for row in rows]
        payload = {
            "sql": validation.sql,
            "columns": columns,
            "duckdb_types": duckdb_types,
            "rows": payload_rows,
            "row_count": len(payload_rows),
            "truncated": truncated,
        }
        _enforce_result_payload_size(payload)
        return payload
    finally:
        connection.close()


def _collect_capped_rows(
    cursor: duckdb.DuckDBPyConnection,
    max_rows: int,
) -> tuple[list[tuple[Any, ...]], list[str], list[str], bool]:
    """Collect at most max_rows+1 rows in worker, enforcing limits early."""
    columns = [str(item[0]) for item in (cursor.description or [])]
    duckdb_types = [str(item[1]) for item in (cursor.description or [])]
    if len(columns) > MAX_RESULT_COLUMNS:
        raise SqlEngineError(
            SqlError(
                "RESOURCE_LIMIT",
                f"Query returned too many columns ({len(columns)}). Maximum allowed is {MAX_RESULT_COLUMNS}.",
                {"column_count": len(columns), "max_columns": MAX_RESULT_COLUMNS},
            )
        )

    rows: list[tuple[Any, ...]] = []
    truncated = False
    remaining = max_rows + 1

    # Track an incremental JSON-safe payload size estimate to fail early on huge rows.
    estimated_bytes = 2  # []
    while remaining > 0:
        batch = cursor.fetchmany(remaining)
        if not batch:
            break
        for row in batch:
            normalized = tuple(row)
            rows.append(normalized)
            # Conservative size estimate: JSON of serialized row values.
            estimated_bytes += len(
                json.dumps([_serialize_worker_value(v) for v in normalized], ensure_ascii=False, allow_nan=False)
            ) + 1
            if estimated_bytes > MAX_RESULT_PAYLOAD_BYTES:
                raise SqlEngineError(
                    SqlError(
                        "RESULT_TOO_LARGE",
                        "Query result is too large to return safely. Add filters, aggregation, or a smaller LIMIT.",
                        {"max_payload_bytes": MAX_RESULT_PAYLOAD_BYTES},
                    )
                )
            remaining = (max_rows + 1) - len(rows)
            if remaining <= 0:
                break

    if len(rows) > max_rows:
        truncated = True
        rows = rows[:max_rows]

    return rows, columns, duckdb_types, truncated


def _serialize_worker_value(value: Any) -> Any:
    """Serialize worker values into JSON-safe transport payloads.

    Decimals/dates are tagged so the parent can restore Python types without
    precision loss.
    """
    if isinstance(value, dict):
        return {str(k): _serialize_worker_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_worker_value(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is pd.NA or value is pd.NaT:
        return None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return None
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        return {"__sql_type__": "decimal", "value": format(value, "f")}
    if isinstance(value, datetime):
        return {"__sql_type__": "datetime", "value": value.isoformat()}
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        return {"__sql_type__": "datetime", "value": value.isoformat()}
    if isinstance(value, date):
        return {"__sql_type__": "date", "value": value.isoformat()}
    if isinstance(value, pd.Timedelta):
        return {"__sql_type__": "string", "value": value.isoformat()}
    if isinstance(value, (bytes, bytearray)):
        return {"__sql_type__": "bytes", "value": bytes(value).hex()}
    if isinstance(value, np.datetime64):
        ts = pd.Timestamp(value)
        if pd.isna(ts):
            return None
        return {"__sql_type__": "datetime", "value": ts.isoformat()}
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    # Fallback: preserve as string (should be rare for SQL result scalars).
    return {"__sql_type__": "string", "value": str(value)}


def _enforce_result_payload_size(payload: dict[str, Any]) -> None:
    """Final guard: serialized payload must be <= configured max bytes."""
    try:
        serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except Exception as exc:
        raise SqlEngineError(
            SqlError(
                "WORKER_ERROR",
                "The SQL result could not be serialized safely.",
                {"type": type(exc).__name__},
            )
        ) from exc
    size = len(serialized.encode("utf-8"))
    if size > MAX_RESULT_PAYLOAD_BYTES:
        raise SqlEngineError(
            SqlError(
                "RESULT_TOO_LARGE",
                "Query result is too large to return safely. Add filters, aggregation, or a smaller LIMIT.",
                {"max_payload_bytes": MAX_RESULT_PAYLOAD_BYTES, "actual_payload_bytes": size},
            )
        )

def _error_result(
    sql: str,
    error: SqlError,
    started: float,
    limit_applied: int | None,
) -> SqlQueryResult:
    return SqlQueryResult(
        ok=False,
        sql=sql.strip() if isinstance(sql, str) else str(sql),
        dataframe=None,
        columns=[],
        row_count=0,
        execution_ms=(time.perf_counter() - started) * 1000,
        truncated=False,
        limit_applied=limit_applied,
        error=error,
    )


def _internal_error(message: str) -> SqlError:
    return SqlError("INTERNAL_ERROR", message)


def _map_exception(exc: Exception, sql: str, table_name: str) -> SqlError:
    """Map DuckDB/Python exceptions to stable, user-friendly errors."""
    if isinstance(exc, SqlEngineError):
        return exc.error

    message = str(exc)
    lower = message.lower()
    safe_details = {"type": type(exc).__name__}

    if "syntax error" in lower or "parser error" in lower:
        return SqlError(
            "INVALID_SQL",
            "The SQL query has a syntax error. Check the query and try again.",
            safe_details,
        )

    if "catalog error" in lower and "table" in lower:
        unknown = _extract_quoted_name(message)
        if unknown and unknown.lower() != table_name.lower():
            return SqlError(
                "UNKNOWN_TABLE",
                f"Table '{unknown}' is not available. Use '{table_name}' as the table name.",
                {"table": unknown},
            )
        return SqlError(
            "UNKNOWN_TABLE",
            f"The query references a table that is not available. Use '{table_name}'.",
            safe_details,
        )

    if "binder error" in lower and ("group by" in lower or "must appear in the group by clause" in lower or "aggregate" in lower or "aggregation" in lower):
        return SqlError(
            "INVALID_AGGREGATION",
            "The query has an invalid aggregation or GROUP BY clause.",
            safe_details,
        )

    if "binder error" in lower and "column" in lower:
        unknown = _extract_quoted_name(message)
        if unknown:
            return SqlError(
                "UNKNOWN_COLUMN",
                f"Column '{unknown}' was not found in the dataset.",
                {"column": unknown},
            )
        return SqlError("UNKNOWN_COLUMN", "The query references a column that does not exist.", safe_details)

    if "enable_external_access" in lower or ("permission" in lower and "file" in lower) or "external access" in lower:
        return SqlError(
            "EXTERNAL_ACCESS_DISABLED",
            "External file or system access is disabled for SQL queries.",
            safe_details,
        )

    if "only select" in lower or "read-only" in lower:
        return SqlError(
            "UNSUPPORTED_OPERATION",
            "Only read-only SELECT queries are allowed.",
            safe_details,
        )

    if "out of memory" in lower or "memory limit" in lower:
        return SqlError(
            "RESOURCE_LIMIT",
            "The query used too much memory. Try a simpler query or a smaller result.",
            safe_details,
        )

    if "interrupt" in lower or "timeout" in lower:
        return SqlError(
            "TIMEOUT",
            "The query was interrupted before it finished.",
            safe_details,
        )

    if isinstance(exc, duckdb.Error):
        return SqlError(
            "EXECUTION_ERROR",
            "The query could not be executed. Check the SQL and try again.",
            safe_details,
        )

    return _internal_error("An unexpected SQL engine error occurred.")


def _extract_quoted_name(message: str) -> str | None:
    match = re.search(r'"([^"]+)"', message)
    if match:
        return match.group(1)
    match = re.search(r"'([^']+)'", message)
    if match:
        return match.group(1)
    return None


__all__ = [
    "DEFAULT_MAX_ROWS",
    "DEFAULT_TABLE_NAME",
    "DEFAULT_TIMEOUT_SECONDS",
    "HARD_MAX_ROWS",
    "MAX_RESULT_COLUMNS",
    "MAX_RESULT_PAYLOAD_BYTES",
    "MAX_TIMEOUT_SECONDS",
    "SqlColumnSchema",
    "SqlEngineError",
    "SqlError",
    "SqlQueryRequest",
    "SqlQueryResult",
    "SqlSchema",
    "SqlValidationResult",
    "execute_query",
    "get_schema",
    "validate_query",
]
