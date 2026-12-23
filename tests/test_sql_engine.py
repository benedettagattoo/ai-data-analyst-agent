"""Tests for the DuckDB SQL engine (Phase 1)."""

from __future__ import annotations

import json

import duckdb
import pandas as pd
import pytest

from src.data_loader import load_csv
from src.sql_engine import (
    DEFAULT_MAX_ROWS,
    HARD_MAX_ROWS,
    SqlEngineError,
    SqlQueryRequest,
    execute_query,
    get_schema,
    validate_query,
)
from src.ui.sample_data import SAMPLE_DATASET_PATH


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5, 6],
            "order_date": [
                "2024-01-10",
                "2024-01-15",
                "2024-02-01",
                "2025-03-05",
                "2025-03-06",
                "2025-03-07",
            ],
            "customer_id": ["C1", "C2", "C1", "C3", "C2", "C4"],
            "country": ["FR", "DE", "FR", None, "DE", "ES"],
            "category": ["A", "A", "B", "B", "A", "B"],
            "revenue": [100.0, 200.0, 50.0, 80.0, 20.0, 300.0],
            "profit": [20.0, 50.0, 5.0, 10.0, -5.0, 60.0],
            "status": [
                "Delivered",
                "Delivered",
                "Cancelled",
                "Delivered",
                "Cancelled",
                "Delivered",
            ],
        }
    )


@pytest.fixture()
def ecommerce_df() -> pd.DataFrame:
    return load_csv(SAMPLE_DATASET_PATH)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_get_schema_returns_expected_metadata(sample_df: pd.DataFrame) -> None:
    schema = get_schema(sample_df)

    assert schema.table_name == "dataset"
    assert schema.row_count == 6
    names = [c.name for c in schema.columns]
    assert names == list(sample_df.columns)

    by_name = {c.name: c for c in schema.columns}
    assert by_name["country"].pandas_dtype == "object"
    assert "VARCHAR" in by_name["country"].duckdb_type.upper()
    assert by_name["country"].observed_missing_count == 1
    assert by_name["country"].sql_nullable in {True, False, None}

    assert by_name["revenue"].pandas_dtype == "float64"
    assert "DOUBLE" in by_name["revenue"].duckdb_type.upper() or "FLOAT" in by_name["revenue"].duckdb_type.upper()
    assert by_name["revenue"].observed_missing_count == 0

    payload = schema.to_dict()
    assert payload["table_name"] == "dataset"
    assert payload["row_count"] == 6
    assert isinstance(payload["columns"][0], dict)

    prompt = schema.to_prompt_text()
    assert "Table: dataset (6 rows)" in prompt
    assert "country" in prompt
    assert "pandas=object" in prompt
    assert "FR" not in prompt


def test_get_schema_does_not_mutate_dataframe(sample_df: pd.DataFrame) -> None:
    original = sample_df.copy(deep=True)
    get_schema(sample_df)
    pd.testing.assert_frame_equal(sample_df, original)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_validate_query_accepts_simple_select(sample_df: pd.DataFrame) -> None:
    result = validate_query("SELECT country, revenue FROM dataset", sample_df)
    assert result.is_valid is True
    assert result.error is None
    assert result.statement_type == "SELECT"


def test_validate_query_accepts_cte(sample_df: pd.DataFrame) -> None:
    sql = """
    WITH totals AS (
        SELECT country, SUM(revenue) AS total_revenue
        FROM dataset
        GROUP BY country
    )
    SELECT * FROM totals ORDER BY total_revenue DESC
    """
    result = validate_query(sql, sample_df)
    assert result.is_valid is True


def test_validate_query_rejects_empty_query(sample_df: pd.DataFrame) -> None:
    result = validate_query("   \n\t  ", sample_df)
    assert result.is_valid is False
    assert result.error is not None
    assert result.error.code == "EMPTY_QUERY"


def test_validate_query_rejects_multiple_statements(sample_df: pd.DataFrame) -> None:
    result = validate_query("SELECT 1; SELECT 2", sample_df)
    assert result.is_valid is False
    assert result.error is not None
    assert result.error.code == "MULTI_STATEMENT"


def test_validate_query_rejects_non_read_only_operations(sample_df: pd.DataFrame) -> None:
    bad_queries = [
        "DROP TABLE dataset",
        "DELETE FROM dataset",
        "INSERT INTO dataset VALUES (1)",
        "UPDATE dataset SET revenue = 0",
        "CREATE TABLE x AS SELECT 1",
        "COPY dataset TO 'out.csv'",
        "ATTACH 'x.db' AS x",
        "INSTALL httpfs",
        "LOAD httpfs",
        "PRAGMA show_tables",
    ]
    for sql in bad_queries:
        result = validate_query(sql, sample_df)
        assert result.is_valid is False, sql
        assert result.error is not None
        assert result.error.code in {"UNSUPPORTED_OPERATION", "INVALID_SQL", "EXECUTION_ERROR", "EXTERNAL_ACCESS_DISABLED", "UNKNOWN_TABLE"}


def test_validate_query_rejects_unknown_column_and_table(sample_df: pd.DataFrame) -> None:
    missing_col = validate_query("SELECT not_a_column FROM dataset", sample_df)
    assert missing_col.is_valid is False
    assert missing_col.error is not None
    assert missing_col.error.code == "UNKNOWN_COLUMN"
    assert "not_a_column" in missing_col.error.message

    missing_table = validate_query("SELECT * FROM other_table", sample_df)
    assert missing_table.is_valid is False
    assert missing_table.error is not None
    assert missing_table.error.code == "UNKNOWN_TABLE"


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def test_execute_simple_select(sample_df: pd.DataFrame) -> None:
    result = execute_query(sample_df, "SELECT order_id, country, revenue FROM dataset WHERE revenue >= 100 ORDER BY order_id")
    assert result.ok is True
    assert result.error is None
    assert result.columns == ["order_id", "country", "revenue"]
    assert result.row_count == 3
    assert result.truncated is False
    assert result.execution_ms >= 0
    assert result.dataframe is not None
    assert result.dataframe["order_id"].tolist() == [1, 2, 6]


def test_execute_with_filter_group_by_having_order_limit(sample_df: pd.DataFrame) -> None:
    sql = """
    SELECT country, SUM(revenue) AS total_revenue, COUNT(*) AS n
    FROM dataset
    WHERE status = 'Delivered'
    GROUP BY country
    HAVING SUM(revenue) >= 100
    ORDER BY total_revenue DESC
    LIMIT 2
    """
    result = execute_query(sample_df, sql)
    assert result.ok is True
    df = result.dataframe
    assert df is not None
    assert df["country"].tolist() == ["ES", "DE"]
    assert df["total_revenue"].tolist() == [300.0, 200.0]
    assert df["n"].tolist() == [1, 1]


def test_execute_cte_window_and_date_functions(sample_df: pd.DataFrame) -> None:
    sql = """
    WITH monthly AS (
        SELECT
            DATE_TRUNC('month', CAST(order_date AS DATE)) AS month,
            SUM(revenue) AS monthly_revenue
        FROM dataset
        GROUP BY 1
    )
    SELECT
        CAST(month AS DATE) AS month,
        monthly_revenue,
        SUM(monthly_revenue) OVER (ORDER BY month) AS running_revenue,
        ROW_NUMBER() OVER (ORDER BY month) AS rn
    FROM monthly
    ORDER BY month
    """
    result = execute_query(sample_df, sql)
    assert result.ok is True
    df = result.dataframe
    assert df is not None
    assert df["rn"].tolist() == [1, 2, 3]
    assert df["monthly_revenue"].tolist() == [300.0, 50.0, 400.0]
    assert df["running_revenue"].tolist() == [300.0, 350.0, 750.0]


def test_execute_subquery_and_case_when(sample_df: pd.DataFrame) -> None:
    sql = """
    SELECT category, revenue_band, COUNT(*) AS n
    FROM (
        SELECT
            category,
            CASE WHEN revenue >= 100 THEN 'high' ELSE 'low' END AS revenue_band
        FROM dataset
    ) t
    GROUP BY category, revenue_band
    ORDER BY category, revenue_band
    """
    result = execute_query(sample_df, sql)
    assert result.ok is True
    df = result.dataframe
    assert df is not None
    assert df.to_dict(orient="records") == [
        {"category": "A", "revenue_band": "high", "n": 2},
        {"category": "A", "revenue_band": "low", "n": 1},
        {"category": "B", "revenue_band": "high", "n": 1},
        {"category": "B", "revenue_band": "low", "n": 2},
    ]


def test_count_star_vs_count_column_with_missing_values(sample_df: pd.DataFrame) -> None:
    result = execute_query(sample_df, "SELECT COUNT(*) AS total_rows, COUNT(country) AS non_null_country FROM dataset")
    assert result.ok is True
    df = result.dataframe
    assert df is not None
    assert df.iloc[0].to_dict() == {"total_rows": 6, "non_null_country": 5}


def test_missing_values_and_empty_results(sample_df: pd.DataFrame) -> None:
    missing = execute_query(sample_df, "SELECT order_id, country FROM dataset WHERE country IS NULL ORDER BY order_id")
    assert missing.ok is True
    assert missing.dataframe is not None
    assert missing.dataframe["order_id"].tolist() == [4]
    assert pd.isna(missing.dataframe["country"].iloc[0])

    empty = execute_query(sample_df, "SELECT * FROM dataset WHERE revenue > 999999")
    assert empty.ok is True
    assert empty.dataframe is not None
    assert empty.row_count == 0
    assert empty.columns == list(sample_df.columns)
    assert empty.truncated is False


def test_duplicate_rows_are_preserved() -> None:
    df = pd.DataFrame({"a": [1, 1, 1], "b": ["x", "x", "x"]})
    result = execute_query(df, "SELECT * FROM dataset")
    assert result.ok is True
    assert result.dataframe is not None
    assert len(result.dataframe) == 3


def test_result_truncation_and_max_rows() -> None:
    df = pd.DataFrame({"n": range(25)})
    result = execute_query(df, SqlQueryRequest(sql="SELECT n FROM dataset ORDER BY n", max_rows=10))
    assert result.ok is True
    assert result.dataframe is not None
    assert result.row_count == 10
    assert result.truncated is True
    assert result.limit_applied == 10
    assert result.dataframe["n"].tolist() == list(range(10))


def test_limit_smaller_than_cap_is_preserved() -> None:
    df = pd.DataFrame({"n": range(25)})
    result = execute_query(df, SqlQueryRequest(sql="SELECT n FROM dataset ORDER BY n LIMIT 5", max_rows=10))
    assert result.ok is True
    assert result.dataframe is not None
    assert result.row_count == 5
    assert result.truncated is False


def test_invalid_sql_returns_structured_error(sample_df: pd.DataFrame) -> None:
    result = execute_query(sample_df, "SELEC * FRM dataset")
    assert result.ok is False
    assert result.dataframe is None
    assert result.error is not None
    assert result.error.code == "INVALID_SQL"
    assert "traceback" not in result.error.message.lower()


def test_unknown_column_and_table_execution_errors(sample_df: pd.DataFrame) -> None:
    bad_col = execute_query(sample_df, "SELECT nope FROM dataset")
    assert bad_col.ok is False
    assert bad_col.error is not None
    assert bad_col.error.code == "UNKNOWN_COLUMN"

    bad_table = execute_query(sample_df, "SELECT * FROM nope")
    assert bad_table.ok is False
    assert bad_table.error is not None
    assert bad_table.error.code == "UNKNOWN_TABLE"


def test_invalid_aggregation_returns_structured_error(sample_df: pd.DataFrame) -> None:
    result = execute_query(sample_df, "SELECT country, revenue, SUM(revenue) FROM dataset GROUP BY country")
    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "INVALID_AGGREGATION"


def test_rejects_non_select_and_multiple_statements(sample_df: pd.DataFrame) -> None:
    multi = execute_query(sample_df, "SELECT 1; SELECT 2")
    assert multi.ok is False
    assert multi.error is not None
    assert multi.error.code == "MULTI_STATEMENT"

    delete = execute_query(sample_df, "DELETE FROM dataset")
    assert delete.ok is False
    assert delete.error is not None
    assert delete.error.code in {"UNSUPPORTED_OPERATION", "INVALID_SQL", "EXECUTION_ERROR"}


def test_external_access_is_disabled(sample_df: pd.DataFrame) -> None:
    result = execute_query(
        sample_df,
        "SELECT * FROM read_csv_auto('data/sample/ecommerce_sales_sample.csv')",
    )
    assert result.ok is False
    assert result.error is not None
    assert result.error.code in {"EXTERNAL_ACCESS_DISABLED", "UNSUPPORTED_OPERATION", "UNKNOWN_TABLE", "EXECUTION_ERROR"}


def test_dataframe_is_not_mutated_by_execution(sample_df: pd.DataFrame) -> None:
    original = sample_df.copy(deep=True)
    result = execute_query(sample_df, "SELECT country, SUM(revenue) AS total FROM dataset GROUP BY country")
    assert result.ok is True
    pd.testing.assert_frame_equal(sample_df, original)


# ---------------------------------------------------------------------------
# Refactor-focused regression tests
# ---------------------------------------------------------------------------


def test_request_validation() -> None:
    with pytest.raises(TypeError):
        SqlQueryRequest(sql=123)  # type: ignore[arg-type]
    with pytest.raises(SqlEngineError):
        SqlQueryRequest(sql="SELECT 1", max_rows=True)  # type: ignore[arg-type]
    with pytest.raises(SqlEngineError):
        SqlQueryRequest(sql="SELECT 1", max_rows=0)
    with pytest.raises(SqlEngineError):
        SqlQueryRequest(sql="SELECT 1", max_rows=HARD_MAX_ROWS + 1)

    bad = execute_query(pd.DataFrame({"a": [1]}), "SELECT * FROM dataset", table_name="other")
    assert bad.ok is False
    assert bad.error is not None
    assert bad.error.code == "INVALID_PARAMETER"

    bad_request = execute_query(pd.DataFrame({"a": [1]}), 123)  # type: ignore[arg-type]
    assert bad_request.ok is False
    assert bad_request.error is not None
    assert bad_request.error.code == "INVALID_PARAMETER"

    # Boundary validation: malformed request object is handled as structured error.
    bad_req_obj = SqlQueryRequest.__new__(SqlQueryRequest)
    object.__setattr__(bad_req_obj, "sql", "SELECT * FROM dataset")
    object.__setattr__(bad_req_obj, "max_rows", True)
    bad_boundary = execute_query(pd.DataFrame({"a": [1]}), bad_req_obj)
    assert bad_boundary.ok is False
    assert bad_boundary.error is not None
    assert bad_boundary.error.code == "INVALID_PARAMETER"


def test_to_dict_row_limit_validation() -> None:
    df = pd.DataFrame({"a": [1, 2]})
    result = execute_query(df, "SELECT * FROM dataset")
    assert result.ok is True

    for bad in [-1, True, 1.5, "10", HARD_MAX_ROWS + 1]:
        with pytest.raises(ValueError):
            result.to_dict(include_rows=True, row_limit=bad)  # type: ignore[arg-type]

    payload = result.to_dict(include_rows=True, row_limit=0)
    assert payload["rows"] == []


def test_to_dict_json_precision_and_strict_compatibility() -> None:
    from decimal import Decimal

    df = pd.DataFrame(
        {
            "small": [1.23e-11],
            "bigint": [9007199254740993],
            "decimal": [Decimal("0.10")],
            "missing": [pd.NA],
            "nan": [float("nan")],
            "inf": [float("inf")],
            "ts": [pd.Timestamp("2024-01-02T03:04:05")],
            "date": [pd.Timestamp("2024-01-02").date()],
        }
    )

    result = execute_query(df, "SELECT * FROM dataset")
    assert result.ok is True
    payload = result.to_dict(include_rows=True)
    row = payload["rows"][0]

    assert row["small"] == 1.23e-11
    assert row["small"] != 0
    assert row["bigint"] == 9007199254740993
    assert row["decimal"] == "0.10"
    assert row["missing"] is None
    assert row["nan"] is None
    assert row["inf"] is None
    assert str(row["ts"]).startswith("2024-01-02T03:04:05")
    assert row["date"] == "2024-01-02"

    json.dumps(payload, allow_nan=False)


def test_fetch_capped_dataframe_fetches_only_needed_rows() -> None:
    from src.sql_engine import _fetch_capped_dataframe

    class TrackingCursor:
        def __init__(self, total: int) -> None:
            self.total = total
            self.pos = 0
            self.fetchmany_sizes: list[int] = []
            self.description = [("n", "BIGINT", None, None, None, None, None)]

        def fetchmany(self, size: int):
            self.fetchmany_sizes.append(size)
            if self.pos >= self.total:
                return []
            take = min(size, self.total - self.pos)
            rows = [(i,) for i in range(self.pos, self.pos + take)]
            self.pos += take
            return rows

    cases = [
        (1, 0, 0, False, 0),
        (1, 1, 1, False, 1),
        (1, 2, 1, True, 2),
        (10, 9, 9, False, 9),
        (10, 10, 10, False, 10),
        (10, 11, 10, True, 11),
        (1000, 999, 999, False, 999),
        (1000, 1000, 1000, False, 1000),
        (1000, 1001, 1000, True, 1001),
        (1024, 1024, 1024, False, 1024),
        (1024, 1025, 1024, True, 1025),
        (1025, 1025, 1025, False, 1025),
        (1025, 1026, 1025, True, 1026),
    ]

    for max_rows, total, expected_rows, expected_truncated, expected_fetched in cases:
        cur = TrackingCursor(total)
        df, truncated = _fetch_capped_dataframe(cur, max_rows)
        assert len(df) == expected_rows
        assert truncated is expected_truncated
        assert cur.pos == expected_fetched
        assert cur.pos <= max_rows + 1
        assert cur.fetchmany_sizes[0] == max_rows + 1


def test_sql_result_type_preservation_nullable_bigint_and_decimal() -> None:
    df = pd.DataFrame({"id": [1]})
    result = execute_query(
        df,
        """
        SELECT * FROM (
            VALUES
                (9007199254740993::BIGINT, 1.23::DECIMAL(18,4), NULL::BIGINT),
                (NULL::BIGINT, 2.00::DECIMAL(18,4), 42::BIGINT)
        ) t(big_id, amount, maybe_id)
        """,
    )
    assert result.ok is True
    out = result.dataframe
    assert out is not None
    assert str(out["big_id"].dtype) == "Int64"
    assert str(out["maybe_id"].dtype) == "Int64"
    assert out["big_id"].iloc[0] == 9007199254740993
    assert pd.isna(out["big_id"].iloc[1])
    assert pd.isna(out["maybe_id"].iloc[0])
    assert out["maybe_id"].iloc[1] == 42

    assert str(out["amount"].dtype) == "object"
    from decimal import Decimal

    assert out["amount"].iloc[0] == Decimal("1.2300")
    assert out["amount"].iloc[1] == Decimal("2.0000")


def test_empty_result_preserves_columns_and_types() -> None:
    df = pd.DataFrame({"id": [1, 2]})
    result = execute_query(
        df,
        "SELECT CAST(id AS BIGINT) AS id, CAST(NULL AS VARCHAR) AS label FROM dataset WHERE id = -1",
    )
    assert result.ok is True
    out = result.dataframe
    assert out is not None
    assert out.empty
    assert out.columns.tolist() == ["id", "label"]
    assert str(out["id"].dtype) == "Int64"


def test_connection_lifecycle_one_connection_per_worker(monkeypatch: pytest.MonkeyPatch, sample_df: pd.DataFrame) -> None:
    """Parent opens no DuckDB connections; worker opens exactly one per execution."""
    from src.sql_engine import _run_query_in_worker

    real_connect = duckdb.connect
    connections = []

    class TrackingConnection:
        def __init__(self, conn):
            self._conn = conn
            self.closed = False

        def close(self):
            self.closed = True
            return self._conn.close()

        def __getattr__(self, name):
            return getattr(self._conn, name)

    def tracked_connect(*args, **kwargs):
        conn = TrackingConnection(real_connect(*args, **kwargs))
        connections.append(conn)
        return conn

    monkeypatch.setattr(duckdb, "connect", tracked_connect)

    # Public execute_query() runs in a spawned worker: parent opens zero connections.
    result = execute_query(sample_df, "SELECT COUNT(*) AS n FROM dataset")
    assert result.ok is True
    assert len(connections) == 0

    # Inside the worker execution boundary, validation + execution share one connection.
    payload = _run_query_in_worker(
        df=sample_df,
        sql="SELECT COUNT(*) AS n FROM dataset",
        max_rows=DEFAULT_MAX_ROWS,
        table_name="dataset",
    )
    assert payload["rows"] == [[6]]
    assert len(connections) == 1
    assert connections[0].closed is True


def test_connection_lifecycle_validate_query_and_failures(monkeypatch: pytest.MonkeyPatch, sample_df: pd.DataFrame) -> None:
    """Public validate_query and worker failures always close their connections."""
    from src.sql_engine import _run_query_in_worker

    real_connect = duckdb.connect
    connections = []

    class TrackingConnection:
        def __init__(self, conn):
            self._conn = conn
            self.closed = False

        def close(self):
            self.closed = True
            return self._conn.close()

        def __getattr__(self, name):
            return getattr(self._conn, name)

    def tracked_connect(*args, **kwargs):
        conn = TrackingConnection(real_connect(*args, **kwargs))
        connections.append(conn)
        return conn

    monkeypatch.setattr(duckdb, "connect", tracked_connect)

    # Public validate_query still works in parent and uses its own connection.
    validation = validate_query("SELECT * FROM dataset", sample_df)
    assert validation.is_valid is True
    assert len(connections) == 1
    assert connections[0].closed is True

    # Worker failure path closes its connection.
    with pytest.raises(Exception):
        _run_query_in_worker(
            df=sample_df,
            sql="SELECT missing_col FROM dataset",
            max_rows=DEFAULT_MAX_ROWS,
            table_name="dataset",
        )
    assert len(connections) == 2
    assert all(c.closed for c in connections)

    # Independent worker execution gets a fresh connection.
    payload = _run_query_in_worker(
        df=sample_df,
        sql="SELECT 1 AS x",
        max_rows=DEFAULT_MAX_ROWS,
        table_name="dataset",
    )
    assert payload["rows"] == [[1]]
    assert len(connections) == 3
    assert all(c.closed for c in connections)


def test_validation_reliability_fail_closed_on_tokenization(monkeypatch: pytest.MonkeyPatch, sample_df: pd.DataFrame) -> None:
    import src.sql_engine as sql_engine

    def boom(_sql: str):
        raise RuntimeError("tokenizer unavailable")

    monkeypatch.setattr(sql_engine.duckdb, "tokenize", boom)
    result = validate_query("SELECT * FROM dataset", sample_df)
    assert result.is_valid is False
    assert result.error is not None
    assert result.error.code == "INVALID_SQL"


def test_required_duckdb_security_settings_are_applied() -> None:
    from src.sql_engine import _create_configured_connection, REQUIRED_SECURITY_SETTINGS

    con = _create_configured_connection()
    try:
        for name, expected in REQUIRED_SECURITY_SETTINGS.items():
            row = con.execute("SELECT value FROM duckdb_settings() WHERE name = ?", [name]).fetchone()
            assert row is not None
            actual = str(row[0]).lower()
            if isinstance(expected, bool):
                assert actual == ("true" if expected else "false")
            elif name == "threads":
                assert actual == "2"
            elif name == "memory_limit":
                assert "mib" in actual or "mb" in actual or "gib" in actual
        locked = con.execute("SELECT value FROM duckdb_settings() WHERE name='lock_configuration'").fetchone()
        assert locked is not None
        assert str(locked[0]).lower() == "true"
    finally:
        con.close()


def test_restricted_operations_return_policy_errors(sample_df: pd.DataFrame) -> None:
    cases = [
        ("DROP TABLE dataset", {"UNSUPPORTED_OPERATION"}),
        ("DELETE FROM dataset", {"UNSUPPORTED_OPERATION"}),
        ("COPY dataset TO 'out.csv'", {"UNSUPPORTED_OPERATION", "EXTERNAL_ACCESS_DISABLED"}),
        ("INSTALL httpfs", {"UNSUPPORTED_OPERATION", "EXTERNAL_ACCESS_DISABLED"}),
        ("LOAD httpfs", {"UNSUPPORTED_OPERATION", "EXTERNAL_ACCESS_DISABLED"}),
        ("ATTACH 'x.db' AS x", {"UNSUPPORTED_OPERATION", "EXTERNAL_ACCESS_DISABLED"}),
        ("SELECT * FROM read_csv_auto('data/sample/ecommerce_sales_sample.csv')", {"EXTERNAL_ACCESS_DISABLED"}),
        ("SELECT * FROM information_schema.tables", {"UNKNOWN_TABLE"}),
    ]
    for sql, allowed_codes in cases:
        result = execute_query(sample_df, sql)
        assert result.ok is False, sql
        assert result.error is not None
        assert result.error.code in allowed_codes, (sql, result.error)


# ---------------------------------------------------------------------------
# Integration tests against real synthetic dataset
# ---------------------------------------------------------------------------


def test_integration_total_revenue_by_country_matches_pandas(ecommerce_df: pd.DataFrame) -> None:
    sql = """
    SELECT country,
           ROUND(SUM(revenue), 2) AS total_revenue,
           COUNT(*) AS order_count
    FROM dataset
    GROUP BY country
    ORDER BY total_revenue DESC, country
    """
    result = execute_query(ecommerce_df, sql)
    assert result.ok is True
    sql_df = result.dataframe.reset_index(drop=True)
    expected = (
        ecommerce_df.groupby("country", dropna=False, as_index=False)
        .agg(total_revenue=("revenue", "sum"), order_count=("order_id", "size"))
    )
    expected["total_revenue"] = expected["total_revenue"].round(2)
    expected = expected.sort_values(["total_revenue", "country"], ascending=[False, True]).reset_index(drop=True)
    pd.testing.assert_frame_equal(sql_df, expected, check_dtype=False)


def test_integration_monthly_revenue_matches_pandas(ecommerce_df: pd.DataFrame) -> None:
    sql = """
    SELECT
        EXTRACT('year' FROM CAST(order_date AS DATE))::INTEGER AS year,
        EXTRACT('month' FROM CAST(order_date AS DATE))::INTEGER AS month,
        ROUND(SUM(revenue), 2) AS monthly_revenue
    FROM dataset
    GROUP BY 1, 2
    ORDER BY 1, 2
    """
    result = execute_query(ecommerce_df, sql)
    assert result.ok is True
    sql_df = result.dataframe.reset_index(drop=True)
    d = ecommerce_df.copy()
    d["order_date"] = pd.to_datetime(d["order_date"])
    d["year"] = d["order_date"].dt.year.astype("int64")
    d["month"] = d["order_date"].dt.month.astype("int64")
    expected = d.groupby(["year", "month"], as_index=False).agg(monthly_revenue=("revenue", "sum"))
    expected["monthly_revenue"] = expected["monthly_revenue"].round(2)
    expected = expected.sort_values(["year", "month"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(sql_df, expected, check_dtype=False)


def test_integration_avg_profit_by_category_excluding_cancelled_matches_pandas(ecommerce_df: pd.DataFrame) -> None:
    sql = """
    SELECT category,
           ROUND(AVG(profit), 2) AS avg_profit,
           ROUND(SUM(profit), 2) AS total_profit,
           COUNT(*) AS order_count
    FROM dataset
    WHERE order_status <> 'Cancelled'
    GROUP BY category
    ORDER BY avg_profit DESC, category NULLS LAST
    """
    result = execute_query(ecommerce_df, sql)
    assert result.ok is True
    sql_df = result.dataframe.reset_index(drop=True)
    d = ecommerce_df[ecommerce_df["order_status"] != "Cancelled"]
    expected = (
        d.groupby("category", dropna=False, as_index=False)
        .agg(avg_profit=("profit", "mean"), total_profit=("profit", "sum"), order_count=("order_id", "size"))
    )
    expected["avg_profit"] = expected["avg_profit"].round(2)
    expected["total_profit"] = expected["total_profit"].round(2)
    expected = expected.sort_values(["avg_profit", "category"], ascending=[False, True], na_position="last").reset_index(drop=True)
    sql_df["category"] = sql_df["category"].where(sql_df["category"].notna(), None)
    expected["category"] = expected["category"].where(expected["category"].notna(), None)
    pd.testing.assert_frame_equal(sql_df, expected, check_dtype=False)


def test_integration_top_10_customers_matches_pandas(ecommerce_df: pd.DataFrame) -> None:
    sql = """
    SELECT customer_id,
           ROUND(SUM(revenue), 2) AS total_spending,
           COUNT(*) AS order_count
    FROM dataset
    GROUP BY customer_id
    ORDER BY total_spending DESC, customer_id
    LIMIT 10
    """
    result = execute_query(ecommerce_df, sql)
    assert result.ok is True
    sql_df = result.dataframe.reset_index(drop=True)
    expected = (
        ecommerce_df.groupby("customer_id", as_index=False)
        .agg(total_spending=("revenue", "sum"), order_count=("order_id", "size"))
    )
    expected["total_spending"] = expected["total_spending"].round(2)
    expected = expected.sort_values(["total_spending", "customer_id"], ascending=[False, True]).head(10).reset_index(drop=True)
    pd.testing.assert_frame_equal(sql_df, expected, check_dtype=False)


def test_integration_revenue_contribution_pct_matches_pandas(ecommerce_df: pd.DataFrame) -> None:
    sql = """
    SELECT country,
           ROUND(SUM(revenue), 2) AS total_revenue,
           ROUND(SUM(revenue) / NULLIF(SUM(SUM(revenue)) OVER (), 0) * 100, 4) AS revenue_contribution_pct
    FROM dataset
    GROUP BY country
    ORDER BY revenue_contribution_pct DESC, country
    """
    result = execute_query(ecommerce_df, sql)
    assert result.ok is True
    sql_df = result.dataframe.reset_index(drop=True)
    expected = ecommerce_df.groupby("country", as_index=False).agg(total_revenue=("revenue", "sum"))
    expected["total_revenue"] = expected["total_revenue"].round(2)
    total = float(expected["total_revenue"].sum())
    expected["revenue_contribution_pct"] = (expected["total_revenue"] / total * 100).round(4)
    expected = expected.sort_values(["revenue_contribution_pct", "country"], ascending=[False, True]).reset_index(drop=True)
    pd.testing.assert_frame_equal(sql_df, expected, check_dtype=False)


def test_integration_dataset_revenue_total(ecommerce_df: pd.DataFrame) -> None:
    result = execute_query(ecommerce_df, "SELECT ROUND(SUM(revenue), 2) AS total_revenue FROM dataset")
    assert result.ok is True
    total = float(result.dataframe["total_revenue"].iloc[0])
    assert total == pytest.approx(1560182.29, abs=0.01)


# ---------------------------------------------------------------------------
# Phase 2: worker isolation, timeout and resource limits
# ---------------------------------------------------------------------------

import os
import sys
import time

from src.sql_engine import (
    DEFAULT_TIMEOUT_SECONDS,
    MAX_RESULT_COLUMNS,
    MAX_RESULT_PAYLOAD_BYTES,
    MAX_TIMEOUT_SECONDS,
    SqlError,
)

SPAWNED_CHILD_PIDS: list[int] = []


SPAWNED_CHILD_PIDS: list[int] = []


def _launch_recording_worker(child_conn, worker_callable):
    """Wrap the internal launcher to record child PIDs for cleanup assertions."""
    from src import sql_engine

    assert _ORIGINAL_LAUNCHER is not None
    proc = _ORIGINAL_LAUNCHER(child_conn, worker_callable)
    if proc.pid is not None:
        SPAWNED_CHILD_PIDS.append(proc.pid)
    return proc


_ORIGINAL_LAUNCHER = None


def _install_pid_recorder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Record child PIDs without altering multiprocessing internals."""
    global _ORIGINAL_LAUNCHER
    from src import sql_engine

    _ORIGINAL_LAUNCHER = sql_engine._launch_worker
    SPAWNED_CHILD_PIDS.clear()
    monkeypatch.setattr(sql_engine, "_launch_worker", _launch_recording_worker)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _execute_with_worker(df: pd.DataFrame, request: SqlQueryRequest, worker_name: str):
    """Run _execute_in_worker with a controlled top-level test worker callable."""
    from src.sql_engine import _execute_in_worker

    return _execute_in_worker(
        df,
        request,
        table_name="dataset",
        started=time.perf_counter(),
        worker_callable=f"tests.test_sql_engine:{worker_name}",
    )


def _controlled_startup_delay_worker(conn):
    """Simulate slow worker startup; never reads the task."""
    time.sleep(30)


def _controlled_serialization_delay_worker(conn):
    """Simulate slow task consumption; parent send blocks past deadline."""
    time.sleep(30)


def _controlled_execution_delay_worker(conn):
    """Simulate slow SQL execution after reading the task."""
    from src.sql_engine import _recv_framed_message

    status, _task = _recv_framed_message(conn, None, None)
    if status == "ok":
        time.sleep(30)


def _controlled_result_transfer_delay_worker(conn):
    """Simulate slow result transfer after sending a partial response header."""
    import struct
    from src.sql_engine import _recv_framed_message

    status, _task = _recv_framed_message(conn, None, None)
    if status == "ok":
        os.write(conn.fileno(), struct.pack("!Q", 2 * 1024 * 1024))
        time.sleep(30)


def _controlled_crash_worker(conn):
    """Simulate unexpected worker termination."""
    os._exit(17)


def test_default_timeout_and_request_validation() -> None:
    req = SqlQueryRequest(sql="SELECT 1")
    assert req.timeout_seconds == DEFAULT_TIMEOUT_SECONDS
    assert DEFAULT_TIMEOUT_SECONDS == 5.0
    assert MAX_TIMEOUT_SECONDS == 30.0

    for bad in [0, -1, -0.5, True, False, "5", float("nan"), float("inf"), float("-inf"), 30.1]:
        with pytest.raises(SqlEngineError) as exc_info:
            SqlQueryRequest(sql="SELECT 1", timeout_seconds=bad)
        assert exc_info.value.error.code == "INVALID_PARAMETER"

    # Execution-boundary validation for malformed request objects.
    bad_req_obj = SqlQueryRequest.__new__(SqlQueryRequest)
    object.__setattr__(bad_req_obj, "sql", "SELECT 1")
    object.__setattr__(bad_req_obj, "max_rows", 10)
    object.__setattr__(bad_req_obj, "timeout_seconds", float("inf"))
    df = pd.DataFrame({"a": [1]})
    bad_result = execute_query(df, bad_req_obj)
    assert bad_result.ok is False
    assert bad_result.error is not None
    assert bad_result.error.code == "INVALID_PARAMETER"


def test_isolated_execution_and_success_cleanup(monkeypatch: pytest.MonkeyPatch, sample_df: pd.DataFrame) -> None:
    _install_pid_recorder(monkeypatch)
    result = execute_query(sample_df, "SELECT country, SUM(revenue) AS r FROM dataset GROUP BY country ORDER BY country")
    assert result.ok is True
    assert result.row_count == 4
    assert len(SPAWNED_CHILD_PIDS) == 1
    assert not _pid_alive(SPAWNED_CHILD_PIDS[0])


def test_invalid_sql_inside_worker(sample_df: pd.DataFrame) -> None:
    result = execute_query(sample_df, "SELEC * FROM dataset")
    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "INVALID_SQL"
    assert "traceback" not in result.error.message.lower()
    assert "/Users/" not in result.error.message


@pytest.mark.parametrize(
    "worker_name",
    [
        "_controlled_startup_delay_worker",
        "_controlled_serialization_delay_worker",
        "_controlled_execution_delay_worker",
        "_controlled_result_transfer_delay_worker",
    ],
)
def test_timeout_enforcement_across_all_phases(
    monkeypatch: pytest.MonkeyPatch,
    worker_name: str,
) -> None:
    """Timeout covers startup, task serialization, execution, and result transfer."""
    _install_pid_recorder(monkeypatch)
    # Large enough DataFrame to force real pipe writes during task transfer.
    df = pd.DataFrame({"id": range(2000), "tag": ["x" * 300] * 2000})
    started = time.monotonic()
    result = _execute_with_worker(df, SqlQueryRequest(sql="SELECT * FROM dataset", timeout_seconds=0.6), worker_name)
    elapsed = time.monotonic() - started
    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "TIMEOUT"
    assert elapsed < 4.0
    assert len(SPAWNED_CHILD_PIDS) == 1
    assert not _pid_alive(SPAWNED_CHILD_PIDS[0])


def test_execution_after_previous_timeout(monkeypatch: pytest.MonkeyPatch, sample_df: pd.DataFrame) -> None:
    _install_pid_recorder(monkeypatch)
    timed_out = _execute_with_worker(
        sample_df,
        SqlQueryRequest(sql="SELECT 1", timeout_seconds=0.4),
        "_controlled_execution_delay_worker",
    )
    assert timed_out.ok is False
    assert timed_out.error is not None
    assert timed_out.error.code == "TIMEOUT"
    assert not _pid_alive(SPAWNED_CHILD_PIDS[0])

    # Normal execution still succeeds afterwards.
    ok = execute_query(sample_df, "SELECT COUNT(*) AS n FROM dataset")
    assert ok.ok is True
    assert ok.dataframe is not None
    assert ok.dataframe["n"].iloc[0] == 6


def test_unexpected_worker_termination_and_cleanup(monkeypatch: pytest.MonkeyPatch, sample_df: pd.DataFrame) -> None:
    _install_pid_recorder(monkeypatch)
    result = _execute_with_worker(
        sample_df,
        SqlQueryRequest(sql="SELECT 1", timeout_seconds=5.0),
        "_controlled_crash_worker",
    )
    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "WORKER_ERROR"
    assert len(SPAWNED_CHILD_PIDS) == 1
    assert not _pid_alive(SPAWNED_CHILD_PIDS[0])


def test_worker_startup_failure_returns_structured_error(monkeypatch: pytest.MonkeyPatch, sample_df: pd.DataFrame) -> None:
    """Invalid worker callable causes clean child exit -> WORKER_ERROR."""
    from src.sql_engine import _execute_in_worker

    result = _execute_in_worker(
        sample_df,
        SqlQueryRequest(sql="SELECT 1", timeout_seconds=5.0),
        table_name="dataset",
        started=time.perf_counter(),
        worker_callable="tests.test_sql_engine:missing_worker_callable",
    )
    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "WORKER_ERROR"
    assert "traceback" not in result.error.message.lower()
    assert "/Users/" not in result.error.message


def test_result_column_limit() -> None:
    df = pd.DataFrame({"a": [1]})
    columns_sql = ", ".join(f"1 AS c{i}" for i in range(MAX_RESULT_COLUMNS + 1))
    result = execute_query(df, f"SELECT {columns_sql}")
    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "RESOURCE_LIMIT"
    assert str(MAX_RESULT_COLUMNS) in result.error.message


def test_result_payload_limit_enforced_during_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.sql_engine import MAX_RESULT_PAYLOAD_BYTES as _orig, _collect_capped_rows, _enforce_result_payload_size

    class StubCursor:
        description = [("payload", "VARCHAR", None, None, None, None, None)]

        def fetchmany(self, size):
            return [("x" * 120,) for _ in range(min(size, 10))]

    monkeypatch.setattr("src.sql_engine.MAX_RESULT_PAYLOAD_BYTES", 200)
    with pytest.raises(SqlEngineError) as exc_info:
        _collect_capped_rows(StubCursor(), max_rows=10)
    assert exc_info.value.error.code == "RESULT_TOO_LARGE"

    # Final serialization guard.
    with pytest.raises(SqlEngineError) as exc_info2:
        _enforce_result_payload_size({"rows": [["x" * 500]]})
    assert exc_info2.value.error.code == "RESULT_TOO_LARGE"

    # Serialization failure guard.
    with pytest.raises(SqlEngineError) as exc_info3:
        _enforce_result_payload_size({"rows": [object()]})
    assert exc_info3.value.error.code == "WORKER_ERROR"


def test_large_but_permitted_result_transfer() -> None:
    n = 5000
    df = pd.DataFrame({"id": range(n), "tag": ["t" * 400] * n})
    result = execute_query(
        df,
        SqlQueryRequest(sql="SELECT id, tag FROM dataset ORDER BY id", max_rows=10000, timeout_seconds=15.0),
    )
    assert result.ok is True
    assert result.row_count == n
    assert result.truncated is False
    assert result.dataframe is not None
    assert result.dataframe["id"].iloc[-1] == n - 1
    assert result.dataframe["tag"].iloc[0] == "t" * 400
    assert result.execution_ms > 0


def test_multiple_sequential_independent_requests(sample_df: pd.DataFrame) -> None:
    for i in range(3):
        result = execute_query(sample_df, f"SELECT {i} AS marker, COUNT(*) AS n FROM dataset")
        assert result.ok is True
        assert result.dataframe is not None
        assert result.dataframe["marker"].iloc[0] == i
        assert result.dataframe["n"].iloc[0] == 6


def test_worker_preserves_nullable_values_decimals_and_timestamps() -> None:
    df = pd.DataFrame({"id": [1]})
    result = execute_query(
        df,
        """
        SELECT
            9007199254740993::BIGINT AS big_id,
            NULL::BIGINT AS missing_id,
            1.23::DECIMAL(18,4) AS amount,
            TIMESTAMP '2024-01-02 03:04:05' AS ts,
            DATE '2024-01-02' AS dt
        """,
    )
    assert result.ok is True
    out = result.dataframe
    assert out is not None
    assert str(out["big_id"].dtype) == "Int64"
    assert out["big_id"].iloc[0] == 9007199254740993
    assert pd.isna(out["missing_id"].iloc[0])
    assert str(out["missing_id"].dtype) == "Int64"
    from decimal import Decimal

    assert out["amount"].iloc[0] == Decimal("1.2300")
    assert pd.Timestamp(out["ts"].iloc[0]) == pd.Timestamp("2024-01-02 03:04:05")
    assert str(out["dt"].iloc[0]) == "2024-01-02"

    payload = result.to_dict(include_rows=True)
    import json

    json.dumps(payload, allow_nan=False)
    assert payload["rows"][0]["big_id"] == 9007199254740993
    assert payload["rows"][0]["amount"] == "1.2300"


def test_original_dataframe_preserved_across_worker_execution(ecommerce_df: pd.DataFrame) -> None:
    original = ecommerce_df.copy(deep=True)
    result = execute_query(ecommerce_df, "SELECT country, SUM(revenue) AS r FROM dataset GROUP BY country")
    assert result.ok is True
    pd.testing.assert_frame_equal(ecommerce_df, original)


def test_spawn_does_not_replay_parent_main(tmp_path) -> None:
    """Execution works even when caller's __main__ has no spawn guard."""
    import subprocess

    script = tmp_path / "unguarded_caller.py"
    script.write_text(
        "import os, sys\n"
        "sys.path.insert(0, os.getcwd())\n"
        "import pandas as pd\n"
        "from src.sql_engine import execute_query\n"
        "r = execute_query(pd.DataFrame({'a': [1, 2]}), 'SELECT COUNT(*) AS n FROM dataset')\n"
        "assert r.ok, r.error\n"
        "assert r.dataframe['n'].iloc[0] == 2\n"
        "print('UNGUARDED_OK')\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        [sys.executable, str(script)],
        cwd=os.getcwd(),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "UNGUARDED_OK" in completed.stdout


def test_concurrent_requests_distinct_datasets_are_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Concurrent executions use independent workers and never mix datasets."""
    from concurrent.futures import ThreadPoolExecutor

    _install_pid_recorder(monkeypatch)
    datasets = {
        i: pd.DataFrame(
            {"id": range(i * 100, i * 100 + 25), "tag": [f"dataset_{i}"] * 25}
        )
        for i in range(6)
    }
    originals = {i: frame.copy(deep=True) for i, frame in datasets.items()}

    def run(idx: int):
        return idx, execute_query(
            datasets[idx],
            "SELECT COUNT(*) AS n, MIN(id) AS min_id, MAX(id) AS max_id, MAX(tag) AS tag "
            "FROM dataset",
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(run, datasets))

    assert len(SPAWNED_CHILD_PIDS) == 6
    assert len(set(SPAWNED_CHILD_PIDS)) == 6
    assert all(not _pid_alive(pid) for pid in SPAWNED_CHILD_PIDS)

    for idx, result in outcomes:
        assert result.ok is True, (idx, result.error)
        assert result.dataframe is not None
        row = result.dataframe.iloc[0]
        assert row["n"] == 25
        assert row["min_id"] == idx * 100
        assert row["max_id"] == idx * 100 + 24
        assert row["tag"] == f"dataset_{idx}"
        pd.testing.assert_frame_equal(datasets[idx], originals[idx])


def test_concurrent_mixed_success_timeout_and_sql_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A slow/timed-out or failed worker does not affect concurrent requests."""
    from concurrent.futures import ThreadPoolExecutor

    _install_pid_recorder(monkeypatch)
    fast_df = pd.DataFrame({"v": [10, 20, 30]})
    slow_df = pd.DataFrame({"v": range(100)})

    tasks = [
        ("ok_1", fast_df, SqlQueryRequest(sql="SELECT SUM(v) AS s FROM dataset", timeout_seconds=8.0), None),
        ("ok_2", fast_df, SqlQueryRequest(sql="SELECT COUNT(*) AS n FROM dataset", timeout_seconds=8.0), None),
        ("bad_sql", fast_df, SqlQueryRequest(sql="SELEC * FROM dataset", timeout_seconds=8.0), None),
        (
            "timeout",
            slow_df,
            SqlQueryRequest(sql="SELECT * FROM dataset", timeout_seconds=0.6),
            "_controlled_execution_delay_worker",
        ),
        ("ok_3", fast_df, SqlQueryRequest(sql="SELECT MAX(v) AS m FROM dataset", timeout_seconds=8.0), None),
    ]

    def run(task):
        name, df, req, worker_name = task
        if worker_name is None:
            return name, execute_query(df, req)
        return name, _execute_with_worker(df, req, worker_name)

    with ThreadPoolExecutor(max_workers=5) as pool:
        outcomes = dict(pool.map(run, tasks))

    assert len(SPAWNED_CHILD_PIDS) == 5
    assert len(set(SPAWNED_CHILD_PIDS)) == 5
    assert all(not _pid_alive(pid) for pid in SPAWNED_CHILD_PIDS)

    assert outcomes["ok_1"].ok is True
    assert outcomes["ok_1"].dataframe["s"].iloc[0] == 60
    assert outcomes["ok_2"].ok is True
    assert outcomes["ok_2"].dataframe["n"].iloc[0] == 3
    assert outcomes["ok_3"].ok is True
    assert outcomes["ok_3"].dataframe["m"].iloc[0] == 30
    assert outcomes["bad_sql"].ok is False
    assert outcomes["bad_sql"].error is not None
    assert outcomes["bad_sql"].error.code == "INVALID_SQL"
    assert outcomes["timeout"].ok is False
    assert outcomes["timeout"].error is not None
    assert outcomes["timeout"].error.code == "TIMEOUT"
