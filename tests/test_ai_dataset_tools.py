"""Unit tests for dataset schema and profile tools."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.ai import (
    AnalysisContext,
    ToolCall,
    build_default_registry,
)
from src.ai.tools.dataset_tools import MAX_PROFILE_COLUMNS
from src.data_loader import (
    get_dataset_metadata,
    get_descriptive_statistics,
    load_csv,
)
from src.sql_engine import get_schema
from src.ui.sample_data import SAMPLE_DATASET_PATH


@pytest.fixture
def sample_context() -> AnalysisContext:
    df = load_csv(SAMPLE_DATASET_PATH)
    return AnalysisContext(
        df,
        dataset_id="ecommerce_sample",
        dataset_metadata=get_dataset_metadata(df, source_name="ecommerce_sales_sample.csv"),
        descriptive_statistics=get_descriptive_statistics(df),
    )


def call(name: str, arguments: str, call_id: str = "call-1") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


def test_get_dataset_schema_matches_engine_schema(sample_context: AnalysisContext) -> None:
    registry = build_default_registry()
    result = registry.execute(call("get_dataset_schema", "{}", "call-schema"), sample_context)
    assert result.success is True
    assert result.tool_call_id == "call-schema"
    data = result.to_dict()["data"]
    schema = get_schema(sample_context.dataset)

    assert data["table_name"] == "dataset"
    assert data["rows"] == 5000
    assert data["column_count"] == 16
    assert data["column_names"] == [column.name for column in schema.columns]
    assert len(data["column_details"]) == 16
    by_name = {item["name"]: item for item in data["column_details"]}
    for column in schema.columns:
        assert by_name[column.name]["pandas_dtype"] == column.pandas_dtype
        assert by_name[column.name]["duckdb_type"] == column.duckdb_type
        assert data["missing_values"][column.name] == column.observed_missing_count
    assert data["missing_values"]["city"] == 50
    assert "raw_rows" in data["omitted_information"]
    assert "rows" not in data or isinstance(data["rows"], int)
    assert len(result.to_json().encode("utf-8")) <= 8192


def test_get_dataset_profile_full_reuses_metadata_and_statistics(sample_context: AnalysisContext) -> None:
    registry = build_default_registry()
    result = registry.execute(call("get_dataset_profile", "{}", "call-profile"), sample_context)
    assert result.success is True
    data = result.to_dict()["data"]
    assert data["rows"] == 5000
    assert data["column_count"] == 16
    assert data["duplicate_rows"] == 25
    assert data["duplicate_rows_scope"] == "full_dataset"
    assert data["missing_values_total"] == 200
    assert data["missing_values"]["customer_segment"] == 50
    assert data["missing_values"]["category"] == 50
    assert data["missing_values"]["city"] == 50
    assert data["missing_values"]["payment_method"] == 50
    assert set(data["selected_columns"]) == set(data["column_names"] if "column_names" in data else sample_context.dataset.columns)
    assert "revenue" in data["numeric_statistics"]
    assert "quantity" in data["numeric_statistics"]
    assert data["numeric_statistics"]["revenue"]["count"] == 5000.0
    assert "country" in data["categorical_cardinality"]
    assert data["categorical_cardinality"]["country"]["cardinality"] == 5
    for omitted in ("raw_rows", "individual_categorical_values", "duplicate_row_values"):
        assert omitted in data["omitted_information"]
    # No raw rows or individual categorical values leak into the response.
    encoded = result.to_json()
    assert '"top"' not in encoded
    assert '"freq"' not in encoded
    assert "PRODUCT " not in encoded


def test_get_dataset_profile_selected_columns(sample_context: AnalysisContext) -> None:
    registry = build_default_registry()
    arguments = json.dumps({"columns": ["country", "revenue", "customer_segment"]})
    result = registry.execute(call("get_dataset_profile", arguments, "call-sel"), sample_context)
    assert result.success is True
    data = result.to_dict()["data"]
    assert data["selected_columns"] == ["country", "revenue", "customer_segment"]
    assert len(data["columns_omitted"]) == 13
    assert "order_id" in data["columns_omitted"]
    assert "country" not in data["columns_omitted"]
    assert set(data["numeric_statistics"]) == {"revenue"}
    assert set(data["categorical_cardinality"]) == {"country", "customer_segment"}
    assert data["categorical_cardinality"]["customer_segment"]["missing"] == 50
    assert data["categorical_cardinality"]["customer_segment"]["count"] == 4950
    assert data["missing_values_total"] == 50
    assert "unselected_columns" in data["omitted_information"]


def test_selected_column_validation(sample_context: AnalysisContext) -> None:
    registry = build_default_registry()
    invalid = [
        ("columns", ["country", "does_not_exist"]),
        ("columns", ["country", "country"]),
        ("columns", [123]),
    ]
    for field, value in invalid:
        result = registry.execute(
            call("get_dataset_profile", json.dumps({field: value}), "call-invalid"),
            sample_context,
        )
        assert result.success is False
        assert result.error is not None
        assert result.error["code"] in {
            "UNKNOWN_COLUMN", "DUPLICATE_COLUMN", "INVALID_ARGUMENT_TYPE", "INVALID_ARGUMENT_VALUE",
        }
        assert "does_not_exist" not in result.error["message"] or result.error["code"] == "UNKNOWN_COLUMN"


def test_empty_selection_profiles_all_with_warning(sample_context: AnalysisContext) -> None:
    registry = build_default_registry()
    result = registry.execute(call("get_dataset_profile", '{"columns": []}'), sample_context)
    assert result.success is True
    assert len(result.to_dict()["data"]["selected_columns"]) == 16
    assert any("all dataset columns" in warning for warning in result.warnings)


def test_profile_reuses_context_metadata_and_statistics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = pd.DataFrame({"a": [1.0, 2.0, None], "b": ["x", "x", "y"]})
    context = AnalysisContext(
        df,
        dataset_metadata={"rows": 3, "columns": 2, "duplicate_rows": 7},
        descriptive_statistics={
            "a": {"count": 2.0, "mean": 1.5, "std": None, "min": 1.0, "25%": 1.25, "50%": 1.5, "75%": 1.75, "max": 2.0},
            "b": {"count": 3, "unique": 2},
        },
    )

    def fail(*args, **kwargs):
        raise AssertionError("Should reuse precomputed context statistics")

    monkeypatch.setattr("src.ai.tools.dataset_tools.get_descriptive_statistics", fail)
    monkeypatch.setattr("src.ai.tools.dataset_tools.count_duplicate_rows", fail)
    result = build_default_registry().execute(call("get_dataset_profile", "{}"), context)
    assert result.success is True
    data = result.to_dict()["data"]
    assert data["duplicate_rows"] == 7
    assert data["missing_values"]["a"] == 1
    assert data["numeric_statistics"]["a"]["mean"] == 1.5
    assert data["categorical_cardinality"]["b"] == {"count": 3, "missing": 0, "cardinality": 2}


def test_profile_reports_omitted_columns_beyond_limit() -> None:
    df = pd.DataFrame({f"col_{i}": [i, i + 1] for i in range(MAX_PROFILE_COLUMNS + 5)})
    context = AnalysisContext(df)
    result = build_default_registry().execute(
        call("get_dataset_profile", json.dumps({"columns": list(df.columns)})),
        context,
    )
    assert result.success is True
    data = result.to_dict()["data"]
    assert len(data["selected_columns"]) == MAX_PROFILE_COLUMNS
    assert len(data["columns_omitted"]) == 5
    assert "requested_columns_beyond_limit" in data["omitted_information"]
    assert any("omitted" in warning for warning in result.warnings)


def test_dataset_tools_never_mutate_dataset(sample_context: AnalysisContext) -> None:
    before = sample_context.dataset.copy(deep=True)
    registry = build_default_registry()
    for name, arguments in (
        ("get_dataset_schema", "{}"),
        ("get_dataset_profile", "{}"),
        ("get_dataset_profile", '{"columns": ["country", "revenue"]}'),
    ):
        assert registry.execute(call(name, arguments), sample_context).success is True
    pd.testing.assert_frame_equal(sample_context.dataset, before)
