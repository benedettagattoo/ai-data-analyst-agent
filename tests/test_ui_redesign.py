"""Focused tests for the redesigned dashboard helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.data_loader import get_dataset_metadata, load_csv
from src.ui.components import (
    build_column_type_distribution,
    build_kpi_card_view_models,
    calculate_duplicate_percentage,
    calculate_missing_percentage,
    classify_dtype,
    count_missing_value_columns,
    format_percentage_2dp,
    prepare_missing_values_chart_data,
)
from src.ui.sample_data import SAMPLE_DATASET_PATH


def test_percentage_formatting_uses_two_decimal_places() -> None:
    assert format_percentage_2dp(0.25) == "0.25%"
    assert format_percentage_2dp(0.5) == "0.50%"
    assert format_percentage_2dp(0) == "0.00%"
    assert format_percentage_2dp(100) == "100.00%"


def test_sample_kpi_values_are_computed_dynamically() -> None:
    dataframe = load_csv(SAMPLE_DATASET_PATH)
    metadata = get_dataset_metadata(dataframe, source_name=SAMPLE_DATASET_PATH.name)

    assert calculate_missing_percentage(metadata) == pytest.approx(0.25)
    assert calculate_duplicate_percentage(metadata) == pytest.approx(0.50)

    cards = {card["label"]: card for card in build_kpi_card_view_models(metadata)}
    assert cards["Total Rows"]["value"] == "5,000"
    assert cards["Total Columns"]["value"] == "16"
    assert cards["Missing Values"]["value"] == "0.25%"
    assert cards["Missing Values"]["note"] == "200 missing cells"
    assert cards["Duplicate Rows"]["value"] == "25"
    assert cards["Duplicate Rows"]["note"] == "0.50% of all rows"
    assert all("delta" not in card for card in cards.values())


def test_column_type_grouping_uses_actual_pandas_dtypes() -> None:
    dtypes = {
        "order_id": "int64",
        "price": "float64",
        "city": "object",
        "active": "bool",
        "created_at": "datetime64[ns]",
        "extra": "category",
    }

    distribution = build_column_type_distribution(dtypes)
    counts = dict(zip(distribution["Type"], distribution["Columns"], strict=True))

    assert counts == {
        "Numeric": 2,
        "Text": 1,
        "Boolean": 1,
        "Datetime": 1,
        "Other": 1,
    }
    assert classify_dtype("object") == "Text"
    assert classify_dtype("int64") == "Numeric"


def test_numeric_only_column_grouping() -> None:
    distribution = build_column_type_distribution({"age": "int64", "score": "float64"})

    assert distribution["Type"].tolist() == ["Numeric"]
    assert distribution["Columns"].tolist() == [2]
    assert distribution["Share (%)"].tolist() == [100.0]


def test_categorical_only_column_grouping() -> None:
    distribution = build_column_type_distribution({"city": "object", "name": "string"})

    assert distribution["Type"].tolist() == ["Text"]
    assert distribution["Columns"].tolist() == [2]


def test_missing_values_chart_preparation_sorts_and_includes_percentages() -> None:
    metadata = {
        "rows": 4,
        "columns": 3,
        "missing_values": {"a": 0, "b": 2, "c": 1},
        "dtypes": {"a": "int64", "b": "object", "c": "object"},
    }

    chart_data = prepare_missing_values_chart_data(metadata)

    assert chart_data["Column"].tolist() == ["b", "c"]
    assert chart_data["Missing values"].tolist() == [2, 1]
    assert chart_data["Missing (%)"].tolist() == [50.0, 25.0]


def test_missing_values_chart_preparation_caps_many_columns() -> None:
    metadata = {
        "rows": 100,
        "columns": 21,
        "missing_values": {f"col_{index:02d}": index for index in range(1, 21)} | {"clean": 0},
        "dtypes": {},
    }

    chart_data = prepare_missing_values_chart_data(metadata, limit=5)

    assert len(chart_data) == 5
    assert chart_data["Missing values"].tolist() == [20, 19, 18, 17, 16]


def test_dataset_without_missing_values_has_empty_chart_data() -> None:
    metadata = {
        "rows": 3,
        "columns": 2,
        "missing_values": {"a": 0, "b": 0},
        "dtypes": {"a": "int64", "b": "object"},
    }

    assert count_missing_value_columns(metadata) == 0
    assert prepare_missing_values_chart_data(metadata).empty


def test_app_renders_datasets_without_missing_values() -> None:
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.run()

    import pandas as pd

    dataframe = pd.DataFrame({"age": [30, 40], "city": ["Rome", "Paris"]})
    metadata = get_dataset_metadata(dataframe, source_name="clean.csv")
    app.session_state["dataset_df"] = dataframe
    app.session_state["dataset_name"] = "clean.csv"
    app.session_state["dataset_source"] = "Uploaded file"
    app.session_state["metadata"] = metadata
    app.session_state["statistics"] = {}
    app.session_state["current_page"] = "Data Quality"
    app.run()

    assert not app.exception
