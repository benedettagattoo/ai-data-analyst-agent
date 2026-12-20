"""Regression tests for dtype-aware descriptive statistics and charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data_loader import get_dataset_metadata, get_descriptive_statistics, load_csv
from src.ui.components import (
    CATEGORICAL_STATISTIC_COLUMNS,
    DATETIME_STATISTIC_COLUMNS,
    EM_DASH,
    NUMERIC_STATISTIC_COLUMNS,
    build_column_type_distribution,
    build_column_types_figure,
    build_missing_percentage_figure,
    build_missing_values_figure,
    calculate_percentage_axis_max,
    classify_statistics_dtype,
    format_statistics_table,
    prepare_missing_percentage_chart_data,
    prepare_missing_values_chart_data,
    split_statistics_by_dtype,
)
from src.ui.sample_data import SAMPLE_DATASET_PATH

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _profile(df: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return descriptive statistics and dtype metadata for a DataFrame."""
    return get_descriptive_statistics(df), get_dataset_metadata(df)["dtypes"]


def _table_with_columns(tables: list[pd.DataFrame], columns: set[str]) -> pd.DataFrame | None:
    """Return the first rendered table containing all requested columns."""
    for table in tables:
        if columns.issubset(table.columns):
            return table
    return None


def _render_page_with_dataset(df: pd.DataFrame, page: str) -> AppTest:
    """Render a page with an already-loaded dataset in AppTest."""
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()
    app.session_state["dataset_df"] = df
    app.session_state["dataset_name"] = "test_dataset.csv"
    app.session_state["dataset_source"] = "Uploaded file"
    app.session_state["metadata"] = get_dataset_metadata(df, source_name="test_dataset.csv")
    app.session_state["statistics"] = get_descriptive_statistics(df)
    app.session_state["current_page"] = page
    app.run()
    return app


def test_statistics_page_classifies_sample_columns_correctly() -> None:
    """The real sample must split into 7 numeric and 9 text columns."""
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()

    sample_buttons = [button for button in app.button if button.label == "Try sample dataset"]
    assert sample_buttons
    sample_buttons[0].click().run()
    app.session_state["current_page"] = "Statistics"
    app.run()

    assert not app.exception

    tables = [element.value for element in app.dataframe]
    numeric_table = _table_with_columns(tables, {"mean", "std", "25%", "max"})
    categorical_table = _table_with_columns(tables, {"unique", "top", "freq"})
    datetime_table = _table_with_columns(tables, {"unique", "top", "freq", "min", "max"})

    assert numeric_table is not None
    assert categorical_table is not None
    assert datetime_table is None
    assert len(numeric_table) == 7
    assert len(categorical_table) == 9
    assert "order_date" in categorical_table["column"].tolist()
    assert not any(
        "No categorical columns were detected" in message.value for message in app.info
    )


def test_sample_dataset_uses_dtype_metadata_for_7_and_9_split() -> None:
    dataframe = load_csv(SAMPLE_DATASET_PATH)
    statistics, dtypes = _profile(dataframe)

    numeric_df, categorical_df, datetime_df = split_statistics_by_dtype(statistics, dtypes)

    assert list(numeric_df.columns) == NUMERIC_STATISTIC_COLUMNS
    assert list(categorical_df.columns) == CATEGORICAL_STATISTIC_COLUMNS
    assert list(datetime_df.columns) == DATETIME_STATISTIC_COLUMNS
    assert len(numeric_df) == 7
    assert len(categorical_df) == 9
    assert datetime_df.empty
    assert set(numeric_df["column"]) == {
        "order_id",
        "quantity",
        "unit_price",
        "unit_cost",
        "discount",
        "revenue",
        "profit",
    }
    assert set(categorical_df["column"]) == {
        "order_date",
        "customer_id",
        "customer_segment",
        "country",
        "city",
        "category",
        "product_name",
        "payment_method",
        "order_status",
    }


def test_mixed_dataframe_splits_numeric_text_and_boolean_columns() -> None:
    dataframe = pd.DataFrame(
        {
            "age": [30, 40, 50],
            "city": ["Rome", "Paris", "Rome"],
            "active": [True, False, True],
        }
    )
    statistics, dtypes = _profile(dataframe)

    numeric_df, categorical_df, datetime_df = split_statistics_by_dtype(statistics, dtypes)

    assert numeric_df["column"].tolist() == ["age"]
    assert set(categorical_df["column"]) == {"city", "active"}
    assert datetime_df.empty


def test_numeric_only_dataframe_has_empty_categorical_table() -> None:
    dataframe = pd.DataFrame({"age": [30, 40], "score": [1.5, 2.5]})
    statistics, dtypes = _profile(dataframe)

    numeric_df, categorical_df, datetime_df = split_statistics_by_dtype(statistics, dtypes)

    assert set(numeric_df["column"]) == {"age", "score"}
    assert categorical_df.empty
    assert datetime_df.empty


def test_categorical_only_dataframe_has_empty_numeric_table() -> None:
    dataframe = pd.DataFrame({"city": ["Rome", "Paris"], "segment": ["A", "B"]})
    statistics, dtypes = _profile(dataframe)

    numeric_df, categorical_df, datetime_df = split_statistics_by_dtype(statistics, dtypes)

    assert numeric_df.empty
    assert set(categorical_df["column"]) == {"city", "segment"}
    assert datetime_df.empty


def test_boolean_and_datetime_columns_use_separate_groups() -> None:
    dataframe = pd.DataFrame(
        {
            "active": [True, False, True],
            "created_at": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-03"]
            ),
            "label": pd.Series(["a", "b", "a"], dtype="category"),
        }
    )
    statistics, dtypes = _profile(dataframe)

    numeric_df, categorical_df, datetime_df = split_statistics_by_dtype(statistics, dtypes)

    assert numeric_df.empty
    assert set(categorical_df["column"]) == {"active", "label"}
    assert datetime_df["column"].tolist() == ["created_at"]


def test_object_date_strings_are_not_converted_to_datetime() -> None:
    dataframe = pd.DataFrame({"order_date": ["2024-01-01", "2024-01-02"]})
    statistics, dtypes = _profile(dataframe)

    numeric_df, categorical_df, datetime_df = split_statistics_by_dtype(statistics, dtypes)

    assert numeric_df.empty
    assert categorical_df["column"].tolist() == ["order_date"]
    assert datetime_df.empty


def test_all_null_columns_follow_their_declared_dtypes() -> None:
    dataframe = pd.DataFrame(
        {
            "all_nan": pd.Series([np.nan, np.nan], dtype="float64"),
            "all_none": pd.Series([None, None], dtype="object"),
        }
    )
    statistics, dtypes = _profile(dataframe)

    numeric_df, categorical_df, datetime_df = split_statistics_by_dtype(statistics, dtypes)

    assert numeric_df["column"].tolist() == ["all_nan"]
    assert categorical_df["column"].tolist() == ["all_none"]
    assert datetime_df.empty

    display = format_statistics_table(categorical_df)
    assert EM_DASH in display["top"].tolist()
    assert display.loc[display["column"] == "all_none", "count"].iloc[0] == 0


def test_categorical_statistic_values_are_preserved() -> None:
    statistics = {"city": {"count": 3, "unique": 2, "top": "Rome", "freq": 2}}

    numeric_df, categorical_df, datetime_df = split_statistics_by_dtype(
        statistics, {"city": "object"}
    )

    assert numeric_df.empty
    assert datetime_df.empty
    row = categorical_df.iloc[0]
    assert row["count"] == 3
    assert row["unique"] == 2
    assert row["top"] == "Rome"
    assert row["freq"] == 2


def test_dtype_classification_uses_pandas_types() -> None:
    assert classify_statistics_dtype("int64") == "numeric"
    assert classify_statistics_dtype("float64") == "numeric"
    assert classify_statistics_dtype("object") == "categorical"
    assert classify_statistics_dtype("string") == "categorical"
    assert classify_statistics_dtype("category") == "categorical"
    assert classify_statistics_dtype("bool") == "categorical"
    assert classify_statistics_dtype("datetime64[ns]") == "datetime"


def test_statistics_display_keeps_numeric_values_numeric() -> None:
    dataframe = load_csv(SAMPLE_DATASET_PATH)
    statistics, dtypes = _profile(dataframe)
    numeric_df, _, _ = split_statistics_by_dtype(statistics, dtypes)

    assert pd.api.types.is_numeric_dtype(numeric_df["mean"])

    display = format_statistics_table(numeric_df)
    first_mean = display["mean"].iloc[0]
    assert isinstance(first_mean, (int, float, np.floating))


def test_percentage_axis_scales_dynamically_and_starts_at_zero() -> None:
    assert calculate_percentage_axis_max(0.25) == pytest.approx(0.3125)
    assert calculate_percentage_axis_max(50) == pytest.approx(62.5)
    assert calculate_percentage_axis_max(90) == 100
    assert calculate_percentage_axis_max(100) == 100
    assert calculate_percentage_axis_max(0) == 1

    table = pd.DataFrame(
        {"Column": ["a"], "Missing values": [1], "Missing (%)": [0.25]}
    )
    figure = build_missing_percentage_figure(prepare_missing_percentage_chart_data(table))

    assert figure.layout.xaxis.range[0] == 0
    assert figure.layout.xaxis.range[1] == pytest.approx(0.3125)
    assert figure.data[0].texttemplate == "%{x:.2f}%"
    assert figure.data[0].textposition == "outside"
    assert "Missing values" in figure.data[0].hovertemplate


def test_donut_chart_shows_total_and_percentages() -> None:
    dataframe = load_csv(SAMPLE_DATASET_PATH)
    metadata = get_dataset_metadata(dataframe)
    distribution = build_column_type_distribution(metadata["dtypes"])

    figure = build_column_types_figure(distribution)

    assert len(figure.layout.annotations) == 1
    assert "16" in figure.layout.annotations[0].text
    assert "Columns" in figure.layout.annotations[0].text
    assert figure.data[0].textinfo == "percent"
    assert "Share" in figure.data[0].hovertemplate
    assert "Columns" in figure.data[0].hovertemplate


def test_missing_count_chart_has_numeric_labels_and_hover_details() -> None:
    dataframe = load_csv(SAMPLE_DATASET_PATH)
    metadata = get_dataset_metadata(dataframe)
    chart_data = prepare_missing_values_chart_data(metadata)

    figure = build_missing_values_figure(chart_data)

    assert figure.data[0].texttemplate == "%{x:d}"
    assert "Missing values" in figure.data[0].hovertemplate
    assert "Missing" in figure.data[0].hovertemplate


def test_data_quality_handles_dataset_with_no_missing_values() -> None:
    dataframe = pd.DataFrame({"age": [30, 40], "city": ["Rome", "Paris"]})

    app = _render_page_with_dataset(dataframe, "Data Quality")

    assert not app.exception
    assert any(
        "No missing values were detected" in message.value for message in app.success
    )
