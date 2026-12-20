"""Tests for dashboard helpers, sample dataset, and basic app rendering."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data_loader import get_dataset_metadata, load_csv
from src.ui.components import (
    build_kpi_metrics,
    calculate_missing_percentage,
    split_statistics,
)
from src.ui.sample_data import SAMPLE_DATASET_PATH


def test_calculate_missing_percentage_uses_total_cells() -> None:
    metadata = {
        "rows": 4,
        "columns": 5,
        "missing_values": {"a": 1, "b": 0, "c": 2, "d": 0, "e": 1},
    }

    assert calculate_missing_percentage(metadata) == pytest.approx(20.0)


def test_calculate_missing_percentage_handles_empty_dataset() -> None:
    metadata = {"rows": 0, "columns": 0, "missing_values": {}}

    assert calculate_missing_percentage(metadata) == 0.0


def test_build_kpi_metrics_returns_expected_values() -> None:
    metadata = {
        "rows": 100,
        "columns": 10,
        "missing_values": {
            "a": 5,
            "b": 5,
            "c": 0,
            "d": 0,
            "e": 0,
            "f": 0,
            "g": 0,
            "h": 0,
            "i": 0,
            "j": 0,
        },
        "duplicate_rows": 4,
    }

    metrics = build_kpi_metrics(metadata)
    metrics_by_label = {metric["label"]: metric for metric in metrics}

    assert metrics_by_label["Total Rows"]["value"] == "100"
    assert metrics_by_label["Total Columns"]["value"] == "10"
    assert metrics_by_label["Missing Values (%)"]["value"] == "1.0%"
    assert metrics_by_label["Duplicate Rows"]["value"] == "4"
    assert metrics_by_label["Missing Values (%)"]["delta"] == "10 missing cells"
    assert metrics_by_label["Duplicate Rows"]["delta"] == "4.0% of rows"


def test_split_statistics_groups_numeric_and_categorical_columns() -> None:
    statistics = {
        "age": {
            "count": 3.0,
            "mean": 30.0,
            "std": 1.0,
            "min": 29.0,
            "25%": 29.5,
            "50%": 30.0,
            "75%": 30.5,
            "max": 31.0,
        },
        "city": {"count": 3, "unique": 2, "top": "Rome", "freq": 2},
    }

    numeric_df, categorical_df = split_statistics(statistics)

    assert numeric_df["column"].tolist() == ["age"]
    assert categorical_df["column"].tolist() == ["city"]
    assert "mean" in numeric_df.columns
    assert "top" in categorical_df.columns


def test_sample_dataset_exists_and_has_expected_structure() -> None:
    assert SAMPLE_DATASET_PATH.exists()

    df = load_csv(SAMPLE_DATASET_PATH)
    metadata = get_dataset_metadata(df, source_name=SAMPLE_DATASET_PATH.name)

    assert metadata["rows"] == 5000
    assert metadata["columns"] == 16
    assert metadata["duplicate_rows"] == 25
    assert metadata["column_names"] == [
        "order_id",
        "order_date",
        "customer_id",
        "customer_segment",
        "country",
        "city",
        "category",
        "product_name",
        "quantity",
        "unit_price",
        "unit_cost",
        "discount",
        "revenue",
        "profit",
        "payment_method",
        "order_status",
    ]


def test_sample_dataset_has_expected_missing_value_profile() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    metadata = get_dataset_metadata(df, source_name=SAMPLE_DATASET_PATH.name)
    missing_values = metadata["missing_values"]
    total_cells = metadata["rows"] * metadata["columns"]

    allowed_missing_columns = {
        "customer_segment",
        "city",
        "category",
        "payment_method",
    }
    assert set(missing_values.keys()) == set(metadata["column_names"])
    total_missing = sum(int(value) for value in missing_values.values())
    # Exactly 200 missing cells: ~1% for each of the 4 selected fields.
    assert total_missing == 200
    assert 0.0015 <= (total_missing / total_cells) <= 0.01
    for column, count in missing_values.items():
        if column in allowed_missing_columns:
            assert count == 50
        else:
            assert count == 0


def test_sample_dataset_financial_consistency() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)

    assert pd.to_datetime(df["order_date"], format="%Y-%m-%d").min() == pd.Timestamp("2024-01-01")
    assert pd.to_datetime(df["order_date"], format="%Y-%m-%d").max() == pd.Timestamp("2025-12-31")
    assert df["discount"].between(0, 1).all()

    cancelled = df[df["order_status"] == "Cancelled"]
    active = df[df["order_status"] != "Cancelled"]

    assert (cancelled["revenue"] == 0).all()
    assert (cancelled["profit"] == 0).all()

    expected_revenue = (active["quantity"] * active["unit_price"] * (1 - active["discount"])).round(2)
    expected_profit = (expected_revenue - active["quantity"] * active["unit_cost"]).round(2)
    # Small tolerance for floating-point representation differences.
    assert (active["revenue"] - expected_revenue).abs().max() <= 0.02
    assert (active["profit"] - expected_profit).abs().max() <= 0.02

    # Repeat customers keep consistent attributes.
    customer_attributes = df[["customer_id", "customer_segment", "country", "city"]].drop_duplicates()
    assert not customer_attributes["customer_id"].duplicated().any()


def test_session_state_reset_behavior() -> None:
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.run()

    app.session_state["dataset_df"] = pd.DataFrame({"a": [1]})
    app.session_state["dataset_name"] = "demo.csv"
    app.session_state["dataset_source"] = "Uploaded file"
    app.session_state["metadata"] = {
        "rows": 1,
        "columns": 1,
        "missing_values": {"a": 0},
        "duplicate_rows": 0,
        "column_names": ["a"],
        "dtypes": {"a": "int64"},
        "memory_usage_bytes": 128,
        "source_name": "demo.csv",
    }
    app.session_state["statistics"] = {"a": {"count": 1}}
    app.session_state["current_page"] = "Statistics"
    app.session_state["load_error"] = "boom"
    app.session_state["load_notice"] = "notice"
    old_uploader_key = app.session_state["uploader_key"]
    app.run()

    clear_buttons = [button for button in app.button if button.label == "Clear dataset"]
    assert clear_buttons
    clear_buttons[0].click().run()

    assert app.session_state["dataset_df"] is None
    assert app.session_state["dataset_name"] is None
    assert app.session_state["dataset_source"] is None
    assert app.session_state["metadata"] is None
    assert app.session_state["statistics"] is None
    assert app.session_state["current_page"] == "Overview"
    assert app.session_state["load_error"] is None
    assert app.session_state["load_notice"] is None
    assert app.session_state["uploader_key"] == old_uploader_key + 1


def test_streamlit_app_renders_and_loads_sample_dataset() -> None:
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.run()
    assert not app.exception

    # Click "Try sample dataset" on the welcome screen.
    sample_buttons = [button for button in app.button if button.label == "Try sample dataset"]
    assert sample_buttons
    sample_buttons[0].click().run()
    assert not app.exception

    assert app.session_state["dataset_name"] == "ecommerce_sales_sample.csv"
    assert app.session_state["dataset_source"] == "Sample dataset"
    assert app.session_state["metadata"]["rows"] == 5000
    assert app.session_state["metadata"]["duplicate_rows"] == 25

    # Render another page with loaded data.
    app.session_state["current_page"] = "Data Quality"
    app.run()
    assert not app.exception
