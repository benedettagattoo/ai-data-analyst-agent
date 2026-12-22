"""Tests for Phase 1 chart specification and validation."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.data_loader import load_csv
from src.ui.sample_data import SAMPLE_DATASET_PATH
from src.visualization import (
    ChartSpec,
    FilterSpec,
    validate_chart_spec,
)


def make_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "country": ["FR", "DE", "FR", "ES"],
            "category": ["A", "A", "B", "B"],
            "revenue": [100.0, 120.0, 80.0, 90.0],
            "profit": [20.0, 15.0, 10.0, 12.0],
            "quantity": [1, 2, 3, 4],
            "is_active": [True, False, True, False],
            "order_date": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
            ),
            "order_date_text": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        }
    )


def test_valid_chart_specs_for_all_supported_chart_types() -> None:
    df = make_df()
    specs = [
        {"chart_type": "bar", "x": "country", "y": "revenue", "aggregation": "sum"},
        {"chart_type": "line", "x": "order_date", "y": "revenue", "aggregation": "mean", "time_grain": "month", "date_column": "order_date"},
        {"chart_type": "histogram", "x": "revenue", "bins": 10},
        {"chart_type": "scatter", "x": "revenue", "y": "profit", "color": "category"},
        {"chart_type": "box", "x": "category", "y": "profit", "color": "country"},
        {"chart_type": "correlation_heatmap", "columns": ["revenue", "profit", "quantity"]},
        {"chart_type": "donut", "x": "category", "y": "revenue", "aggregation": "sum"},
    ]

    for raw in specs:
        spec = ChartSpec.from_dict(raw)
        result = validate_chart_spec(spec, df)
        assert result.ok, (raw["chart_type"], result.errors)


def test_dict_and_json_round_trip() -> None:
    raw = {
        "chart_type": "bar",
        "x": "country",
        "y": "revenue",
        "aggregation": "sum",
        "color": "category",
        "filters": [
            {"column": "country", "kind": "category_include", "values": ["FR", "DE"]},
            {"column": "revenue", "kind": "number_range", "min_value": 0, "max_value": 500.5},
        ],
        "sort": "y_desc",
        "top_n": 5,
        "title": "Revenue by country",
        "time_grain": None,
        "date_column": None,
        "bins": None,
        "columns": [],
        "corr_method": "pearson",
    }

    spec = ChartSpec.from_dict(raw)
    as_dict = spec.to_dict()
    assert as_dict == raw
    json_text = json.dumps(as_dict, allow_nan=False)
    assert ChartSpec.from_dict(json.loads(json_text)).to_dict() == raw


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown chart spec field"):
        ChartSpec.from_dict({"chart_type": "bar", "x": "country", "unexpected": True})

    with pytest.raises(ValueError, match="Unknown filter field"):
        FilterSpec.from_dict({"column": "country", "kind": "category_include", "values": ["FR"], "oops": 1})


def test_invalid_runtime_types_are_rejected() -> None:
    with pytest.raises(TypeError, match="chart_type must be of type str"):
        ChartSpec.from_dict({"chart_type": 1})

    with pytest.raises(TypeError, match="top_n must be a positive integer"):
        ChartSpec.from_dict({"chart_type": "bar", "x": "country", "top_n": "5"})  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="filters must be of type list"):
        ChartSpec.from_dict({"chart_type": "bar", "x": "country", "filters": {}})  # type: ignore[arg-type]


def test_invalid_column_names_are_rejected() -> None:
    df = make_df()
    result = validate_chart_spec({"chart_type": "bar", "x": "missing", "y": "revenue", "aggregation": "sum"}, df)
    assert not result.ok
    assert any(issue.code == "unknown_column" and issue.field == "x" for issue in result.errors)


def test_incompatible_aggregation_types_are_rejected() -> None:
    df = make_df()
    result = validate_chart_spec(
        {"chart_type": "bar", "x": "country", "y": "country", "aggregation": "sum"},
        df,
    )
    assert not result.ok
    assert any(issue.code == "invalid_aggregation_dtype" for issue in result.errors)
    assert any("requires a numeric 'y' column" in issue.message for issue in result.errors)


def test_boolean_column_is_not_treated_as_numeric_metric() -> None:
    df = make_df()
    result = validate_chart_spec(
        {"chart_type": "bar", "x": "country", "y": "is_active", "aggregation": "mean"},
        df,
    )
    assert not result.ok
    assert any("Boolean columns are not treated as numeric measures" in issue.message for issue in result.errors)


def test_missing_required_fields() -> None:
    df = make_df()
    missing = [
        ({"chart_type": "bar", "y": "revenue", "aggregation": "sum"}, "missing_x"),
        ({"chart_type": "line", "x": "order_date", "aggregation": "sum"}, "missing_y"),
        ({"chart_type": "histogram"}, "missing_x"),
        ({"chart_type": "scatter", "x": "revenue"}, "missing_y"),
        ({"chart_type": "box", "x": "country"}, "missing_y"),
        ({"chart_type": "correlation_heatmap", "columns": ["revenue"]}, "missing_columns"),
        ({"chart_type": "donut", "y": "revenue", "aggregation": "sum"}, "missing_x"),
    ]
    for raw, code in missing:
        result = validate_chart_spec(raw, df)
        assert not result.ok
        assert any(issue.code == code for issue in result.errors), (raw, result.errors)


def test_valid_and_invalid_filter_specifications() -> None:
    valid = FilterSpec.from_dict({"column": "country", "kind": "category_include", "values": ["FR"]})
    assert valid.kind == "category_include"

    valid_range = FilterSpec.from_dict({"column": "revenue", "kind": "number_range", "min_value": 0, "max_value": 100})
    assert valid_range.min_value == 0

    with pytest.raises(ValueError, match="non-empty 'values' list"):
        FilterSpec.from_dict({"column": "country", "kind": "category_include", "values": []})

    with pytest.raises(ValueError, match="requires min_value or max_value"):
        FilterSpec.from_dict({"column": "revenue", "kind": "number_range"})

    with pytest.raises(ValueError, match="missing filter requires 'missing_mode'"):
        FilterSpec.from_dict({"column": "country", "kind": "missing"})


def test_filter_validation_uses_dataframe_types() -> None:
    df = make_df()
    bad_number = ChartSpec.from_dict(
        {
            "chart_type": "bar",
            "x": "country",
            "aggregation": "count_rows",
            "filters": [{"column": "country", "kind": "number_range", "min_value": 1}],
        }
    )
    result = validate_chart_spec(bad_number, df)
    assert not result.ok
    assert any("number_range filter requires a numeric column" in issue.message for issue in result.errors)

    bad_date = ChartSpec.from_dict(
        {
            "chart_type": "bar",
            "x": "country",
            "aggregation": "count_rows",
            "filters": [{"column": "order_date_text", "kind": "date_range", "min_value": "2024-01-01"}],
        }
    )
    result = validate_chart_spec(bad_date, df)
    assert not result.ok
    assert any("requires a datetime column" in issue.message for issue in result.errors)
    assert any("not auto-converted" in issue.message for issue in result.errors)


def test_empty_dataframe_is_rejected() -> None:
    df = make_df().iloc[0:0]
    result = validate_chart_spec({"chart_type": "bar", "x": "country", "aggregation": "count_rows"}, df)
    assert not result.ok
    assert any(issue.code == "empty_dataset" for issue in result.errors)


def test_invalid_bins_and_top_n() -> None:
    df = make_df()

    for bad_bins in [0, -1, 1.5, True, False]:
        raw = {"chart_type": "histogram", "x": "revenue", "bins": bad_bins}
        if isinstance(bad_bins, bool) or isinstance(bad_bins, float):
            with pytest.raises(TypeError):
                ChartSpec.from_dict(raw)  # type: ignore[arg-type]
        elif isinstance(bad_bins, int):
            with pytest.raises(ValueError):
                ChartSpec.from_dict(raw)

    for bad_top_n in [0, -2, 3.2, True, False]:
        raw = {"chart_type": "bar", "x": "country", "aggregation": "count_rows", "top_n": bad_top_n}
        if isinstance(bad_top_n, bool) or isinstance(bad_top_n, float):
            with pytest.raises(TypeError):
                ChartSpec.from_dict(raw)  # type: ignore[arg-type]
        elif isinstance(bad_top_n, int):
            with pytest.raises(ValueError):
                ChartSpec.from_dict(raw)


def test_chart_specific_validation_rules() -> None:
    df = make_df()

    # histogram requires numeric x
    hist = validate_chart_spec({"chart_type": "histogram", "x": "country"}, df)
    assert not hist.ok
    assert any(issue.code == "invalid_histogram_x" for issue in hist.errors)
    assert any("Histogram requires a numeric 'x' column" in issue.message for issue in hist.errors)

    # scatter requires numeric x and y
    scatter = validate_chart_spec({"chart_type": "scatter", "x": "country", "y": "profit"}, df)
    assert not scatter.ok
    assert any(issue.code == "invalid_scatter_column" and issue.field == "x" for issue in scatter.errors)

    # box requires numeric y
    box = validate_chart_spec({"chart_type": "box", "x": "category", "y": "country"}, df)
    assert not box.ok
    assert any(issue.code == "invalid_box_y" for issue in box.errors)

    # correlation heatmap requires >=2 distinct numeric columns
    heatmap = validate_chart_spec({"chart_type": "correlation_heatmap", "columns": ["revenue"]}, df)
    assert not heatmap.ok
    assert any(issue.code == "missing_columns" for issue in heatmap.errors)

    heatmap_non_numeric = validate_chart_spec({"chart_type": "correlation_heatmap", "columns": ["revenue", "country"]}, df)
    assert not heatmap_non_numeric.ok
    assert any(issue.code == "invalid_heatmap_column" for issue in heatmap_non_numeric.errors)

    heatmap_dup = validate_chart_spec({"chart_type": "correlation_heatmap", "columns": ["revenue", "revenue"]}, df)
    assert not heatmap_dup.ok
    assert any(issue.code == "duplicate_columns" for issue in heatmap_dup.errors)

    # line with time grain requires datetime date column (no silent object conversion)
    line = validate_chart_spec(
        {
            "chart_type": "line",
            "x": "order_date_text",
            "y": "revenue",
            "aggregation": "sum",
            "time_grain": "month",
        },
        df,
    )
    assert not line.ok
    assert any(issue.code == "invalid_date_column" for issue in line.errors)
    assert any("not auto-converted" in issue.message for issue in line.errors)

    # bins not allowed on bar
    bad_bins = validate_chart_spec({"chart_type": "bar", "x": "country", "aggregation": "count_rows", "bins": 10}, df)
    assert not bad_bins.ok
    assert any(issue.code == "invalid_field_for_chart" and issue.field == "bins" for issue in bad_bins.errors)


def test_count_rows_and_count_non_null_rules() -> None:
    df = make_df()

    count_rows = validate_chart_spec({"chart_type": "bar", "x": "country", "aggregation": "count_rows"}, df)
    assert count_rows.ok

    missing_target = validate_chart_spec({"chart_type": "bar", "x": "country", "aggregation": "count_non_null"}, df)
    assert not missing_target.ok
    assert any(issue.code == "missing_y_for_aggregation" for issue in missing_target.errors)

    non_numeric_target = validate_chart_spec(
        {"chart_type": "bar", "x": "country", "y": "country", "aggregation": "count_non_null"},
        df,
    )
    assert non_numeric_target.ok

    nunique_numeric = validate_chart_spec({"chart_type": "bar", "x": "country", "y": "quantity", "aggregation": "nunique"}, df)
    assert nunique_numeric.ok

    nunique_categorical = validate_chart_spec({"chart_type": "bar", "x": "country", "y": "category", "aggregation": "nunique"}, df)
    assert nunique_categorical.ok


def test_numeric_categorical_boolean_columns_are_handled_correctly() -> None:
    df = make_df()

    # numeric y ok for sum
    ok = validate_chart_spec({"chart_type": "bar", "x": "country", "y": "revenue", "aggregation": "sum"}, df)
    assert ok.ok

    # categorical y not ok for sum
    bad = validate_chart_spec({"chart_type": "bar", "x": "country", "y": "category", "aggregation": "sum"}, df)
    assert not bad.ok

    # boolean y not ok for numeric aggregation
    bad_bool = validate_chart_spec({"chart_type": "bar", "x": "country", "y": "is_active", "aggregation": "max"}, df)
    assert not bad_bool.ok

    # boolean y ok for count_non_null/nunique
    assert validate_chart_spec({"chart_type": "bar", "x": "country", "y": "is_active", "aggregation": "count_non_null"}, df).ok
    assert validate_chart_spec({"chart_type": "bar", "x": "country", "y": "is_active", "aggregation": "nunique"}, df).ok


def test_original_dataframe_is_not_modified() -> None:
    df = make_df()
    original = df.copy(deep=True)
    spec = {
        "chart_type": "bar",
        "x": "country",
        "y": "revenue",
        "aggregation": "sum",
        "filters": [{"column": "country", "kind": "category_include", "values": ["FR"]}],
    }
    result = validate_chart_spec(spec, df)
    assert result.ok
    pd.testing.assert_frame_equal(df, original)


def test_validation_against_real_sample_dataset() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    spec = {
        "chart_type": "bar",
        "x": "country",
        "y": "revenue",
        "aggregation": "sum",
        "color": "category",
        "sort": "y_desc",
        "top_n": 5,
    }
    result = validate_chart_spec(spec, df)
    assert result.ok, result.errors


def test_histogram_with_categorical_column_is_rejected_with_clear_message() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    result = validate_chart_spec({"chart_type": "histogram", "x": "country"}, df)
    assert not result.ok
    messages = [issue.message for issue in result.errors]
    assert any("Histogram requires a numeric 'x' column" in message for message in messages)
    assert any("'country'" in message and "object" in message for message in messages)


def test_sort_vocabulary_is_restricted() -> None:
    df = make_df()
    with pytest.raises(ValueError, match="sort must be one of"):
        ChartSpec.from_dict({"chart_type": "bar", "x": "country", "sort": "descending"})


def test_bool_is_not_accepted_as_integer_bins_or_top_n() -> None:
    with pytest.raises(TypeError, match="bins must be a positive integer"):
        ChartSpec.from_dict({"chart_type": "histogram", "x": "revenue", "bins": True})
    with pytest.raises(TypeError, match="top_n must be a positive integer"):
        ChartSpec.from_dict({"chart_type": "bar", "x": "country", "top_n": False})
