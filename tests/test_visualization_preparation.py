"""Tests for Phase 2 data preparation, filtering, and aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_csv
from src.visualization import (
    VALUE_COLUMN,
    FilterSpec,
    apply_aggregation,
    apply_filters,
    prepare_chart_data,
)
from src.ui.sample_data import SAMPLE_DATASET_PATH


def small_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "grp": ["a", "a", "b", "b"],
            "cat": ["x", None, "y", "y"],
            "val": [1.0, 3.0, None, 2.0],
            "profit": [10.0, 20.0, 30.0, 40.0],
            "date": pd.to_datetime(
                ["2024-01-01", "2024-02-01", "2024-01-15", "2024-03-01"]
            ),
        }
    )


def as_dict(frame: pd.DataFrame) -> dict[str, list[float]]:
    return {str(k): v.tolist() for k, v in frame.set_index("grp").sort_index().items()}


# ---------------------------------------------------------------------------
# Aggregations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("aggregation", "expected"),
    [
        ("sum", {"a": 4.0, "b": 2.0}),
        ("mean", {"a": 2.0, "b": 2.0}),
        ("median", {"a": 2.0, "b": 2.0}),
        ("count_rows", {"a": 2.0, "b": 2.0}),
        ("count_non_null", {"a": 2.0, "b": 1.0}),
        ("min", {"a": 1.0, "b": 2.0}),
        ("max", {"a": 3.0, "b": 2.0}),
        ("nunique", {"a": 2.0, "b": 1.0}),
    ],
)
def test_all_eight_aggregations(aggregation: str, expected: dict[str, float]) -> None:
    df = small_df()
    value_column = None if aggregation == "count_rows" else "val"
    result = apply_aggregation(
        df,
        group_by=["grp"],
        value_column=value_column,
        aggregation=aggregation,
    )
    assert dict(zip(result["grp"], result[VALUE_COLUMN], strict=True)) == expected


def test_all_null_metric_groups_are_reported_not_silently_zeroed() -> None:
    df = pd.DataFrame(
        {
            "grp": ["a", "a", "b", "b"],
            "val": [np.nan, np.nan, 1.0, np.nan],
        }
    )
    result = apply_aggregation(df, group_by=["grp"], value_column="val", aggregation="sum")
    values = dict(zip(result["grp"], result[VALUE_COLUMN], strict=True))
    assert pd.isna(values["a"])
    assert values["b"] == 1.0

    rows = apply_aggregation(df, group_by=["grp"], value_column=None, aggregation="count_rows")
    assert dict(zip(rows["grp"], rows[VALUE_COLUMN], strict=True)) == {"a": 2, "b": 2}


def test_sum_min_count_distinguishes_all_missing_from_real_zero() -> None:
    df = pd.DataFrame({"grp": ["zero", "zero", "missing", "missing"], "val": [0, 0, np.nan, np.nan]})
    result = apply_aggregation(df, group_by=["grp"], value_column="val", aggregation="sum")
    values = dict(zip(result["grp"], result[VALUE_COLUMN], strict=True))
    assert values["zero"] == 0
    assert pd.isna(values["missing"])


def test_count_non_null_supports_categorical_target() -> None:
    df = pd.DataFrame({"grp": ["a", "a", "b"], "target": ["x", None, "y"]})
    result = apply_aggregation(
        df, group_by=["grp"], value_column="target", aggregation="count_non_null"
    )
    assert dict(zip(result["grp"], result[VALUE_COLUMN], strict=True)) == {"a": 1, "b": 1}


def test_duplicate_observations_are_preserved() -> None:
    df = pd.DataFrame({"grp": ["a", "a", "a"], "val": [1, 1, 1]})
    result = prepare_chart_data(
        df,
        {"chart_type": "bar", "x": "grp", "aggregation": "count_rows"},
    )
    assert result.data[VALUE_COLUMN].tolist() == [3]
    assert result.report.rows_input == 3


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


def test_category_filters_preserve_native_types_and_exclude_missing() -> None:
    df = pd.DataFrame({"code": [1, 2, 3, None], "val": [10, 20, 30, 40]})
    include = FilterSpec.from_dict(
        {"column": "code", "kind": "category_include", "values": [1, 3]}
    )
    filtered, report = apply_filters(df, [include])
    assert filtered["code"].tolist() == [1, 3]
    assert filtered["code"].dtype == df["code"].dtype
    assert report.rows_removed_by_index[0] == 2
    assert any("missing category values are excluded" in n for n in report.notes)

    exclude = FilterSpec.from_dict(
        {"column": "code", "kind": "category_exclude", "values": [1, 3]}
    )
    filtered, _ = apply_filters(df, [exclude])
    assert filtered["code"].tolist() == [2]


def test_number_range_is_inclusive_and_one_sided() -> None:
    df = pd.DataFrame({"val": [0.0, 5.0, 10.0, np.nan]})
    both = FilterSpec.from_dict(
        {"column": "val", "kind": "number_range", "min_value": 5, "max_value": 10}
    )
    filtered, report = apply_filters(df, [both])
    assert filtered["val"].tolist() == [5.0, 10.0]
    assert report.rows_removed_by_kind["number_range"] == 2

    lower_only = FilterSpec.from_dict(
        {"column": "val", "kind": "number_range", "min_value": 5, "include_missing": True}
    )
    filtered, _ = apply_filters(df, [lower_only])
    assert filtered["val"].isna().sum() == 1
    assert set(filtered["val"].dropna().tolist()) == {5.0, 10.0}


def test_date_range_includes_entire_final_calendar_day() -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2024-01-01 00:00:00",
                    "2024-01-31 23:59:59",
                    "2024-02-01 00:00:00",
                    None,
                ]
            )
        }
    )
    date_filter = FilterSpec.from_dict(
        {
            "column": "date",
            "kind": "date_range",
            "min_value": "2024-01-01",
            "max_value": "2024-01-31",
        }
    )
    filtered, report = apply_filters(df, [date_filter])
    assert len(filtered) == 2
    assert report.rows_removed_by_kind["date_range"] == 2

    with_missing = FilterSpec.from_dict(
        {
            "column": "date",
            "kind": "date_range",
            "min_value": "2024-01-01",
            "max_value": "2024-01-31",
            "include_missing": True,
        }
    )
    filtered, _ = apply_filters(df, [with_missing])
    assert filtered["date"].isna().sum() == 1


def test_missing_filter_modes() -> None:
    df = pd.DataFrame({"cat": ["a", None, "b", None]})
    only_missing = FilterSpec.from_dict(
        {"column": "cat", "kind": "missing", "missing_mode": "only_missing"}
    )
    only_non_missing = FilterSpec.from_dict(
        {"column": "cat", "kind": "missing", "missing_mode": "only_non_missing"}
    )
    assert apply_filters(df, [only_missing])[0]["cat"].isna().all()
    assert apply_filters(df, [only_non_missing])[0]["cat"].notna().all()


def test_combined_filters_use_and_logic_and_are_applied_before_aggregation() -> None:
    df = pd.DataFrame(
        {
            "country": ["FR", "DE", "FR", "ES"],
            "status": ["Delivered", "Cancelled", "Delivered", "Delivered"],
            "revenue": [100.0, 50.0, np.nan, 25.0],
        }
    )
    prepared = prepare_chart_data(
        df,
        {
            "chart_type": "bar",
            "x": "country",
            "y": "revenue",
            "aggregation": "sum",
            "sort": "y_desc",
            "filters": [
                {
                    "column": "country",
                    "kind": "category_include",
                    "values": ["FR", "ES"],
                },
                {
                    "column": "status",
                    "kind": "category_exclude",
                    "values": ["Cancelled"],
                },
                {"column": "revenue", "kind": "missing", "missing_mode": "only_non_missing"},
            ],
        },
    )
    assert prepared.data["value"].tolist() == [100.0, 25.0]
    assert prepared.report.rows_after_filters == 2
    assert set(prepared.report.rows_removed_by_filters) == {
        "category_include",
        "category_exclude",
        "missing",
    }


def test_filtering_never_mutates_original_dataframe() -> None:
    df = small_df()
    original = df.copy(deep=True)
    apply_filters(
        df,
        [FilterSpec.from_dict({"column": "grp", "kind": "category_include", "values": ["a"]})],
    )
    pd.testing.assert_frame_equal(df, original)


# ---------------------------------------------------------------------------
# Missing grouping values, infinite values and empty results
# ---------------------------------------------------------------------------


def test_missing_grouping_categories_are_retained_by_default() -> None:
    df = pd.DataFrame({"grp": ["a", None, "b"], "val": [1.0, 2.0, 3.0]})
    result = prepare_chart_data(
        df, {"chart_type": "bar", "x": "grp", "y": "val", "aggregation": "sum"}
    )
    assert len(result.data) == 3
    assert result.data["grp"].isna().sum() == 1
    assert result.report.grouping_missing_policy == "include"
    assert any("missing grouping values" in w for w in result.report.warnings)


def test_missing_grouping_categories_can_be_excluded_explicitly() -> None:
    df = pd.DataFrame({"grp": ["a", None, "b"], "val": [1.0, 2.0, 3.0]})
    result = prepare_chart_data(
        df,
        {
            "chart_type": "bar",
            "x": "grp",
            "y": "val",
            "aggregation": "sum",
            "include_missing_groups": False,
        },
    )
    assert len(result.data) == 2
    assert result.report.missing_values_excluded["grouping"] == 1
    assert result.report.rows_used == 2
    assert result.report.grouping_missing_policy == "exclude"


def test_infinite_values_are_converted_and_reported() -> None:
    df = pd.DataFrame({"grp": ["a", "a", "b"], "val": [1.0, np.inf, -np.inf]})
    result = prepare_chart_data(
        df, {"chart_type": "bar", "x": "grp", "y": "val", "aggregation": "sum"}
    )
    values = dict(zip(result.data["grp"], result.data[VALUE_COLUMN], strict=True))
    assert values["a"] == 1.0
    assert pd.isna(values["b"])
    assert result.report.infinite_values_converted["val"] == 2
    assert any("infinite" in w for w in result.report.warnings)


def test_empty_result_after_filters_is_handled() -> None:
    df = pd.DataFrame({"grp": ["a", "b"], "val": [1.0, 2.0]})
    result = prepare_chart_data(
        df,
        {
            "chart_type": "bar",
            "x": "grp",
            "y": "val",
            "aggregation": "sum",
            "filters": [{"column": "grp", "kind": "category_include", "values": ["missing"]}],
        },
    )
    assert result.data.empty
    assert result.report.rows_after_filters == 0
    assert result.report.rows_output == 0
    assert any("No rows remain after filters" in w for w in result.report.warnings)


# ---------------------------------------------------------------------------
# Date conversion and time-series aggregation
# ---------------------------------------------------------------------------


def test_explicit_date_conversion_with_coerce_drop() -> None:
    df = pd.DataFrame(
        {
            "order_date": ["2024-01-01", "not-a-date", None, "2024-01-03"],
            "revenue": [10.0, 20.0, 30.0, 40.0],
        }
    )
    result = prepare_chart_data(
        df,
        {
            "chart_type": "line",
            "x": "order_date",
            "date_column": "order_date",
            "y": "revenue",
            "aggregation": "sum",
            "time_grain": "day",
            "convert_dates": True,
        },
    )
    assert result.report.invalid_dates_dropped == 1
    assert result.report.missing_values_excluded["date:order_date"] == 1
    assert result.report.rows_before_filters == 2
    assert result.data[VALUE_COLUMN].tolist() == [10.0, 40.0]


def test_explicit_date_conversion_with_raise_policy() -> None:
    df = pd.DataFrame({"order_date": ["2024-01-01", "bad"], "revenue": [1.0, 2.0]})
    with pytest.raises(ValueError, match="invalid date"):
        prepare_chart_data(
            df,
            {
                "chart_type": "line",
                "x": "order_date",
                "date_column": "order_date",
                "y": "revenue",
                "aggregation": "sum",
                "time_grain": "month",
                "convert_dates": True,
                "date_invalid_policy": "raise",
            },
        )


def test_object_date_column_is_not_converted_without_opt_in() -> None:
    df = pd.DataFrame({"order_date": ["2024-01-01"], "revenue": [1.0]})
    with pytest.raises(ValueError, match="Invalid chart specification"):
        prepare_chart_data(
            df,
            {
                "chart_type": "line",
                "x": "order_date",
                "y": "revenue",
                "aggregation": "sum",
                "time_grain": "month",
            },
        )


@pytest.mark.parametrize(
    ("time_grain", "dates", "expected"),
    [
        ("day", ["2024-01-01 12:00", "2024-01-01 23:00"], ["2024-01-01"]),
        ("week", ["2024-01-01", "2024-01-07"], ["2024-01-01"]),
        ("month", ["2024-01-15", "2024-01-31"], ["2024-01-01"]),
        ("quarter", ["2024-01-15", "2024-03-31"], ["2024-01-01"]),
        ("year", ["2024-05-01", "2024-12-31"], ["2024-01-01"]),
    ],
)
def test_all_time_grains_use_period_start_boundaries(
    time_grain: str, dates: list[str], expected: list[str]
) -> None:
    df = pd.DataFrame({"date": pd.to_datetime(dates), "val": [1.0, 2.0]})
    result = prepare_chart_data(
        df,
        {
            "chart_type": "line",
            "x": "date",
            "date_column": "date",
            "y": "val",
            "aggregation": "sum",
            "time_grain": time_grain,
        },
    )
    assert result.data["date"].dt.strftime("%Y-%m-%d").tolist() == expected
    assert result.data[VALUE_COLUMN].tolist() == [3.0]


def test_weekly_boundary_documented_as_monday_start() -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-07", "2024-01-08"]),
            "val": [1.0, 2.0, 4.0],
        }
    )
    result = prepare_chart_data(
        df,
        {
            "chart_type": "line",
            "x": "date",
            "date_column": "date",
            "y": "val",
            "aggregation": "sum",
            "time_grain": "week",
        },
    )
    assert result.data["date"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-01", "2024-01-08"]
    assert result.data[VALUE_COLUMN].tolist() == [3.0, 4.0]


def test_time_series_is_sorted_chronologically() -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-03-01", "2024-01-01", "2024-02-01"]),
            "val": [30.0, 10.0, 20.0],
        }
    )
    result = prepare_chart_data(
        df,
        {
            "chart_type": "line",
            "x": "date",
            "date_column": "date",
            "y": "val",
            "aggregation": "sum",
            "time_grain": "month",
            "sort": "y_desc",
        },
    )
    assert result.data["date"].dt.strftime("%Y-%m").tolist() == ["2024-01", "2024-02", "2024-03"]
    assert result.applied_spec.sort == "x_asc"


def test_date_range_filter_can_use_explicit_conversion_on_object_column() -> None:
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-02-01", "2024-03-01"],
            "val": [1.0, 2.0, 3.0],
        }
    )
    result = prepare_chart_data(
        df,
        {
            "chart_type": "bar",
            "x": "date",
            "y": "val",
            "aggregation": "sum",
            "date_column": "date",
            "convert_dates": True,
            "filters": [
                {
                    "column": "date",
                    "kind": "date_range",
                    "min_value": "2024-01-01",
                    "max_value": "2024-02-29",
                }
            ],
        },
    )
    assert result.data[VALUE_COLUMN].tolist() == [1.0, 2.0]


# ---------------------------------------------------------------------------
# Sorting and Top N
# ---------------------------------------------------------------------------


def test_top_n_with_color_ranks_distinct_x_before_splitting() -> None:
    df = pd.DataFrame(
        {
            "x": ["A", "A", "B", "B", "C"],
            "color": ["c1", "c2", "c1", "c2", "c1"],
            "val": [60.0, 40.0, 55.0, 45.0, 30.0],
        }
    )
    result = prepare_chart_data(
        df,
        {
            "chart_type": "bar",
            "x": "x",
            "y": "val",
            "color": "color",
            "aggregation": "sum",
            "top_n": 2,
            "sort": "y_desc",
        },
    )
    assert set(result.data["x"]) == {"A", "B"}
    assert result.report.categories_excluded == 1
    # Overall ranking is A=100, B=100, C=30; the tie is broken by x ascending.
    # The displayed y_desc order then sorts the color subgroups by their values.
    assert result.data["x"].tolist() == ["A", "B", "B", "A"]


def test_top_n_non_additive_ranking_uses_original_observations() -> None:
    df = pd.DataFrame(
        {
            "x": ["A", "A", "B", "B"],
            "color": ["c1", "c2", "c1", "c2"],
            "val": [100.0, 0.0, 60.0, 60.0],
        }
    )
    result = prepare_chart_data(
        df,
        {
            "chart_type": "bar",
            "x": "x",
            "y": "val",
            "color": "color",
            "aggregation": "mean",
            "top_n": 1,
        },
    )
    # Overall means: A=50, B=60. B wins even though A has the largest subgroup mean.
    assert set(result.data["x"]) == {"B"}
    assert result.report.categories_excluded == 1


def test_sorting_has_deterministic_tie_breaking() -> None:
    df = pd.DataFrame({"x": ["b", "a", "c"], "val": [10.0, 10.0, 10.0]})
    result = prepare_chart_data(
        df,
        {"chart_type": "bar", "x": "x", "y": "val", "aggregation": "sum", "sort": "y_desc"},
    )
    assert result.data["x"].tolist() == ["a", "b", "c"]


# ---------------------------------------------------------------------------
# Raw plots, correlation, donut
# ---------------------------------------------------------------------------


def test_raw_plots_exclude_missing_required_fields_and_report() -> None:
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, np.nan, 4.0],
            "y": [10.0, np.nan, 30.0, 40.0],
            "grp": ["a", "a", "b", "b"],
        }
    )
    hist = prepare_chart_data(df, {"chart_type": "histogram", "x": "x", "bins": 5})
    assert hist.data["x"].tolist() == [1.0, 2.0, 4.0]
    assert hist.report.missing_values_excluded["plot:x"] == 1

    scatter = prepare_chart_data(df, {"chart_type": "scatter", "x": "x", "y": "y"})
    assert len(scatter.data) == 2
    assert scatter.report.missing_values_excluded["plot:x_and_y"] == 2

    box = prepare_chart_data(df, {"chart_type": "box", "x": "grp", "y": "y"})
    assert len(box.data) == 3
    assert box.report.missing_values_excluded["plot:y"] == 1
    assert "grouping" not in box.report.missing_values_excluded
    assert "grouping:grp" not in box.report.missing_values_excluded

def test_box_missing_grouping_is_retained_as_real_group_by_default() -> None:
    df = pd.DataFrame({"category": ["A", None, "B", None], "profit": [1.0, 2.0, 3.0, 4.0]})
    result = prepare_chart_data(df, {"chart_type": "box", "x": "category", "y": "profit"})

    assert len(result.data) == 4
    assert result.report.rows_used == 4
    assert result.report.missing_values_excluded == {}
    assert result.report.grouping_missing_policy == "include"
    assert any("missing grouping value(s)" in w and "category" in w for w in result.report.warnings)


def test_box_missing_grouping_can_be_excluded_and_reported_separately() -> None:
    df = pd.DataFrame({"category": ["A", None, "B", None], "profit": [1.0, 2.0, 3.0, 4.0]})
    result = prepare_chart_data(
        df,
        {
            "chart_type": "box",
            "x": "category",
            "y": "profit",
            "include_missing_groups": False,
        },
    )

    assert len(result.data) == 2
    assert result.report.rows_used == 2
    assert result.report.missing_values_excluded["grouping:category"] == 2
    assert "plot:y" not in result.report.missing_values_excluded
    assert result.report.grouping_missing_policy == "exclude"
    assert any("Excluded 2 row(s)" in w for w in result.report.warnings)


def test_box_missing_numeric_and_missing_grouping_are_reported_separately() -> None:
    df = pd.DataFrame(
        {
            "category": ["A", None, "B", None, "C"],
            "profit": [1.0, 2.0, np.nan, 4.0, np.nan],
        }
    )
    result = prepare_chart_data(
        df,
        {
            "chart_type": "box",
            "x": "category",
            "y": "profit",
            "include_missing_groups": False,
        },
    )

    # Missing numeric y excludes rows first; missing grouping is counted only for valid rows.
    assert len(result.data) == 1
    assert result.data["category"].tolist() == ["A"]
    assert result.report.missing_values_excluded["plot:y"] == 2
    assert result.report.missing_values_excluded["grouping:category"] == 2



def test_correlation_undefined_values_are_not_replaced_with_zero() -> None:
    df = pd.DataFrame(
        {
            "a": [1.0, 1.0, 1.0],
            "b": [1.0, 2.0, 3.0],
        }
    )
    result = prepare_chart_data(
        df, {"chart_type": "correlation_heatmap", "columns": ["a", "b"]}
    )
    matrix = result.data.set_index("column")
    assert pd.isna(matrix.loc["a", "b"])
    assert pd.isna(matrix.loc["b", "a"])
    assert any("constant" in w for w in result.report.warnings)
    assert any("remain NaN" in w for w in result.report.warnings)


def test_correlation_insufficient_paired_observations_warns() -> None:
    df = pd.DataFrame({"a": [1.0, np.nan, np.nan], "b": [2.0, 3.0, 4.0]})
    result = prepare_chart_data(
        df, {"chart_type": "correlation_heatmap", "columns": ["a", "b"]}
    )
    assert any("fewer than two paired observations" in w for w in result.report.warnings)


def test_donut_rejects_negative_aggregated_values() -> None:
    df = pd.DataFrame({"label": ["a", "b"], "val": [10.0, -5.0]})
    with pytest.raises(ValueError, match="negative aggregated slice"):
        prepare_chart_data(
            df,
            {"chart_type": "donut", "x": "label", "y": "val", "aggregation": "sum"},
        )


def test_donut_rejects_zero_total() -> None:
    df = pd.DataFrame({"label": ["a", "b"], "val": [0.0, 0.0]})
    with pytest.raises(ValueError, match="zero total"):
        prepare_chart_data(
            df,
            {"chart_type": "donut", "x": "label", "y": "val", "aggregation": "sum"},
        )


def test_donut_top_n_warning_explains_displayed_total() -> None:
    df = pd.DataFrame({"label": ["a", "b", "c"], "val": [50.0, 30.0, 20.0]})
    result = prepare_chart_data(
        df,
        {
            "chart_type": "donut",
            "x": "label",
            "y": "val",
            "aggregation": "sum",
            "top_n": 2,
        },
    )
    assert result.report.categories_excluded == 1
    assert any("Donut percentages are based on the displayed total" in w for w in result.report.warnings)


def test_donut_without_y_defaults_to_count_rows() -> None:
    df = pd.DataFrame({"label": ["a", "a", "b"]})
    result = prepare_chart_data(df, {"chart_type": "donut", "x": "label"})
    assert result.applied_spec.aggregation == "count_rows"
    assert dict(zip(result.data["label"], result.data[VALUE_COLUMN], strict=True)) == {"a": 2, "b": 1}
    assert any("defaulting to count_rows" in w for w in result.report.warnings)


def test_bar_without_y_defaults_to_count_rows() -> None:
    df = pd.DataFrame({"grp": ["a", "a", "b"]})
    result = prepare_chart_data(df, {"chart_type": "bar", "x": "grp"})
    assert result.applied_spec.aggregation == "count_rows"
    assert result.data[VALUE_COLUMN].tolist() == [2, 1]


# ---------------------------------------------------------------------------
# Preservation and sample dataset integration
# ---------------------------------------------------------------------------


def test_preparation_never_mutates_original_dataframe() -> None:
    df = small_df()
    original = df.copy(deep=True)
    prepare_chart_data(
        df,
        {
            "chart_type": "line",
            "x": "date",
            "date_column": "date",
            "y": "val",
            "aggregation": "sum",
            "time_grain": "month",
        },
    )
    pd.testing.assert_frame_equal(df, original)


def test_sample_top_five_countries_by_total_revenue() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    spec = {
        "chart_type": "bar",
        "x": "country",
        "y": "revenue",
        "aggregation": "sum",
        "sort": "y_desc",
        "top_n": 5,
    }
    result = prepare_chart_data(df, spec)

    expected = (
        df.groupby("country")["revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
        .round(2)
    )
    assert result.data["country"].tolist() == expected.index.tolist()
    assert result.data[VALUE_COLUMN].round(2).tolist() == expected.tolist()
    assert result.report.rows_input == 5000
    assert result.report.rows_output == 5


def test_sample_monthly_revenue_across_2024_and_2025() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    spec = {
        "chart_type": "line",
        "x": "order_date",
        "date_column": "order_date",
        "y": "revenue",
        "aggregation": "sum",
        "time_grain": "month",
        "convert_dates": True,
        "sort": "x_asc",
    }
    result = prepare_chart_data(df, spec)

    dates = pd.to_datetime(df["order_date"], format="%Y-%m-%d")
    expected = (
        df.assign(_month=dates.dt.to_period("M").dt.start_time)
        .groupby("_month")["revenue"]
        .sum()
        .sort_index()
    )
    assert len(result.data) == 24
    assert result.data["order_date"].tolist() == expected.index.tolist()
    assert result.data[VALUE_COLUMN].round(2).tolist() == expected.round(2).tolist()


def test_sample_average_profit_by_category_excluding_cancelled_orders() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    spec = {
        "chart_type": "bar",
        "x": "category",
        "y": "profit",
        "aggregation": "mean",
        "filters": [
            {
                "column": "order_status",
                "kind": "category_exclude",
                "values": ["Cancelled"],
            }
        ],
        "sort": "y_desc",
    }
    result = prepare_chart_data(df, spec)

    filtered = df[df["order_status"] != "Cancelled"]
    # The default policy retains missing grouping values as their own group and
    # reports them in the preparation report.
    expected = (
        filtered.groupby("category", dropna=False)["profit"]
        .mean()
        .sort_values(ascending=False)
    )
    assert result.data["category"].tolist() == expected.index.tolist()
    assert result.data[VALUE_COLUMN].round(6).tolist() == expected.round(6).tolist()
    assert result.report.grouping_missing_policy == "include"
    assert any("missing grouping values" in w for w in result.report.warnings)
    assert result.report.rows_removed_by_filters["category_exclude"] == len(df) - len(filtered)
