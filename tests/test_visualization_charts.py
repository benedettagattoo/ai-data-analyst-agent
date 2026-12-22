"""Tests for Phase 3 Plotly chart generation."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.visualization import (
    PALETTE,
    VALUE_COLUMN,
    ChartSpec,
    build_chart,
    build_figure,
    histogram_bins,
    prepare_chart_data,
)


def small_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "grp": ["b", "a", "b", "c"],
            "label": ["A", "A", "B", "C"],
            "color": ["c1", "c2", "c1", "c2"],
            "val": [10.0, 20.0, 5.0, 30.0],
            "other": [2.0, 4.0, 1.0, 8.0],
            "date": pd.to_datetime(
                ["2024-01-15", "2024-02-20", "2024-01-05", "2024-03-10"]
            ),
        }
    )


def chart_specs() -> list[dict[str, object]]:
    return [
        {"chart_type": "bar", "x": "grp", "y": "val", "aggregation": "sum"},
        {
            "chart_type": "line",
            "x": "date",
            "date_column": "date",
            "y": "val",
            "aggregation": "sum",
            "time_grain": "month",
        },
        {"chart_type": "histogram", "x": "val", "bins": 3},
        {"chart_type": "scatter", "x": "val", "y": "other"},
        {"chart_type": "box", "x": "grp", "y": "val"},
        {"chart_type": "correlation_heatmap", "columns": ["val", "other"]},
        {"chart_type": "donut", "x": "label", "y": "val", "aggregation": "sum"},
    ]


# ---------------------------------------------------------------------------
# Public API and figure basics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "expected_trace"),
    [
        (chart_specs()[0], "bar"),
        (chart_specs()[1], "scatter"),
        (chart_specs()[2], "bar"),
        (chart_specs()[3], "scattergl"),
        (chart_specs()[4], "box"),
        (chart_specs()[5], "heatmap"),
        (chart_specs()[6], "pie"),
    ],
)
def test_all_chart_types_return_expected_trace_types(
    spec: dict[str, object], expected_trace: str
) -> None:
    fig, _ = build_chart(small_df(), spec)
    assert fig.data
    assert all(trace.type == expected_trace for trace in fig.data)
    assert fig.layout.paper_bgcolor == "rgba(0, 0, 0, 0)"
    assert fig.layout.plot_bgcolor == "rgba(0, 0, 0, 0)"


def test_build_chart_accepts_chartspec_and_dict() -> None:
    df = small_df()
    raw = {"chart_type": "bar", "x": "grp", "y": "val", "aggregation": "sum"}
    fig_dict, _ = build_chart(df, raw)
    fig_spec, _ = build_chart(df, ChartSpec.from_dict(raw))
    assert fig_dict.to_json() == fig_spec.to_json()


def test_build_chart_prepares_data_exactly_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.visualization.charts as charts

    calls: list[int] = []
    real = charts.prepare_chart_data

    def counted(df: pd.DataFrame, spec: object) -> object:
        calls.append(1)
        return real(df, spec)

    monkeypatch.setattr(charts, "prepare_chart_data", counted)
    build_chart(small_df(), {"chart_type": "bar", "x": "grp", "aggregation": "count_rows"})
    assert len(calls) == 1


@pytest.mark.parametrize("spec", chart_specs())
def test_all_figures_are_json_serializable(spec: dict[str, object]) -> None:
    fig, _ = build_chart(small_df(), spec)
    payload = json.loads(fig.to_json())
    assert payload["data"]
    assert "layout" in payload


@pytest.mark.parametrize(
    ("spec", "expected_fragment"),
    [
        ({"chart_type": "bar", "x": "grp", "y": "val", "aggregation": "sum"}, "Total val by grp"),
        (
            {
                "chart_type": "line",
                "x": "date",
                "date_column": "date",
                "y": "val",
                "aggregation": "mean",
                "time_grain": "month",
            },
            "Average val over date (monthly)",
        ),
        ({"chart_type": "histogram", "x": "val", "bins": 4}, "Distribution of val"),
        ({"chart_type": "scatter", "x": "val", "y": "other"}, "other vs val"),
        ({"chart_type": "box", "x": "grp", "y": "val"}, "Distribution of val by grp"),
        (
            {"chart_type": "correlation_heatmap", "columns": ["val", "other"]},
            "Pearson correlation matrix",
        ),
        (
            {"chart_type": "donut", "x": "label", "y": "val", "aggregation": "sum"},
            "Total val share by label",
        ),
    ],
)
def test_dynamic_titles_include_spec_context(
    spec: dict[str, object], expected_fragment: str
) -> None:
    fig, _ = build_chart(small_df(), spec)
    assert expected_fragment in str(fig.layout.title.text)


def test_theme_uses_transparent_backgrounds_and_palette() -> None:
    fig, _ = build_chart(
        small_df(), {"chart_type": "bar", "x": "grp", "aggregation": "count_rows"}
    )
    assert fig.layout.paper_bgcolor == "rgba(0, 0, 0, 0)"
    assert fig.layout.plot_bgcolor == "rgba(0, 0, 0, 0)"
    assert fig.data[0].marker.color == PALETTE["indigo"]


def test_display_formatting_keeps_large_values_readable() -> None:
    from src.visualization.style import format_number

    assert format_number(1_560_182.29) == "1,560,182.29"
    assert format_number(14.11) == "14.11"


def test_numeric_formatting_supports_currency_percentage_and_precision() -> None:
    from src.visualization import NumericFormat
    from src.visualization.style import format_value

    assert format_value(1560182.29, NumericFormat("currency", 2, "EUR ")) == "EUR 1,560,182.29"
    assert format_value(0.104, NumericFormat("percentage", 1)) == "10.4%"
    assert format_value(12.3456, NumericFormat("decimal", 3)) == "12.346"
    assert format_value(12.0, NumericFormat("integer")) == "12"


def test_back_compat_chartspec_without_format_fields() -> None:
    spec = ChartSpec.from_dict({"chart_type": "bar", "x": "grp", "aggregation": "count_rows"})
    assert spec.value_format is None
    assert spec.x_format is None
    assert spec.y_format is None


def test_bar_currency_formatting_is_display_only_and_preserves_values() -> None:
    df = pd.DataFrame({"country": ["A", "B"], "revenue": [1560182.29, 14.11]})
    fig, prepared = build_chart(
        df,
        {
            "chart_type": "bar",
            "x": "country",
            "y": "revenue",
            "aggregation": "sum",
            "value_format": {"kind": "currency", "currency_symbol": "EUR ", "precision": 2},
        },
    )
    # Underlying values remain numeric.
    assert list(fig.data[0].y) == [1560182.29, 14.11]
    assert prepared.data["value"].tolist() == [1560182.29, 14.11]
    # Display formatting is applied to hover/labels.
    assert "EUR 1,560,182.29" in fig.data[0].customdata[0][3]
    assert fig.layout.yaxis.tickprefix == "EUR "
    assert fig.layout.yaxis.tickformat == ",.2f"


def test_scatter_percentage_and_currency_formatting() -> None:
    df = pd.DataFrame({"discount": [0.1, 0.2], "profit": [12.5, 1000.0]})
    fig, _ = build_chart(
        df,
        {
            "chart_type": "scatter",
            "x": "discount",
            "y": "profit",
            "x_format": {"kind": "percentage", "precision": 1},
            "y_format": {"kind": "currency", "currency_symbol": "EUR ", "precision": 2},
        },
    )
    # Raw plotted values remain fractions/euros as numbers.
    assert list(fig.data[0].x) == [0.1, 0.2]
    assert list(fig.data[0].y) == [12.5, 1000.0]
    assert "10.0%" in fig.data[0].hovertemplate or "10.0%" in str(fig.data[0].customdata)
    assert fig.data[0].customdata[0][0] == "10.0%"
    assert fig.data[0].customdata[0][1] == "EUR 12.50"
    assert fig.layout.xaxis.tickformat == ",.1%"
    assert fig.layout.yaxis.tickprefix == "EUR "


def test_box_missing_group_retained_and_reported() -> None:
    df = pd.DataFrame({"category": ["A", None, "A", "B"], "profit": [1.0, 2.0, 3.0, 4.0]})
    fig, prepared = build_chart(df, {"chart_type": "box", "x": "category", "y": "profit"})

    counts = {trace.name: len(trace.y) for trace in fig.data}
    assert counts["A"] == 2
    assert counts["B"] == 1
    assert counts["(missing)"] == 1
    assert sum(counts.values()) == 4
    assert prepared.report.rows_used == 4
    assert prepared.report.missing_values_excluded == {}
    assert any("Retained 1 row(s)" in w for w in fig.layout.meta["warnings"])
    assert fig.layout.meta["missing_values_excluded"] == {}


def test_box_missing_group_excluded_and_reported() -> None:
    df = pd.DataFrame({"category": ["A", None, "A", "B"], "profit": [1.0, 2.0, 3.0, 4.0]})
    fig, prepared = build_chart(
        df,
        {
            "chart_type": "box",
            "x": "category",
            "y": "profit",
            "include_missing_groups": False,
        },
    )

    counts = {trace.name: len(trace.y) for trace in fig.data}
    assert "(missing)" not in counts
    assert sum(counts.values()) == 3
    assert prepared.report.rows_used == 3
    assert prepared.report.missing_values_excluded == {"grouping:category": 1}
    assert fig.layout.meta["missing_values_excluded"] == {"grouping:category": 1}
    assert any("Excluded 1 row(s)" in w for w in fig.layout.meta["warnings"])


def test_box_missing_numeric_and_grouping_reported_separately() -> None:
    df = pd.DataFrame({"category": ["A", None, "B", None], "profit": [1.0, 2.0, np.nan, np.nan]})
    fig, prepared = build_chart(
        df,
        {
            "chart_type": "box",
            "x": "category",
            "y": "profit",
            "include_missing_groups": False,
        },
    )
    # Two rows dropped for missing numeric y; one remaining row dropped for missing category.
    assert prepared.report.missing_values_excluded["plot:y"] == 2
    assert prepared.report.missing_values_excluded["grouping:category"] == 1
    assert sum(len(trace.y) for trace in fig.data) == 1
    assert fig.layout.meta["missing_values_excluded"] == {
        "plot:y": 2,
        "grouping:category": 1,
    }


def test_box_literal_missing_label_does_not_collide() -> None:
    df = pd.DataFrame({"category": ["(missing)", None, "A"], "profit": [1.0, 2.0, 3.0]})
    fig, _ = build_chart(df, {"chart_type": "box", "x": "category", "y": "profit"})
    names = sorted(trace.name for trace in fig.data)
    assert "(missing)" in names
    assert "(missing) 2" in names
    assert "A" in names


def test_duplicate_notice_uses_metadata_without_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.visualization.prepare as prep

    df = pd.DataFrame({"grp": ["a", "a", "b"], "val": [1.0, 1.0, 2.0]})
    original = df.copy(deep=True)
    calls: list[int] = []
    real = prep.count_duplicate_rows

    def counted(frame: pd.DataFrame) -> int:
        calls.append(1)
        return real(frame)

    monkeypatch.setattr(prep, "count_duplicate_rows", counted)
    fig, prepared = build_chart(
        df,
        {
            "chart_type": "bar",
            "x": "grp",
            "y": "val",
            "aggregation": "sum",
            "filters": [{"column": "grp", "kind": "category_exclude", "values": ["b"]}],
        },
        dataset_metadata={"duplicate_rows": 99},
    )

    # Metadata supplies dataset-level count; only the filtered frame is scanned.
    assert len(calls) == 1
    assert prepared.report.dataset_duplicate_rows == 99
    assert prepared.report.remaining_duplicate_rows == 1
    assert prepared.report.duplicate_count_source == "metadata"
    assert "99 fully duplicated row(s)" in (prepared.report.duplicate_notice or "")
    assert "1 remain in the chart input after filtering" in (prepared.report.duplicate_notice or "")
    assert fig.layout.meta["duplicates"]["dataset_rows"] == 99
    assert fig.layout.meta["duplicate_notice"] == prepared.report.duplicate_notice
    pd.testing.assert_frame_equal(df, original)


# ---------------------------------------------------------------------------
# Bar
# ---------------------------------------------------------------------------


def test_bar_grouped_ordering_and_values() -> None:
    df = pd.DataFrame(
        {
            "x": ["A", "A", "B", "B", "C"],
            "color": ["c1", "c2", "c1", "c2", "c1"],
            "val": [60.0, 40.0, 55.0, 45.0, 30.0],
        }
    )
    fig, _ = build_chart(
        df,
        {
            "chart_type": "bar",
            "x": "x",
            "y": "val",
            "color": "color",
            "aggregation": "sum",
            "sort": "y_desc",
            "top_n": 2,
        },
    )

    assert len(fig.data) == 2
    assert list(fig.layout.xaxis.categoryarray) == ["A", "B"]
    values = {
        trace.name: dict(zip(trace.x, trace.y, strict=True))
        for trace in fig.data
    }
    assert values["c1"] == {"A": 60.0, "B": 55.0}
    assert values["c2"] == {"B": 45.0, "A": 40.0}
    assert fig.layout.barmode == "group"


def test_bar_missing_category_label_is_explicit() -> None:
    df = pd.DataFrame({"grp": ["a", None, "b"], "val": [1.0, 2.0, 3.0]})
    fig, _ = build_chart(
        df, {"chart_type": "bar", "x": "grp", "y": "val", "aggregation": "sum"}
    )
    assert list(fig.data[0].x) == ["a", "b", "(missing)"]
    assert list(fig.layout.xaxis.categoryarray) == ["a", "b", "(missing)"]


def test_bar_supports_negative_values() -> None:
    df = pd.DataFrame({"grp": ["a", "b"], "val": [-10.0, 5.0]})
    fig, _ = build_chart(
        df, {"chart_type": "bar", "x": "grp", "y": "val", "aggregation": "sum"}
    )
    assert list(fig.data[0].y) == [-10.0, 5.0]
    assert fig.layout.yaxis.zeroline is True


# ---------------------------------------------------------------------------
# Line
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("grain", "dates", "expected"),
    [
        ("day", ["2024-01-01 08:00", "2024-01-01 22:00"], ["2024-01-01"]),
        ("week", ["2024-01-01", "2024-01-07"], ["2024-01-01"]),
        ("month", ["2024-01-05", "2024-01-20"], ["2024-01"]),
        ("quarter", ["2024-01-05", "2024-03-20"], ["2024-Q1"]),
        ("year", ["2024-01-05", "2024-11-20"], ["2024"]),
    ],
)
def test_line_time_grains_are_chronological(
    grain: str, dates: list[str], expected: list[str]
) -> None:
    df = pd.DataFrame({"date": pd.to_datetime(dates), "val": [1.0, 2.0]})
    fig, _ = build_chart(
        df,
        {
            "chart_type": "line",
            "x": "date",
            "date_column": "date",
            "y": "val",
            "aggregation": "sum",
            "time_grain": grain,
        },
    )
    labels = [value.strftime("%Y-%m-%d") for value in fig.data[0].x]
    assert labels == expected if grain in {"day", "week"} else len(labels) == 1
    assert list(fig.data[0].y) == [3.0]
    assert "%{customdata[0]}" in fig.data[0].hovertemplate
    if grain == "month":
        assert fig.layout.xaxis.tickformat == "%Y-%m"
    if grain == "quarter":
        assert list(fig.layout.xaxis.ticktext) == expected
    if grain == "year":
        assert fig.layout.xaxis.tickformat == "%Y"


def test_line_missing_periods_are_gaps_not_zero_or_connection() -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-05", "2024-03-20"]),
            "val": [10.0, 30.0],
        }
    )
    fig, _ = build_chart(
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
    assert fig.data[0].connectgaps is False
    assert list(fig.data[0].y) == [10.0, None, 30.0]
    assert 0.0 not in [value for value in fig.data[0].y if value is not None]


def test_line_multiple_color_series() -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-02-01"]),
            "cat": ["x", "y", "x"],
            "val": [1.0, 2.0, 3.0],
        }
    )
    fig, _ = build_chart(
        df,
        {
            "chart_type": "line",
            "x": "date",
            "date_column": "date",
            "y": "val",
            "color": "cat",
            "aggregation": "sum",
            "time_grain": "month",
        },
    )
    assert len(fig.data) == 2
    assert {trace.name for trace in fig.data} == {"x", "y"}
    assert all(list(trace.x) == list(fig.data[0].x) for trace in fig.data)


def test_line_keeps_chronological_order_even_when_metric_sort_is_requested() -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-03-01", "2024-01-01", "2024-02-01"]),
            "val": [1.0, 100.0, 50.0],
        }
    )
    fig, prepared = build_chart(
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
    assert prepared.applied_spec.sort == "x_asc"
    assert [value.strftime("%Y-%m") for value in fig.data[0].x] == [
        "2024-01",
        "2024-02",
        "2024-03",
    ]
    assert list(fig.data[0].y) == [100.0, 50.0, 1.0]


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------


def test_histogram_counts_boundaries_and_metadata() -> None:
    df = pd.DataFrame({"val": [-5.0, -1.0, 0.0, 2.0, np.nan, np.inf]})
    spec = {"chart_type": "histogram", "x": "val", "bins": 3}
    table = histogram_bins(prepare_chart_data(df, spec))
    fig, prepared = build_chart(df, spec)

    expected_counts, expected_edges = np.histogram([-5.0, -1.0, 0.0, 2.0], bins=3)
    assert table["frequency"].sum() == 4
    assert table["frequency"].tolist() == expected_counts.tolist()
    assert table["bin_start"].tolist() == expected_edges[:-1].tolist()
    assert table["bin_end"].tolist() == expected_edges[1:].tolist()
    assert len(table) == 3
    assert list(fig.data[0].y) == table["frequency"].tolist()
    assert fig.layout.meta["histogram_bins"] == table.to_dict("records")
    assert prepared.report.infinite_values_converted["val"] == 1
    assert "Frequency: %{y}" in fig.data[0].hovertemplate
    assert "%{customdata[2]}" in fig.data[0].hovertemplate


@pytest.mark.parametrize(
    "values",
    [[5.0, 5.0, 5.0], [7.0]],
)
def test_histogram_constant_and_single_value(values: list[float]) -> None:
    df = pd.DataFrame({"val": values})
    table = histogram_bins(prepare_chart_data(df, {"chart_type": "histogram", "x": "val", "bins": 3}))
    fig, _ = build_chart(df, {"chart_type": "histogram", "x": "val", "bins": 3})
    assert table["frequency"].sum() == len(values)
    assert len(table) == 3
    assert sum(fig.data[0].y) == len(values)


# ---------------------------------------------------------------------------
# Scatter and box
# ---------------------------------------------------------------------------


def test_scatter_keeps_all_valid_observations_and_color_groups() -> None:
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0],
            "y": [2.0, 4.0, 6.0, 8.0, 10.0],
            "cat": ["a", "b", "a", "b", "a"],
        }
    )
    fig, prepared = build_chart(
        df, {"chart_type": "scatter", "x": "x", "y": "y", "color": "cat"}
    )
    assert len(fig.data) == 2
    assert sum(len(trace.x) for trace in fig.data) == prepared.report.rows_used == 5
    plotted = {
        pair
        for trace in fig.data
        for pair in zip(trace.x, trace.y, strict=True)
    }
    assert plotted == set(zip(df["x"], df["y"], strict=True))
    assert all(trace.type == "scattergl" for trace in fig.data)
    assert {trace.name for trace in fig.data} == {"a", "b"}
    assert all(trace.marker.opacity == 0.72 for trace in fig.data)


def test_box_grouping_and_quartile_method() -> None:
    df = pd.DataFrame(
        {
            "x": ["a", "a", "b", "b"],
            "color": ["p", "q", "p", "q"],
            "val": [1.0, 2.0, 3.0, 4.0],
        }
    )
    fig, _ = build_chart(
        df,
        {"chart_type": "box", "x": "x", "y": "val", "color": "color"},
    )
    assert len(fig.data) == 4
    assert {trace.name for trace in fig.data} == {"a / p", "b / p", "a / q", "b / q"}
    plotted = {trace.name: sorted(trace.y) for trace in fig.data}
    assert plotted == {
        "a / p": [1.0],
        "a / q": [2.0],
        "b / p": [3.0],
        "b / q": [4.0],
    }
    assert all(trace.quartilemethod == "linear" for trace in fig.data)
    assert all(trace.boxpoints == "outliers" for trace in fig.data)
    assert all(set(trace.x) in ({"a"}, {"b"}) for trace in fig.data)


# ---------------------------------------------------------------------------
# Correlation heatmap
# ---------------------------------------------------------------------------


def test_correlation_matrix_shape_scale_and_undefined_values() -> None:
    df = pd.DataFrame(
        {
            "a": [1.0, 1.0, 1.0],
            "b": [1.0, 2.0, 3.0],
            "c": [2.0, 1.0, 0.0],
        }
    )
    fig, _ = build_chart(
        df,
        {"chart_type": "correlation_heatmap", "columns": ["a", "b", "c"]},
    )
    trace = fig.data[0]
    assert len(trace.z) == 3
    assert all(len(row) == 3 for row in trace.z)
    assert trace.zmin == -1.0
    assert trace.zmax == 1.0
    assert trace.zmid == 0.0
    assert trace.colorscale[0][1] == PALETTE["rose"]
    assert trace.colorscale[-1][1] == PALETTE["indigo"]
    assert trace.z[0][0] is None
    assert trace.z[1][1] == 1.0
    assert trace.z[1][2] == pytest.approx(-1.0)
    assert trace.z[0][1] is None
    assert trace.text[0][1] == ""
    assert trace.customdata[0][1][2] == "undefined"
    serialized_z = json.loads(fig.to_json())["data"][0]["z"]
    assert serialized_z[0][1] is None
    assert fig.layout.yaxis.autorange == "reversed"
    assert fig.layout.yaxis.scaleanchor == "x"


# ---------------------------------------------------------------------------
# Donut
# ---------------------------------------------------------------------------


def test_donut_percentages_and_additive_total_annotation() -> None:
    df = pd.DataFrame({"label": ["a", "b", "c"], "val": [50.0, 30.0, 20.0]})
    fig, _ = build_chart(
        df, {"chart_type": "donut", "x": "label", "y": "val", "aggregation": "sum"}
    )
    assert fig.data[0].type == "pie"
    assert list(fig.data[0].labels) == ["a", "b", "c"]
    assert list(fig.data[0].values) == [50.0, 30.0, 20.0]
    assert "percent" in fig.data[0].textinfo
    annotations = [str(note.text) for note in fig.layout.annotations]
    assert any("Displayed total" in text and "100" in text for text in annotations)
    assert fig.layout.meta["additive_metric"] is True
    assert fig.layout.meta["displayed_total"] == 100.0


def test_donut_non_additive_metric_has_no_business_total() -> None:
    df = pd.DataFrame(
        {
            "label": ["a", "b", "c"],
            "val": [10.0, 20.0, 30.0],
        }
    )
    fig, _ = build_chart(
        df, {"chart_type": "donut", "x": "label", "y": "val", "aggregation": "mean"}
    )
    annotations = [str(note.text) for note in fig.layout.annotations]
    assert not any("Displayed total" in text for text in annotations)
    assert any("non-additive" in text for text in annotations)
    assert fig.layout.meta["additive_metric"] is False
    assert fig.layout.meta["displayed_total"] is None


def test_donut_top_n_percentage_note() -> None:
    df = pd.DataFrame({"label": ["a", "b", "c"], "val": [50.0, 30.0, 20.0]})
    fig, _ = build_chart(
        df,
        {
            "chart_type": "donut",
            "x": "label",
            "y": "val",
            "aggregation": "sum",
            "top_n": 2,
        },
    )
    annotations = [str(note.text) for note in fig.layout.annotations]
    assert any("Percentages refer to displayed categories only" in text for text in annotations)
    assert len(fig.data[0].labels) == 2


def test_donut_rejects_duplicate_category_rows() -> None:
    prepared = prepare_chart_data(
        pd.DataFrame({"label": ["a"], "val": [1.0]}),
        {"chart_type": "donut", "x": "label", "y": "val", "aggregation": "sum"},
    )
    duplicate = replace(
        prepared,
        data=pd.DataFrame(
            {
                "label": ["a", "a"],
                VALUE_COLUMN: [1.0, 2.0],
            }
        ),
    )
    with pytest.raises(ValueError, match="one aggregated value per category"):
        build_figure(duplicate)


def test_donut_negative_distribution_is_rejected_by_phase_two() -> None:
    df = pd.DataFrame({"label": ["a", "b"], "val": [50.0, -10.0]})
    with pytest.raises(ValueError, match="negative"):
        build_chart(
            df,
            {"chart_type": "donut", "x": "label", "y": "val", "aggregation": "sum"},
        )


# ---------------------------------------------------------------------------
# Cardinality, empty results and preservation
# ---------------------------------------------------------------------------


def test_high_cardinality_warning_is_accessible_without_truncation() -> None:
    df = pd.DataFrame({"grp": [f"cat-{i}" for i in range(60)]})
    fig, prepared = build_chart(
        df, {"chart_type": "bar", "x": "grp", "aggregation": "count_rows"}
    )
    assert len(fig.data[0].x) == 60
    assert prepared.report.rows_output == 60
    warnings = " ".join(str(item) for item in fig.layout.meta["warnings"])
    assert "60 distinct" in warnings
    assert "50" in warnings
    assert "top_n" in warnings


def test_empty_prepared_data_raises_clear_error() -> None:
    prepared = prepare_chart_data(
        pd.DataFrame({"grp": ["a", "b"], "val": [1.0, 2.0]}),
        {
            "chart_type": "bar",
            "x": "grp",
            "y": "val",
            "aggregation": "sum",
            "filters": [
                {"column": "grp", "kind": "category_include", "values": ["missing"]}
            ],
        },
    )
    assert prepared.data.empty
    with pytest.raises(ValueError, match="empty"):
        build_figure(prepared)


def test_build_chart_does_not_mutate_source_or_prepared_data() -> None:
    df = small_df()
    original = df.copy(deep=True)
    fig, prepared = build_chart(
        df, {"chart_type": "line", "x": "date", "y": "val", "aggregation": "mean"}
    )
    prepared_snapshot = prepared.data.copy(deep=True)
    build_figure(prepared)

    pd.testing.assert_frame_equal(df, original)
    pd.testing.assert_frame_equal(prepared.data, prepared_snapshot)
    assert fig.layout.template.data.to_plotly_json() == {}
    assert fig.layout.template.layout.to_plotly_json() == {}
    assert fig.to_plotly_json()["layout"].get("template") in (None, {})


def test_visualization_engine_has_no_streamlit_imports() -> None:
    import re
    from pathlib import Path

    import src.visualization as visualization_package

    package_dir = Path(visualization_package.__file__).resolve().parent
    pattern = re.compile(r"^\s*(?:import\s+streamlit|from\s+streamlit\b)", re.MULTILINE)
    for module in package_dir.glob("*.py"):
        assert not pattern.search(module.read_text(encoding="utf-8")), module.name
