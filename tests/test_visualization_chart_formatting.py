"""Regression tests for readable chart labels and explicit percentage formats.

Display formatting never rescales values, mutates DataFrame columns, changes SQL
identifiers or alters chart specification fields. ``percentage`` formats
fractions (0.342724 -> 34.27%), while ``percentage_points`` formats values that
are already scaled to percentage points (34.2724 -> 34.27%) without a second
multiplication by 100.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.ui.chart_builder import export_csv_bytes, underlying_data_for_display
from src.visualization import build_chart
from src.visualization.spec import VALUE_FORMATS, ChartSpec, NumericFormat
from src.visualization.style import format_number, format_value, humanize_identifier, tick_format

POINTS = {"kind": "percentage_points", "precision": 2}
FRACTION = {"kind": "percentage", "precision": 2}


def margin_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_segment": ["Enterprise", "Mid-Market", "SMB"],
            "profit_margin_pct": [34.272407, 33.814726, -12.3456],
            "profit_margin_fraction": [0.34272407, 0.33814726, -0.123456],
            "total_revenue": [305690.11, 286901.48, 12345.6789],
        }
    )


def test_humanize_identifier_produces_readable_display_only_labels() -> None:
    assert humanize_identifier("profit_margin_pct") == "Profit Margin (%)"
    assert humanize_identifier("total_revenue") == "Total Revenue"
    assert humanize_identifier("customer_segment") == "Customer Segment"
    assert humanize_identifier("orderDate") == "Order Date"
    assert humanize_identifier("revenue_usd") == "Revenue USD"
    # No currency or business meaning is inferred from plain numeric words.
    assert humanize_identifier("total_amount") == "Total Amount"


def test_auto_titles_and_axes_are_readable_without_changing_data_or_spec() -> None:
    df = margin_df()
    original_columns = list(df.columns)
    spec_dict = {
        "chart_type": "bar",
        "x": "customer_segment",
        "y": "profit_margin_pct",
        "aggregation": "none",
        "value_format": POINTS,
    }
    fig, prepared = build_chart(df, ChartSpec.from_dict(spec_dict))

    assert fig.layout.title.text == "Profit Margin (%) by Customer Segment"
    assert fig.layout.xaxis.title.text == "Customer Segment"
    assert fig.layout.yaxis.title.text == "Profit Margin (%)"
    assert "Customer Segment: %{customdata[1]}" not in fig.data[0].hovertemplate
    assert "Profit Margin (%): %{customdata[3]}" in fig.data[0].hovertemplate
    assert list(df.columns) == original_columns
    assert set(prepared.data.columns).issubset(set(original_columns) | {"value"})
    assert "customer_segment" in prepared.data.columns
    assert prepared.applied_spec.x == "customer_segment"
    assert prepared.applied_spec.y == "profit_margin_pct"
    assert spec_dict["x"] == "customer_segment"


@pytest.mark.parametrize(
    "spec_dict",
    [
        {"chart_type": "bar", "x": "customer_segment", "y": "profit_margin_pct", "aggregation": "none"},
        {"chart_type": "line", "x": "customer_segment", "y": "profit_margin_pct", "aggregation": "none"},
        {"chart_type": "histogram", "x": "profit_margin_pct", "bins": 3},
        {"chart_type": "scatter", "x": "total_revenue", "y": "profit_margin_pct"},
        {"chart_type": "box", "x": "customer_segment", "y": "profit_margin_pct"},
        {"chart_type": "donut", "x": "customer_segment", "y": "profit_margin_pct", "aggregation": "sum"},
        {"chart_type": "correlation_heatmap", "columns": ["profit_margin_pct", "total_revenue"]},
    ],
)
def test_explicit_title_is_preserved_verbatim(spec_dict: dict[str, object]) -> None:
    explicit_title = "Custom raw_identifier_title (%)"
    df = (
        margin_df().iloc[:2].copy()
        if spec_dict["chart_type"] == "donut"
        else margin_df()
    )
    fig, _ = build_chart(
        df, ChartSpec.from_dict({**spec_dict, "title": explicit_title})
    )
    assert fig.layout.title.text == explicit_title


def test_percentage_fraction_vs_percentage_points_do_not_double_scale() -> None:
    df = margin_df()
    fraction_bar, _ = build_chart(
        df,
        ChartSpec.from_dict(
            {
                "chart_type": "bar",
                "x": "customer_segment",
                "y": "profit_margin_fraction",
                "aggregation": "none",
                "value_format": FRACTION,
            }
        ),
    )
    points_bar, _ = build_chart(
        df,
        ChartSpec.from_dict(
            {
                "chart_type": "bar",
                "x": "customer_segment",
                "y": "profit_margin_pct",
                "aggregation": "none",
                "value_format": POINTS,
            }
        ),
    )

    assert list(fraction_bar.data[0].text) == ["34.27%", "33.81%", "-12.35%"]
    assert list(points_bar.data[0].text) == ["34.27%", "33.81%", "-12.35%"]
    assert list(fraction_bar.data[0].y) == pytest.approx(
        [0.34272407, 0.33814726, -0.123456]
    )
    assert list(points_bar.data[0].y) == pytest.approx(
        [34.272407, 33.814726, -12.3456]
    )
    assert fraction_bar.layout.yaxis.tickformat == ",.2%"
    assert points_bar.layout.yaxis.tickformat == ",.2f"
    assert points_bar.layout.yaxis.ticksuffix == "%"
    assert "3427.24%" not in list(points_bar.data[0].text)


@pytest.mark.parametrize(
    ("fmt", "values", "expected"),
    [
        (NumericFormat("percentage", 2), [0.342724, -0.123456, 1.234567, None], ["34.27%", "-12.35%", "123.46%", ""]),
        (NumericFormat("percentage_points", 2), [34.2724, -12.3456, 123.4567, None], ["34.27%", "-12.35%", "123.46%", ""]),
    ],
)
def test_percentage_edge_cases_negatives_over_100_and_missing(
    fmt: NumericFormat, values: list[float | None], expected: list[str]
) -> None:
    df = pd.DataFrame({"category": ["a", "b", "c", "d"], "metric": values})
    fig, prepared = build_chart(
        df,
        ChartSpec.from_dict(
            {
                "chart_type": "bar",
                "x": "category",
                "y": "metric",
                "aggregation": "none",
                "sort": "none",
                "value_format": {"kind": fmt.kind, "precision": fmt.precision},
            }
        ),
    )
    assert list(fig.data[0].text) == expected
    assert [row[3] for row in fig.data[0].customdata] == expected
    assert prepared.data["metric"].iloc[0] == pytest.approx(values[0])
    assert pd.isna(prepared.data["metric"].iloc[3])


def test_hover_and_axis_formatting_are_consistent_for_all_percent_charts() -> None:
    df = margin_df()
    line, _ = build_chart(
        df,
        ChartSpec.from_dict(
            {
                "chart_type": "line",
                "x": "customer_segment",
                "y": "profit_margin_pct",
                "aggregation": "none",
                "value_format": POINTS,
            }
        ),
    )
    scatter, _ = build_chart(
        df,
        ChartSpec.from_dict(
            {
                "chart_type": "scatter",
                "x": "total_revenue",
                "y": "profit_margin_pct",
                "x_format": {"kind": "decimal", "precision": 2},
                "y_format": POINTS,
            }
        ),
    )
    box, _ = build_chart(
        df,
        ChartSpec.from_dict(
            {
                "chart_type": "box",
                "x": "customer_segment",
                "y": "profit_margin_pct",
                "y_format": POINTS,
            }
        ),
    )
    donut, _ = build_chart(
        df.iloc[:2],
        ChartSpec.from_dict(
            {
                "chart_type": "donut",
                "x": "customer_segment",
                "y": "profit_margin_pct",
                "aggregation": "sum",
                "value_format": POINTS,
            }
        ),
    )

    assert line.layout.yaxis.tickformat == ",.2f"
    assert line.layout.yaxis.ticksuffix == "%"
    assert [row[2] for row in line.data[0].customdata] == ["34.27%", "33.81%", "-12.35%"]
    assert "Profit Margin (%): %{customdata[2]}" in line.data[0].hovertemplate

    assert scatter.layout.yaxis.tickformat == ",.2f"
    assert scatter.layout.yaxis.ticksuffix == "%"
    assert [row[1] for row in scatter.data[0].customdata] == ["34.27%", "33.81%", "-12.35%"]
    assert "Profit Margin (%): %{customdata[1]}" in scatter.data[0].hovertemplate

    assert box.layout.yaxis.tickformat == ",.2f"
    assert box.layout.yaxis.ticksuffix == "%"
    assert "Profit Margin (%): %{customdata}" in box.data[0].hovertemplate
    assert [item for trace in box.data for item in trace.customdata] == [
        "34.27%",
        "33.81%",
        "-12.35%",
    ]

    assert [row[2] for row in donut.data[0].customdata] == ["34.27%", "33.81%"]
    assert "Total Profit Margin (%): %{customdata[2]}" in donut.data[0].hovertemplate


def test_auto_precision_and_backward_compatible_percentage() -> None:
    assert format_number(0.342724) == "0.34"
    assert format_number(1234.5678) == "1,234.57"
    assert format_number(None) == ""
    assert format_value(34.2724, NumericFormat("percentage_points")) == "34.27%"
    assert format_value(0.342724, NumericFormat("percentage")) == "34.27%"
    assert tick_format(NumericFormat("percentage")) == {
        "tickformat": ",.2%",
        "tickprefix": None,
        "ticksuffix": None,
    }
    assert tick_format(NumericFormat("percentage_points")) == {
        "tickformat": ",.2f",
        "tickprefix": None,
        "ticksuffix": "%",
    }
    assert "percentage_points" in VALUE_FORMATS
    assert format_value(
        34.2724, NumericFormat.from_dict({"kind": "percentage_points"})
    ) == "34.27%"


def test_formatting_does_not_change_raw_values_or_csv_export() -> None:
    df = margin_df()
    fig, prepared = build_chart(
        df,
        ChartSpec.from_dict(
            {
                "chart_type": "bar",
                "x": "customer_segment",
                "y": "profit_margin_pct",
                "aggregation": "none",
                "value_format": POINTS,
            }
        ),
    )
    assert list(fig.data[0].y) == pytest.approx([34.272407, 33.814726, -12.3456])
    display_df = underlying_data_for_display(prepared)
    assert display_df["profit_margin_pct"].tolist() == pytest.approx(
        [34.272407, 33.814726, -12.3456]
    )
    csv_text = export_csv_bytes(display_df).decode("utf-8")
    assert "34.272407" in csv_text
    assert "34.27%" not in csv_text
