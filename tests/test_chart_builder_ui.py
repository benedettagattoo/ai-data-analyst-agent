"""Tests for Phase 4 chart builder helpers and UI integration."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data_loader import get_dataset_metadata, load_csv
from src.ui.chart_builder import (
    available_aggregations,
    build_chart_spec,
    build_filter_spec,
    build_numeric_format,
    build_report_items,
    chart_uses_metric,
    default_numeric_metric,
    export_csv_bytes,
    export_html_bytes,
    get_column_groups,
    spec_signature,
    underlying_data_for_display,
    validate_chart_spec_dict,
)
from src.ui.sample_data import SAMPLE_DATASET_PATH
from src.ui.state import VIZ_DEFAULTS, initialize_state, reset_visualization_state
from src.visualization import build_chart


def _sample_df() -> pd.DataFrame:
    return load_csv(SAMPLE_DATASET_PATH)


def test_column_groups_and_default_metric_avoid_identifier() -> None:
    df = _sample_df()
    groups = get_column_groups(df)
    assert "revenue" in groups.numeric
    assert "category" in groups.categorical
    assert "order_date" not in groups.datetime  # loaded as object; explicit conversion supported in line charts
    # order_id is numeric but should not be picked as default business metric
    assert default_numeric_metric(groups.numeric, df) != "order_id"
    assert default_numeric_metric(groups.numeric, df) == "quantity"


def test_aggregation_compatibility() -> None:
    assert available_aggregations(numeric_metric_available=True)[0] == "sum"
    assert available_aggregations(numeric_metric_available=False) == ["count_rows", "count_non_null", "nunique"]
    assert chart_uses_metric("bar", "sum") is True
    assert chart_uses_metric("bar", "count_rows") is False
    assert chart_uses_metric("box", "mean") is True


def test_build_chart_spec_bar_keeps_relevant_fields_only() -> None:
    spec = build_chart_spec(
        {
            "chart_type": "bar",
            "title": " Revenue by Category ",
            "x": "category",
            "y": "revenue",
            "aggregation": "sum",
            "sort": "y_desc",
            "top_n": 5,
            "filters": [{"kind": "category_include", "column": "category", "values": ["A"]}],
            "bins": 20,  # irrelevant
            "value_format": {"kind": "currency", "currency_symbol": "EUR ", "precision": 2},
            "include_missing_groups": False,
        }
    )
    assert spec["chart_type"] == "bar"
    assert spec["title"] == "Revenue by Category"
    assert spec["top_n"] == 5
    assert "bins" not in spec
    assert spec["value_format"]["currency_symbol"] == "EUR "
    assert spec["include_missing_groups"] is False


def test_build_filter_spec_supports_all_kinds_and_ignores_incomplete() -> None:
    assert build_filter_spec(kind="category_include", column="c", values=["a"]) == {
        "kind": "category_include",
        "column": "c",
        "values": ["a"],
    }
    assert build_filter_spec(kind="category_exclude", column="c", values=["a"])["kind"] == "category_exclude"
    assert build_filter_spec(kind="number_range", column="n", min_value=1, max_value=2) == {
        "kind": "number_range",
        "column": "n",
        "min_value": 1,
        "max_value": 2,
    }
    assert build_filter_spec(kind="date_range", column="d", min_value="2024-01-01")["kind"] == "date_range"
    assert build_filter_spec(kind="missing", column="c", missing_mode="only_missing") == {
        "kind": "missing",
        "column": "c",
        "missing_mode": "only_missing",
    }
    # incomplete filters are ignored safely
    assert build_filter_spec(kind="category_include", column="c", values=[]) is None
    assert build_filter_spec(kind="number_range", column="n") is None


def test_numeric_format_builder() -> None:
    assert build_numeric_format(kind="auto", precision=None, currency_symbol="EUR") is None
    assert build_numeric_format(kind="percentage", precision=1, currency_symbol="") == {
        "kind": "percentage",
        "precision": 1,
    }
    assert build_numeric_format(kind="currency", precision=2, currency_symbol="EUR ")["currency_symbol"] == "EUR "


def test_validate_chart_spec_dict_uses_engine_rules() -> None:
    df = _sample_df()
    ok = validate_chart_spec_dict(
        {"chart_type": "bar", "x": "category", "y": "revenue", "aggregation": "sum"},
        df,
    )
    assert ok.ok

    bad = validate_chart_spec_dict(
        {"chart_type": "scatter", "x": "category", "y": "revenue"},
        df,
    )
    assert not bad.ok
    assert any("numeric" in issue.message.lower() for issue in bad.errors)


def test_chart_generation_all_types_with_sample_dataset() -> None:
    df = _sample_df()
    specs = [
        {"chart_type": "bar", "x": "category", "y": "revenue", "aggregation": "sum"},
        {"chart_type": "line", "x": "order_date", "y": "revenue", "aggregation": "sum", "convert_dates": True, "date_column": "order_date", "date_invalid_policy": "coerce_drop", "time_grain": "month"},
        {"chart_type": "histogram", "x": "profit", "bins": 20},
        {"chart_type": "scatter", "x": "discount", "y": "profit"},
        {"chart_type": "box", "x": "category", "y": "profit"},
        {"chart_type": "correlation_heatmap", "columns": ["quantity", "unit_price", "discount", "revenue", "profit"]},
        {"chart_type": "donut", "x": "country", "y": "revenue", "aggregation": "sum", "top_n": 5},
    ]
    for spec in specs:
        fig, prepared = build_chart(df, spec)
        assert len(fig.data) > 0
        assert not prepared.data.empty
        assert prepared.applied_spec.chart_type == spec["chart_type"]


def test_underlying_data_histogram_and_exports() -> None:
    df = _sample_df()
    fig, prepared = build_chart(df, {"chart_type": "histogram", "x": "profit", "bins": 10})
    bins = underlying_data_for_display(prepared)
    assert list(bins.columns) == ["bin_start", "bin_end", "frequency", "bin_label"]
    assert bins["frequency"].sum() > 0

    csv_bytes = export_csv_bytes(bins)
    html_bytes = export_html_bytes(fig, title="Histogram")
    assert b"bin_start" in csv_bytes
    assert b"plotly" in html_bytes.lower()


def test_report_items_hide_empty_noise_but_keep_duplicates() -> None:
    df = _sample_df()
    _, prepared = build_chart(df, {"chart_type": "bar", "x": "category", "y": "revenue", "aggregation": "sum"}, dataset_metadata={"duplicate_rows": 25})
    items = dict(build_report_items(prepared.report))
    assert "Input rows" in items
    assert "Dataset duplicate rows" in items
    assert "Invalid/missing dates dropped" not in items
    assert "Categories excluded (Top N)" not in items


def test_spec_signature_changes_when_config_changes() -> None:
    a = {"chart_type": "bar", "x": "category", "aggregation": "count_rows"}
    b = {"chart_type": "bar", "x": "region", "aggregation": "count_rows"}
    assert spec_signature(a) != spec_signature(b)

def test_build_chart_spec_all_types_smoke() -> None:
    configs = [
        {"chart_type": "bar", "x": "category", "y": "revenue", "aggregation": "sum", "sort": "y_desc", "top_n": 3},
        {"chart_type": "line", "x": "order_date", "y": "revenue", "aggregation": "sum", "convert_dates": True, "date_column": "order_date", "date_invalid_policy": "coerce_drop", "time_grain": "month"},
        {"chart_type": "histogram", "x": "profit", "bins": 15},
        {"chart_type": "scatter", "x": "discount", "y": "profit", "color": "category"},
        {"chart_type": "box", "x": "category", "y": "profit"},
        {"chart_type": "correlation_heatmap", "columns": ["quantity", "revenue", "profit"], "corr_method": "pearson"},
        {"chart_type": "donut", "x": "region", "y": "revenue", "aggregation": "sum", "top_n": 4},
    ]
    for cfg in configs:
        spec = build_chart_spec(cfg)
        assert spec["chart_type"] == cfg["chart_type"]
        # ensure no unexpected keys leak for known cases
        assert "bins" not in spec or cfg["chart_type"] == "histogram"


def test_dataset_replacement_clears_stale_chart_state() -> None:
    import streamlit as st
    from src.ui.state import clear_dataset_state, set_active_dataset
    from src.data_loader import get_descriptive_statistics

    st.session_state.clear()
    initialize_state()
    df = _sample_df()
    metadata = get_dataset_metadata(df, source_name=SAMPLE_DATASET_PATH.name)
    stats = get_descriptive_statistics(df)

    from src.ui.state import DatasetPayload

    payload = DatasetPayload(
        dataframe=df,
        name="a.csv",
        source="Uploaded file",
        separator=",",
        metadata=metadata,
        statistics=stats,
    )
    set_active_dataset(payload)
    st.session_state["viz_last_figure"] = "stale"
    st.session_state["viz_last_spec"] = {"chart_type": "bar"}
    st.session_state["viz_spec_signature"] = "sig"
    st.session_state["viz_filters"] = [{"id": 1, "kind": "missing"}]

    # Replace dataset
    payload2 = DatasetPayload(
        dataframe=df.copy(),
        name="b.csv",
        source="Uploaded file",
        separator=",",
        metadata=metadata,
        statistics=stats,
    )
    set_active_dataset(payload2)
    assert st.session_state["viz_last_figure"] is None
    assert st.session_state["viz_last_spec"] is None
    assert st.session_state["viz_spec_signature"] is None
    assert st.session_state["viz_filters"] == []
    assert st.session_state["dataset_name"] == "b.csv"

    # Clearing dataset also resets
    st.session_state["viz_last_figure"] = "stale"
    clear_dataset_state()
    assert st.session_state["viz_last_figure"] is None
    assert st.session_state["dataset_df"] is None


def test_visualization_state_initialized() -> None:
    import streamlit as st

    st.session_state.clear()
    initialize_state()
    for key in VIZ_DEFAULTS:
        assert key in st.session_state



def test_reset_visualization_state_clears_stale_chart(monkeypatch: pytest.MonkeyPatch) -> None:
    import streamlit as st

    st.session_state.clear()
    initialize_state()
    st.session_state["viz_last_figure"] = object()
    st.session_state["viz_last_spec"] = {"chart_type": "bar"}
    st.session_state["viz_filters"] = [{"id": 1, "kind": "category_include"}]
    st.session_state["viz_widget_nonce"] = 7

    reset_visualization_state()

    assert st.session_state["viz_last_figure"] is None
    assert st.session_state["viz_last_spec"] is None
    assert st.session_state["viz_filters"] == []
    assert st.session_state["viz_widget_nonce"] == 8
    for key, value in VIZ_DEFAULTS.items():
        if key == "viz_widget_nonce":
            continue
        assert st.session_state[key] == value


def test_app_visualizations_page_smoke_renders_chart() -> None:
    df = _sample_df()
    metadata = get_dataset_metadata(df, source_name=SAMPLE_DATASET_PATH.name)

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.session_state["current_page"] = "Visualizations"
    app.session_state["dataset_df"] = df
    app.session_state["dataset_name"] = SAMPLE_DATASET_PATH.name
    app.session_state["dataset_source"] = "Sample dataset"
    app.session_state["metadata"] = metadata
    app.session_state["statistics"] = {}
    app.session_state["active_separator_label"] = "Comma (,)"
    app.run()

    # page renders without exception
    assert not app.exception
    # header present
    titles = [getattr(t, "value", "") for t in app.title]
    captions = [getattr(c, "value", "") for c in app.caption]
    assert "Visualizations" in titles
    assert any("Explore relationships" in c for c in captions)
    assert any(getattr(b, "label", "") == "Generate Chart" for b in app.button)

    # configure and generate a chart through the engine directly as a stateful smoke:
    # (AppTest key handling is fragile for dynamic nonce keys; this verifies page + engine integration path)
    fig, prepared = build_chart(df, {"chart_type": "bar", "x": "category", "y": "revenue", "aggregation": "sum"})
    app.session_state["viz_last_figure"] = fig
    app.session_state["viz_last_prepared"] = prepared
    app.session_state["viz_last_spec"] = prepared.applied_spec.to_dict()
    app.run()
    assert not app.exception
