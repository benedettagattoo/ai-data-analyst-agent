"""Interactive chart builder page for the original dataset or SQL results."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
from pandas.api.types import is_datetime64_any_dtype

from src.ui.chart_builder import (
    AGGREGATION_LABELS,
    CHART_TYPE_DESCRIPTIONS,
    CHART_TYPE_LABELS,
    CHART_TYPE_OPTIONS,
    DATE_POLICY_LABELS,
    FILTER_KIND_LABELS,
    NUMERIC_FORMAT_LABELS,
    SORT_LABELS,
    TIME_GRAIN_LABELS,
    available_aggregations,
    build_chart_spec,
    build_filter_spec,
    build_numeric_format,
    build_report_items,
    chart_uses_metric,
    default_category_column,
    default_datetime_column,
    default_numeric_metric,
    export_csv_bytes,
    export_html_bytes,
    filter_columns_for_kind,
    get_column_groups,
    spec_signature,
    underlying_data_for_display,
    validate_chart_spec_dict,
)
from src.ui.components import format_integer
from src.ui.layout import render_page_header
from src.ui.state import has_dataset
from src.ui.theme import escape_text
from src.ui.viz_sources import (
    ORIGINAL_SOURCE,
    SQL_SOURCE,
    SQL_SOURCE_UNAVAILABLE_CAPTION,
    active_viz_source,
    available_viz_sources,
    select_viz_source_from_widget,
    source_info,
    sync_viz_sources,
    viz_get,
    viz_set,
)
from src.visualization import TRUNCATED_SOURCE_WARNING, build_chart

NONE_LABEL = "(None)"
ALL_COLUMNS_LABEL = "(All numeric columns)"


def _nonce() -> int:
    return int(viz_get("widget_nonce", 0))


def _key(name: str) -> str:
    source_code = "sql" if active_viz_source() == SQL_SOURCE else "original"
    return f"viz_{source_code}_{_nonce()}_{name}"


def _go_overview() -> None:
    st.session_state["current_page"] = "Overview"


def _clear_source_notice() -> None:
    select_viz_source_from_widget()


def _reset_builder_config() -> None:
    """Reset configuration widgets for the active source but keep its last chart."""
    viz_set("filters", [])
    viz_set("filter_id", 0)
    viz_set("widget_nonce", _nonce() + 1)
    st.session_state["viz_pending_reset"] = False
    viz_set("last_error", None)


def _new_filter() -> dict[str, Any]:
    next_id = int(viz_get("filter_id", 0)) + 1
    viz_set("filter_id", next_id)
    return {"id": next_id, "kind": "category_include"}


def _ensure_filter_state() -> None:
    filters = viz_get("filters")
    if not isinstance(filters, list):
        viz_set("filters", [])


def _add_filter() -> None:
    _ensure_filter_state()
    viz_get("filters").append(_new_filter())


def _clear_filters() -> None:
    viz_set("filters", [])
    viz_set("filter_id", 0)


def _option_select(
    label: str,
    options: list[str],
    *,
    key: str,
    default: str | None = None,
    help_text: str | None = None,
    format_func=None,
) -> str | None:
    if not options:
        st.caption(f"{label}: no compatible columns available.")
        return None
    index = options.index(default) if default in options else 0
    kwargs: dict[str, Any] = {"options": options, "index": index, "key": key}
    if help_text:
        kwargs["help"] = help_text
    if format_func is not None:
        kwargs["format_func"] = format_func
    return st.selectbox(label, **kwargs)


def _optional_select(
    label: str,
    options: list[str],
    *,
    key: str,
    default: str | None = None,
    help_text: str | None = None,
) -> str | None:
    values = [NONE_LABEL] + options
    default_value = default if default in options else NONE_LABEL
    selection = st.selectbox(
        label,
        options=values,
        index=values.index(default_value),
        key=key,
        help=help_text,
    )
    return None if selection == NONE_LABEL else str(selection)


def _render_format_controls(*, label: str, key_prefix: str, default_kind: str = "auto") -> dict[str, Any] | None:
    kind = st.selectbox(
        f"{label} format",
        options=list(NUMERIC_FORMAT_LABELS.keys()),
        format_func=lambda value: NUMERIC_FORMAT_LABELS[value],
        index=list(NUMERIC_FORMAT_LABELS.keys()).index(default_kind),
        key=_key(f"{key_prefix}_format_kind"),
        help=(
            "Formatting affects display only. 'Percentage' treats 0.10 as 10.00%; "
            "'Percentage points' formats already-scaled 34.27 as 34.27%. "
            "Values are never multiplied before analysis."
        ),
    )
    if kind == "auto":
        return None

    default_precision = {
        "integer": 0,
        "decimal": 2,
        "percentage": 2,
        "percentage_points": 2,
        "currency": 2,
    }[kind]
    precision = st.number_input(
        f"{label} decimal precision",
        min_value=0,
        max_value=6,
        value=default_precision,
        step=1,
        key=_key(f"{key_prefix}_precision"),
    )
    symbol = ""
    if kind == "currency":
        symbol = st.text_input(
            "Currency symbol",
            value="EUR ",
            key=_key(f"{key_prefix}_currency_symbol"),
            help="Use an explicit symbol or code (for example EUR, $, USD). It is never inferred from column names.",
        )
    return build_numeric_format(kind=kind, precision=int(precision), currency_symbol=symbol)


def _category_values(series: pd.Series) -> list[Any]:
    values = series.dropna().unique().tolist()
    # Keep stable order but cap widget size for very large columns.
    return values[:500]


def _render_filters(
    df: pd.DataFrame, metadata: dict[str, Any] | None
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """Render filter widgets and return (filter specs, convert_dates, date_policy)."""
    _ensure_filter_state()
    filters = viz_get("filters", [])
    groups = get_column_groups(df, metadata)
    filter_specs: list[dict[str, Any]] = []
    convert_dates = False
    date_policy = "coerce_drop"

    with st.expander("Filters", expanded=bool(filters)):
        st.caption(
            "Filters are combined with AND logic and applied before aggregation. Duplicate rows are never removed automatically."
        )
        control_cols = st.columns([1, 1, 6])
        with control_cols[0]:
            if st.button("Add filter", key=_key("add_filter")):
                _add_filter()
                st.rerun()
        with control_cols[1]:
            if st.button(
                "Clear filters",
                key=_key("clear_filters"),
                disabled=not filters,
            ):
                _clear_filters()
                st.rerun()

        remaining: list[dict[str, Any]] = []
        for index, item in enumerate(filters):
            fid = item.get("id", index)
            kind = item.get("kind", "category_include")
            st.markdown(f"**Filter {index + 1}**")
            cols = st.columns([1.2, 1.2, 2.2, 0.5])
            with cols[0]:
                kind = st.selectbox(
                    "Type",
                    options=list(FILTER_KIND_LABELS.keys()),
                    format_func=lambda value: FILTER_KIND_LABELS[value],
                    index=list(FILTER_KIND_LABELS.keys()).index(kind)
                    if kind in FILTER_KIND_LABELS
                    else 0,
                    key=_key(f"filter_{fid}_kind"),
                )
            compatible = filter_columns_for_kind(kind, groups)
            with cols[1]:
                column = _option_select(
                    "Column",
                    compatible,
                    key=_key(f"filter_{fid}_column"),
                    default=compatible[0] if compatible else None,
                )
            remove = False
            with cols[2]:
                spec: dict[str, Any] | None = None
                if column is None:
                    st.caption("No compatible column for this filter type.")
                elif kind in {"category_include", "category_exclude"}:
                    options = _category_values(df[column])
                    values = st.multiselect(
                        "Values",
                        options=options,
                        key=_key(f"filter_{fid}_values"),
                        help="Select one or more values. Missing values are excluded by category filters unless handled with a Missing values filter.",
                    )
                    spec = build_filter_spec(kind=kind, column=column, values=values)
                elif kind == "number_range":
                    series = pd.to_numeric(df[column], errors="coerce")
                    col_min = float(series.min()) if series.notna().any() else 0.0
                    col_max = float(series.max()) if series.notna().any() else 1.0
                    min_value = st.number_input("Min", value=col_min, key=_key(f"filter_{fid}_min"))
                    max_value = st.number_input("Max", value=col_max, key=_key(f"filter_{fid}_max"))
                    include_missing = st.checkbox(
                        "Include missing values", value=False, key=_key(f"filter_{fid}_missing")
                    )
                    spec = build_filter_spec(
                        kind=kind,
                        column=column,
                        min_value=float(min_value),
                        max_value=float(max_value),
                        include_missing=include_missing,
                    )
                elif kind == "date_range":
                    is_dt = is_datetime64_any_dtype(df[column])
                    if not is_dt:
                        convert_dates = True
                        st.caption(
                            "This column is not datetime-typed. The chart will use explicit date conversion for this selected column only."
                        )
                    c1, c2 = st.columns(2)
                    with c1:
                        min_date = st.date_input("Start date", value=None, key=_key(f"filter_{fid}_start"))
                    with c2:
                        max_date = st.date_input("End date", value=None, key=_key(f"filter_{fid}_end"))
                    include_missing = st.checkbox(
                        "Include missing values", value=False, key=_key(f"filter_{fid}_date_missing")
                    )
                    spec = build_filter_spec(
                        kind=kind,
                        column=column,
                        min_value=min_date.isoformat() if min_date else None,
                        max_value=max_date.isoformat() if max_date else None,
                        include_missing=include_missing,
                    )
                elif kind == "missing":
                    mode = st.selectbox(
                        "Mode",
                        options=["only_missing", "only_non_missing"],
                        format_func=lambda v: "Only missing" if v == "only_missing" else "Only non-missing",
                        key=_key(f"filter_{fid}_missing_mode"),
                    )
                    spec = build_filter_spec(kind=kind, column=column, missing_mode=mode)

            with cols[3]:
                remove = st.button("✕", key=_key(f"filter_{fid}_remove"), help="Remove filter")

            if not remove:
                remaining.append({"id": fid, "kind": kind})
                if spec is not None:
                    filter_specs.append(spec)
            st.divider()

        viz_set("filters", remaining)

        if convert_dates:
            date_policy = st.selectbox(
                "Invalid date handling",
                options=list(DATE_POLICY_LABELS.keys()),
                format_func=lambda value: DATE_POLICY_LABELS[value],
                key=_key("date_invalid_policy"),
                help="Only the explicitly selected date column is converted.",
            )

    return filter_specs, convert_dates, date_policy


def _build_config_ui(
    df: pd.DataFrame,
    metadata: dict[str, Any] | None,
    *,
    is_sql_source: bool,
) -> dict[str, Any]:
    groups = get_column_groups(df, metadata)
    chart_type_labels = [label for _, label in CHART_TYPE_OPTIONS]
    label_to_value = {label: value for value, label in CHART_TYPE_OPTIONS}
    current_type = viz_get("chart_type", "bar")
    current_label = CHART_TYPE_LABELS.get(current_type, "Bar Chart")
    selected_label = st.selectbox(
        "Chart type",
        options=chart_type_labels,
        index=chart_type_labels.index(current_label) if current_label in chart_type_labels else 0,
        key=_key("chart_type"),
    )
    chart_type = label_to_value[selected_label]
    viz_set("chart_type", chart_type)
    st.caption(CHART_TYPE_DESCRIPTIONS[chart_type])

    title = st.text_input(
        "Chart title (optional)",
        key=_key("title"),
        placeholder="Leave blank to use a smart default",
    )

    config: dict[str, Any] = {
        "chart_type": chart_type,
        "title": title,
        "include_missing_groups": st.checkbox(
            "Include missing grouping values",
            value=True,
            key=_key("include_missing_groups"),
            help="When enabled, missing category/group labels are shown as an explicit '(missing)' group where supported.",
        ),
    }

    numeric_default = default_numeric_metric(groups.numeric, df)
    category_default = default_category_column(groups.categorical)
    datetime_default = default_datetime_column(groups.datetime)
    # Already-aggregated SQL results must be plotted as-is by default; never
    # silently sum or average their metrics.
    raw_default = is_sql_source
    sort_default = "none" if is_sql_source else None

    if chart_type == "bar":
        config["x"] = _option_select("X-axis (category)", groups.categorical or groups.all, key=_key("bar_x"), default=category_default)
        aggs = available_aggregations(
            numeric_metric_available=bool(groups.numeric),
            include_none=raw_default,
        )
        default_agg = "none" if raw_default and "none" in aggs else (
            "sum" if "sum" in aggs and numeric_default else aggs[0]
        )
        config["aggregation"] = _option_select(
            "Aggregation",
            aggs,
            key=_key("bar_agg"),
            default=default_agg,
            format_func=lambda v: AGGREGATION_LABELS.get(v, v),
        )
        if chart_uses_metric("bar", config["aggregation"]):
            config["y"] = _option_select("Y-axis (numeric metric)", groups.numeric, key=_key("bar_y"), default=numeric_default, help_text="Identifier-like columns are avoided as defaults when possible.")
        else:
            st.caption("Count rows does not require a numeric Y-axis.")
        config["color"] = _optional_select("Color/group (optional)", [c for c in groups.categorical if c != config.get("x")], key=_key("bar_color"))
        config["sort"] = _option_select("Sorting", list(SORT_LABELS.keys()), key=_key("bar_sort"), default=sort_default or "y_desc", format_func=lambda v: SORT_LABELS[v])
        if config["aggregation"] == "none":
            config["top_n"] = None
            st.caption("Top N is available with an aggregation; raw values keep the source row order unless sorting is selected.")
        else:
            top_n = st.number_input("Top N categories (optional)", min_value=0, max_value=500, value=0, step=1, key=_key("bar_top_n"), help="0 means show all categories. Top N is applied before aggregation.")
            config["top_n"] = int(top_n) or None
        config["value_format"] = _render_format_controls(label="Value", key_prefix="bar_value")

    elif chart_type == "line":
        x_options = groups.datetime + [c for c in groups.all if c not in groups.datetime]
        config["x"] = _option_select("X-axis", x_options or groups.all, key=_key("line_x"), default=datetime_default or category_default)
        aggs = available_aggregations(
            numeric_metric_available=bool(groups.numeric),
            include_none=raw_default,
        )
        default_agg = "none" if raw_default and "none" in aggs else (
            "sum" if numeric_default else "count_rows"
        )
        config["aggregation"] = _option_select("Aggregation", aggs, key=_key("line_agg"), default=default_agg, format_func=lambda v: AGGREGATION_LABELS.get(v, v))
        if chart_uses_metric("line", config["aggregation"]):
            config["y"] = _option_select("Y-axis (numeric metric)", groups.numeric, key=_key("line_y"), default=numeric_default)
        else:
            st.caption("Count rows does not require a numeric Y-axis.")
        config["color"] = _optional_select("Color/group (optional)", [c for c in groups.categorical if c != config.get("x")], key=_key("line_color"))
        config["sort"] = _option_select("Sorting", list(SORT_LABELS.keys()), key=_key("line_sort"), default=sort_default or "x_asc", format_func=lambda v: SORT_LABELS[v])
        config["value_format"] = _render_format_controls(label="Value", key_prefix="line_value")
        st.markdown("**Date handling**")
        config["convert_dates"] = st.checkbox(
            "Convert X-axis to datetime (explicit)",
            value=bool(config.get("x") and config["x"] in groups.datetime),
            key=_key("line_convert_dates"),
            help="Only the selected date column is converted. The source DataFrame is never mutated.",
        )
        if config["convert_dates"]:
            config["date_column"] = config.get("x")
            config["date_invalid_policy"] = _option_select(
                "Invalid date handling",
                list(DATE_POLICY_LABELS.keys()),
                key=_key("line_date_policy"),
                default="coerce_drop",
                format_func=lambda v: DATE_POLICY_LABELS[v],
            )
            if config["aggregation"] == "none":
                config["time_grain"] = None
                st.caption("Time aggregation frequency requires an aggregation and is disabled for raw values.")
            else:
                grain_options = [NONE_LABEL] + list(TIME_GRAIN_LABELS.keys())
                grain_sel = st.selectbox(
                    "Time aggregation frequency (optional)",
                    options=grain_options,
                    index=0,
                    key=_key("line_time_grain"),
                    format_func=lambda v: "(None)" if v == NONE_LABEL else TIME_GRAIN_LABELS[v],
                    help="Groups dates by period and aggregates the selected metric.",
                )
                config["time_grain"] = None if grain_sel == NONE_LABEL else grain_sel

    elif chart_type == "histogram":
        config["x"] = _option_select("Numeric column", groups.numeric, key=_key("hist_x"), default=numeric_default)
        bins = st.slider("Number of bins", min_value=5, max_value=100, value=20, step=1, key=_key("hist_bins"))
        config["bins"] = int(bins)
        config["color"] = _optional_select("Color/group (optional)", groups.categorical, key=_key("hist_color"))
        config["x_format"] = _render_format_controls(label="X value", key_prefix="hist_x")

    elif chart_type == "scatter":
        config["x"] = _option_select("X-axis (numeric)", groups.numeric, key=_key("scatter_x"), default=numeric_default)
        y_default = groups.numeric[1] if len(groups.numeric) > 1 else numeric_default
        if y_default == config.get("x") and len(groups.numeric) > 1:
            y_default = next((c for c in groups.numeric if c != config.get("x")), y_default)
        config["y"] = _option_select("Y-axis (numeric)", groups.numeric, key=_key("scatter_y"), default=y_default)
        config["color"] = _optional_select("Color/group (optional)", groups.categorical, key=_key("scatter_color"))
        config["x_format"] = _render_format_controls(label="X value", key_prefix="scatter_x")
        config["y_format"] = _render_format_controls(label="Y value", key_prefix="scatter_y")

    elif chart_type == "box":
        config["y"] = _option_select("Numeric value (Y)", groups.numeric, key=_key("box_y"), default=numeric_default)
        config["x"] = _optional_select("Category (X, optional)", groups.categorical, key=_key("box_x"), default=category_default)
        config["color"] = _optional_select("Color/group (optional)", groups.categorical, key=_key("box_color"))
        config["y_format"] = _render_format_controls(label="Y value", key_prefix="box_y")

    elif chart_type == "correlation_heatmap":
        default_cols = groups.numeric[: min(6, len(groups.numeric))]
        selected = st.multiselect(
            "Numeric columns",
            options=groups.numeric,
            default=default_cols,
            key=_key("heatmap_columns"),
            help="Select two or more numeric columns. Pearson correlation is used.",
        )
        if not selected and len(groups.numeric) >= 2:
            st.caption("Select at least two numeric columns.")
        config["columns"] = selected
        config["corr_method"] = "pearson"
        st.caption("Correlation method: Pearson (the only supported method in this version).")

    elif chart_type == "donut":
        config["x"] = _option_select("Category", groups.categorical or groups.all, key=_key("donut_x"), default=category_default)
        aggs = available_aggregations(
            numeric_metric_available=bool(groups.numeric),
            include_none=raw_default,
        )
        default_agg = "none" if raw_default and "none" in aggs else (
            "sum" if numeric_default else "count_rows"
        )
        config["aggregation"] = _option_select("Aggregation", aggs, key=_key("donut_agg"), default=default_agg, format_func=lambda v: AGGREGATION_LABELS.get(v, v))
        if chart_uses_metric("donut", config["aggregation"]):
            config["y"] = _option_select("Value column", groups.numeric, key=_key("donut_y"), default=numeric_default)
        config["sort"] = _option_select("Sorting", list(SORT_LABELS.keys()), key=_key("donut_sort"), default=sort_default or "y_desc", format_func=lambda v: SORT_LABELS[v])
        if config["aggregation"] == "none":
            config["top_n"] = None
            st.caption("Top N is available with an aggregation; raw values keep the source row order unless sorting is selected.")
        else:
            top_n = st.number_input("Top N slices (optional)", min_value=0, max_value=50, value=0, step=1, key=_key("donut_top_n"), help="0 means show all slices.")
            config["top_n"] = int(top_n) or None
        config["value_format"] = _render_format_controls(label="Value", key_prefix="donut_value")

    return config


def _render_preview(
    config: dict[str, Any],
    df: pd.DataFrame,
    metadata: dict[str, Any] | None,
    source_name: str,
) -> None:
    spec = build_chart_spec(config)
    validation = validate_chart_spec_dict(spec, df)
    signature = spec_signature(spec)
    previous_signature = viz_get("spec_signature")
    has_chart = viz_get("last_figure") is not None
    is_stale = has_chart and previous_signature is not None and previous_signature != signature

    header_cols = st.columns([4, 1.2, 1.2])
    with header_cols[0]:
        st.markdown("#### Chart preview")
        if has_chart and is_stale:
            st.warning("Configuration changed. Click **Generate Chart** to update the preview.")
        elif has_chart:
            st.caption("Showing the last generated chart.")
        else:
            st.caption("Configure the chart on the left, then generate a preview.")

    generate = header_cols[1].button("Generate Chart", type="primary", width="stretch", key=_key("generate"))
    reset = header_cols[2].button("Reset config", width="stretch", key=_key("reset_config"))

    if reset:
        _reset_builder_config()
        st.rerun()

    if generate:
        if not validation.ok:
            messages = "; ".join(issue.message for issue in validation.errors)
            viz_set("last_error", messages)
            viz_set("last_empty", False)
        else:
            try:
                figure, prepared = build_chart(df, spec, dataset_metadata=metadata)
                viz_set("last_figure", figure)
                viz_set("last_prepared", prepared)
                viz_set("last_spec", prepared.applied_spec.to_dict())
                viz_set("spec_signature", spec_signature(prepared.applied_spec.to_dict()))
                viz_set("last_error", None)
                viz_set("last_empty", False)
            except ValueError as error:
                message = str(error)
                if "empty" in message.lower() or "nothing to" in message.lower():
                    viz_set("last_figure", None)
                    viz_set("last_prepared", None)
                    viz_set("last_spec", spec)
                    viz_set("spec_signature", signature)
                    viz_set("last_error", message)
                    viz_set("last_empty", True)
                else:
                    viz_set("last_error", message)
                    viz_set("last_empty", False)
            except Exception as error:  # noqa: BLE001 - UI should stay friendly.
                viz_set("last_error", f"Unable to generate chart: {error}")
                viz_set("last_empty", False)

    if not validation.ok:
        with st.container(border=True):
            st.error(f"The current configuration is not valid for {source_name}.")
            for issue in validation.errors:
                st.write(f"- {issue.message}")

    error = viz_get("last_error")
    if error and not viz_get("last_empty"):
        st.error(error)

    figure = viz_get("last_figure")
    if figure is None:
        with st.container(border=True):
            if viz_get("last_empty"):
                st.info("No chart data available for the current configuration.")
                st.caption(error or "Try adjusting filters, columns, or aggregation settings.")
            else:
                st.markdown("### No chart yet")
                st.write(
                    "Choose a chart type, configure its fields, and click **Generate Chart**. "
                    "The preview will stay here while you move between dashboard pages."
                )
        return

    st.plotly_chart(
        figure,
        use_container_width=True,
        config={
            "displaylogo": False,
            "responsive": True,
            "toImageButtonOptions": {"format": "png", "filename": "chart"},
        },
    )


def _render_outputs(source_name: str) -> None:
    prepared = viz_get("last_prepared")
    figure = viz_get("last_figure")
    spec_dict = viz_get("last_spec")
    if prepared is None or figure is None or spec_dict is None:
        return

    display_df = underlying_data_for_display(prepared)
    st.markdown("#### Chart details")
    data_tab, report_tab, spec_tab, export_tab = st.tabs(
        ["Underlying data", "Analysis report", "Chart specification", "Export"]
    )

    with data_tab:
        st.caption(f"Showing the actual processed data used by the chart ({len(display_df):,} rows × {len(display_df.columns):,} columns).")
        st.dataframe(display_df, width="stretch", hide_index=True)

    with report_tab:
        report = prepared.report
        st.markdown(f"**Source:** {escape_text(source_name)}")
        if report.source_truncated:
            st.markdown("**Source truncation:** Yes")
        for label, value in build_report_items(report):
            st.markdown(f"**{label}:** {value}")
        if report.warnings:
            st.markdown("**Warnings**")
            for warning in report.warnings:
                st.warning(warning)
        else:
            st.caption("No preparation warnings.")

    with spec_tab:
        st.caption(
            "This is the exact ChartSpec applied by the engine. The same JSON structure can be passed to the visualization API by future AI/tooling features without changing the rendering logic."
        )
        st.json(spec_dict)

    with export_tab:
        csv_bytes = export_csv_bytes(display_df)
        html_bytes = export_html_bytes(figure, title=str(spec_dict.get("title") or "chart"))
        file_base = str(spec_dict.get("chart_type") or "chart")
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "Download processed data (CSV)",
                data=csv_bytes,
                file_name=f"{file_base}_data.csv",
                mime="text/csv",
                width="stretch",
                key=_key("download_csv"),
            )
        with c2:
            st.download_button(
                "Download chart (HTML)",
                data=html_bytes,
                file_name=f"{file_base}.html",
                mime="text/html",
                width="stretch",
                key=_key("download_html"),
            )
        st.caption("The HTML export is standalone (includes Plotly JS) and matches the currently displayed chart. PNG download is also available from the chart toolbar.")


def _render_source_selector(info: dict[str, Any]) -> str:
    """Render the data source selector and source identity at the top of the page."""
    sources = available_viz_sources()
    # Keep the widget key separate from the persisted viz_source state so
    # Streamlit widget cleanup on navigation never resets the active source.
    widget_key = "viz_source_select"
    st.session_state[widget_key] = info["source"] if info["source"] in sources else sources[0]
    with st.container(border=True):
        st.markdown("#### Data source")
        source = st.selectbox(
            "Data source",
            options=sources,
            key=widget_key,
            on_change=_clear_source_notice,
            help="Choose whether to chart the original dataset or the last successful SQL query result.",
        )
        notice = st.session_state.get("viz_source_notice")
        if notice:
            st.info(notice)
        if SQL_SOURCE not in sources:
            st.caption(SQL_SOURCE_UNAVAILABLE_CAPTION)

        name = escape_text(str(info["name"]))
        rows = format_integer(int(info["rows"]))
        cols = format_integer(int(info["columns"]))
        st.markdown(
            '<div class="ada-identity">'
            f"<strong>{name}</strong>"
            '<span class="ada-dot">•</span>'
            f"<span>{rows} rows</span>"
            '<span class="ada-dot">•</span>'
            f"<span>{cols} columns</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        if info["source"] == SQL_SOURCE:
            if info["truncated"]:
                st.warning(TRUNCATED_SOURCE_WARNING)
            with st.expander("View source SQL", expanded=False):
                st.code(info["sql"] if info["sql"].strip() else "(empty query)", language="sql")
    return str(source)


def render() -> None:
    """Render the interactive chart builder page."""
    render_page_header(
        "Visualizations",
        "Explore relationships, discover patterns and build interactive charts from your data.",
    )
    sync_viz_sources()

    if not has_dataset():
        with st.container(border=True):
            st.markdown("### No dataset loaded")
            st.write("Load a dataset from the Overview page to start building charts.")
            st.button("Go to Overview", on_click=_go_overview, type="primary")
        return

    info = source_info()
    is_sql_source = info["source"] == SQL_SOURCE
    df = st.session_state["sql_result"].dataframe if is_sql_source else st.session_state["dataset_df"]
    metadata = info["metadata"]
    if df is None or metadata is None:
        st.error("The active chart source is unavailable. Please reload it from Overview or SQL Workspace.")
        return

    # Keep a session-level pending reset flag for future dataset switches.
    if st.session_state.get("viz_pending_reset"):
        st.session_state["viz_pending_reset"] = False

    _render_source_selector(info)

    left, right = st.columns([0.32, 0.68], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("#### Chart configuration")
            st.caption("Changes do not regenerate the chart automatically. Use Generate Chart when ready.")
            config = _build_config_ui(df, metadata, is_sql_source=is_sql_source)
            filter_specs, convert_dates, date_policy = _render_filters(df, metadata)
            config["filters"] = filter_specs
            # Date conversion is explicit. Filters may request conversion for a
            # non-datetime date_range column; the engine supports one date_column.
            if convert_dates:
                # Find the first non-datetime date_range column.
                date_col = None
                for f in filter_specs:
                    if f.get("kind") == "date_range":
                        col = f.get("column")
                        if col in df.columns and not is_datetime64_any_dtype(df[col]):
                            date_col = col
                            break
                if date_col:
                    config["convert_dates"] = True
                    config["date_column"] = config.get("date_column") or date_col
                    config["date_invalid_policy"] = date_policy
                elif config.get("chart_type") == "line" and config.get("convert_dates"):
                    config["date_invalid_policy"] = config.get("date_invalid_policy", date_policy)

    with right:
        _render_preview(config, df, metadata, str(info["name"]))

    _render_outputs(str(info["name"]))
