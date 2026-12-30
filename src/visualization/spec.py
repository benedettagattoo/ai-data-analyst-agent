"""Chart specification models for the visualization engine.

This module defines strict, JSON-serializable dataclasses used to describe a
chart request. Specifications are validated structurally here (types, allowed
values, unknown fields) and semantically against data in ``validation.py``.

No pandas/plotly/UI dependencies belong in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

CHART_TYPES = (
    "bar",
    "line",
    "histogram",
    "scatter",
    "box",
    "correlation_heatmap",
    "donut",
)

AGGREGATIONS = (
    "sum",
    "mean",
    "median",
    "count_rows",
    "count_non_null",
    "min",
    "max",
    "nunique",
    "none",
)

# Aggregation functions that combine multiple rows. "none" is an explicit
# non-aggregated plotting mode handled by data preparation, not a groupby
# reduction.
AGGREGATE_FUNCTIONS = tuple(name for name in AGGREGATIONS if name != "none")

SORT_ORDERS = ("none", "x_asc", "x_desc", "y_asc", "y_desc")
TIME_GRAINS = ("day", "week", "month", "quarter", "year")
FILTER_KINDS = (
    "category_include",
    "category_exclude",
    "number_range",
    "date_range",
    "missing",
)
MISSING_FILTER_MODES = ("only_missing", "only_non_missing")
CORR_METHODS = ("pearson",)
DATE_INVALID_POLICIES = ("coerce_drop", "raise")
VALUE_FORMATS = ("auto", "integer", "decimal", "percentage", "percentage_points", "currency")

# Aggregations that require a numeric metric (boolean is intentionally excluded).
NUMERIC_AGGREGATIONS = ("sum", "mean", "median", "min", "max")


def _ensure_json_compatible(value: Any, *, field: str) -> None:
    """Raise TypeError when a value cannot be represented in standard JSON."""
    if isinstance(value, float):
        # NaN/inf are not valid JSON tokens.
        if value != value or value in (float("inf"), float("-inf")):
            raise TypeError(f"{field} must be JSON-compatible (finite number).")
        return
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _ensure_json_compatible(item, field=f"{field}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{field} keys must be strings.")
            _ensure_json_compatible(item, field=f"{field}.{key}")
        return
    raise TypeError(
        f"{field} must be JSON-compatible (str, int, float, bool, None, list, or dict)."
    )


def _expect_type(value: Any, expected: type | tuple[type, ...], *, field: str) -> None:
    if not isinstance(value, expected):
        expected_name = (
            " or ".join(t.__name__ for t in expected)
            if isinstance(expected, tuple)
            else expected.__name__
        )
        raise TypeError(f"{field} must be of type {expected_name}.")


def _expect_optional_str(value: Any, *, field: str) -> str | None:
    if value is None:
        return None
    _expect_type(value, str, field=field)
    return value


def _expect_optional_positive_int(value: Any, *, field: str) -> int | None:
    if value is None:
        return None
    # bool is a subclass of int in Python; reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be a positive integer.")
    if value <= 0:
        raise ValueError(f"{field} must be a positive integer.")
    return value


def _expect_string_list(value: Any, *, field: str) -> tuple[str, ...]:
    _expect_type(value, list, field=field)
    items: list[str] = []
    for index, item in enumerate(value):
        _expect_type(item, str, field=f"{field}[{index}]")
        items.append(item)
    return tuple(items)


def _normalize_scalar_for_json(value: Any) -> Any:
    # ints/floats/str/bool/None are already JSON-compatible; floats are kept as-is.
    return value


@dataclass(frozen=True, slots=True)
class FilterSpec:
    """A declarative filter definition attached to a chart specification.

    Attributes:
        column: Dataset column to filter.
        kind: Filter operator. Supported kinds are category_include,
            category_exclude, number_range, date_range, and missing.
        values: Category values for category filters.
        min_value: Lower bound for range filters (number or ISO date string).
        max_value: Upper bound for range filters (number or ISO date string).
        include_missing: Whether range filters keep missing values. This is only
            meaningful for number_range/date_range and is validated in
            ``validation.py`` against data.
        missing_mode: Missing-value selection mode for ``kind='missing'``.

    Notes:
        Filter execution is intentionally out of scope for Phase 1. This class
        only defines and structurally validates the filter shape.
    """

    column: str
    kind: str
    values: tuple[Any, ...] | None = None
    min_value: Any | None = None
    max_value: Any | None = None
    include_missing: bool | None = None
    missing_mode: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FilterSpec":
        """Create a FilterSpec from a plain dictionary.

        Raises:
            TypeError: for invalid runtime types.
            ValueError: for unknown fields or unsupported option values.
        """
        _expect_type(data, dict, field="filter")
        allowed = {
            "column",
            "kind",
            "values",
            "min_value",
            "max_value",
            "include_missing",
            "missing_mode",
        }
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"Unknown filter field(s): {', '.join(unknown)}.")

        column = data.get("column")
        kind = data.get("kind")
        _expect_type(column, str, field="filter.column")
        _expect_type(kind, str, field="filter.kind")
        if not column:
            raise ValueError("filter.column must not be empty.")
        if kind not in FILTER_KINDS:
            raise ValueError(
                f"filter.kind must be one of: {', '.join(FILTER_KINDS)}."
            )

        values = data.get("values")
        if values is not None:
            _expect_type(values, list, field="filter.values")
            for index, item in enumerate(values):
                _ensure_json_compatible(item, field=f"filter.values[{index}]")
            values_tuple: tuple[Any, ...] | None = tuple(values)
        else:
            values_tuple = None

        min_value = data.get("min_value")
        max_value = data.get("max_value")
        for name, bound in (("filter.min_value", min_value), ("filter.max_value", max_value)):
            if bound is None:
                continue
            if isinstance(bound, bool) or not isinstance(bound, (int, float, str)):
                raise TypeError(f"{name} must be a number or string.")
            if isinstance(bound, float) and (bound != bound or bound in (float("inf"), float("-inf"))):
                raise TypeError(f"{name} must be finite.")

        include_missing = data.get("include_missing")
        if include_missing is not None and not isinstance(include_missing, bool):
            raise TypeError("filter.include_missing must be a boolean.")

        missing_mode = data.get("missing_mode")
        if missing_mode is not None:
            _expect_type(missing_mode, str, field="filter.missing_mode")
            if missing_mode not in MISSING_FILTER_MODES:
                raise ValueError(
                    "filter.missing_mode must be one of: "
                    f"{', '.join(MISSING_FILTER_MODES)}."
                )

        spec = cls(
            column=column,
            kind=kind,
            values=values_tuple,
            min_value=min_value,
            max_value=max_value,
            include_missing=include_missing,
            missing_mode=missing_mode,
        )
        spec._validate_shape()
        return spec

    def _validate_shape(self) -> None:
        """Validate field combinations that are independent of dataset values."""
        if self.kind in {"category_include", "category_exclude"}:
            if self.values is None or len(self.values) == 0:
                raise ValueError(
                    f"{self.kind} filter requires a non-empty 'values' list."
                )
            if self.min_value is not None or self.max_value is not None:
                raise ValueError(f"{self.kind} filter does not accept min/max values.")
            if self.include_missing is not None or self.missing_mode is not None:
                raise ValueError(
                    f"{self.kind} filter does not accept missing-mode options."
                )

        if self.kind in {"number_range", "date_range"}:
            if self.values is not None:
                raise ValueError(f"{self.kind} filter does not accept 'values'.")
            if self.min_value is None and self.max_value is None:
                raise ValueError(f"{self.kind} filter requires min_value or max_value.")
            if self.missing_mode is not None:
                raise ValueError(f"{self.kind} filter does not accept missing_mode.")

        if self.kind == "missing":
            if self.missing_mode is None:
                raise ValueError("missing filter requires 'missing_mode'.")
            if self.values is not None or self.min_value is not None or self.max_value is not None:
                raise ValueError("missing filter does not accept values or min/max.")
            if self.include_missing is not None:
                raise ValueError("missing filter does not accept include_missing.")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary representation."""
        data: dict[str, Any] = {"column": self.column, "kind": self.kind}
        if self.values is not None:
            data["values"] = [_normalize_scalar_for_json(v) for v in self.values]
        if self.min_value is not None:
            data["min_value"] = _normalize_scalar_for_json(self.min_value)
        if self.max_value is not None:
            data["max_value"] = _normalize_scalar_for_json(self.max_value)
        if self.include_missing is not None:
            data["include_missing"] = self.include_missing
        if self.missing_mode is not None:
            data["missing_mode"] = self.missing_mode
        _ensure_json_compatible(data, field="filter")
        return data


@dataclass(frozen=True, slots=True)
class NumericFormat:
    """Optional display-only formatting for a numeric chart value.

    Attributes:
        kind: ``auto`` (default), ``integer``, ``decimal``, ``percentage``,
            ``percentage_points``, or ``currency``.
        precision: Explicit decimal places. Defaults are 0 for integer, 2 for
            decimal/currency/percentage kinds, and compact for ``auto``.
        currency_symbol: Symbol shown for ``currency`` formatting. It is never
            inferred from a column name; an empty symbol means no prefix.

    Percentage semantics:
        ``percentage`` treats the underlying value as a fraction (``0.10`` ->
        ``10.00%``); ``percentage_points`` treats it as already scaled to
        percentage points (``34.2724`` -> ``34.27%``). No value is multiplied
        or otherwise changed in the data sent to Plotly.
    """

    kind: str = "auto"
    precision: int | None = None
    currency_symbol: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any] | "NumericFormat") -> "NumericFormat":
        """Create a NumericFormat from a JSON-compatible dictionary."""
        if isinstance(data, NumericFormat):
            return data
        _expect_type(data, dict, field="numeric_format")
        allowed = {"kind", "precision", "currency_symbol"}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"Unknown numeric format field(s): {', '.join(unknown)}.")

        kind = data.get("kind", "auto")
        _expect_type(kind, str, field="numeric_format.kind")
        if kind not in VALUE_FORMATS:
            raise ValueError(f"numeric format kind must be one of: {', '.join(VALUE_FORMATS)}.")

        precision = data.get("precision")
        if precision is not None:
            if isinstance(precision, bool) or not isinstance(precision, int):
                raise TypeError("numeric_format.precision must be an integer.")
            if precision < 0 or precision > 12:
                raise ValueError("numeric_format.precision must be between 0 and 12.")

        currency_symbol = data.get("currency_symbol", "")
        _expect_type(currency_symbol, str, field="numeric_format.currency_symbol")

        fmt = cls(kind=kind, precision=precision, currency_symbol=currency_symbol)
        _ensure_json_compatible(fmt.to_dict(), field="numeric_format")
        return fmt

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary representation."""
        return {
            "kind": self.kind,
            "precision": self.precision,
            "currency_symbol": self.currency_symbol,
        }


@dataclass(frozen=True, slots=True)
class ChartSpec:
    """A declarative, JSON-serializable chart specification.

    The spec is intentionally constrained: it describes what chart to build, not
    executable code. It is suitable for manual UI configuration now and for
    future LLM/tool-call generation.

    Attributes:
        chart_type: One of the supported chart types.
        x: X-axis/category/date column depending on chart type.
        y: Metric/value column depending on chart type.
        color: Optional grouping/color column.
        aggregation: Optional aggregation name.
        filters: Declarative pre-aggregation filters (execution in Phase 2).
        sort: Sort order using the shared vocabulary:
            none, x_asc, x_desc, y_asc, y_desc.
        top_n: Optional positive integer limit. Ranking semantics are documented
            for Phase 2 (rank distinct x categories by requested aggregation
            before splitting by color).
        title: Optional chart title.
        time_grain: Time aggregation granularity for line charts.
        date_column: Explicit date column for line time aggregation.
        bins: Positive integer histogram bin count.
        columns: Numeric columns for correlation heatmap.
        corr_method: Correlation method (Phase 1 supports Pearson only).
        convert_dates: Opt-in flag allowing explicit date-column conversion.
            Only ``date_column`` may be converted, and only when selected by the
            user/spec. Arbitrary text columns are never converted automatically.
        date_invalid_policy: How invalid date strings are handled during
            explicit conversion: ``coerce_drop`` (exclude + report) or ``raise``.
        include_missing_groups: Whether missing grouping values are retained as
            their own group. When False, rows missing any grouping column are
            excluded and reported.
        value_format: Optional display formatting for an aggregated ``value``
            metric (bar, line, donut).
        x_format: Optional display formatting for a numeric x axis (histogram,
            scatter).
        y_format: Optional display formatting for a numeric y axis (scatter,
            box). All formats are display-only; underlying values are unchanged.
    """

    chart_type: str
    x: str | None = None
    y: str | None = None
    color: str | None = None
    aggregation: str | None = None
    filters: tuple[FilterSpec, ...] = ()
    sort: str = "none"
    top_n: int | None = None
    title: str | None = None
    time_grain: str | None = None
    date_column: str | None = None
    bins: int | None = None
    columns: tuple[str, ...] = ()
    corr_method: str = "pearson"
    convert_dates: bool = False
    date_invalid_policy: str = "coerce_drop"
    include_missing_groups: bool = True
    value_format: NumericFormat | None = None
    x_format: NumericFormat | None = None
    y_format: NumericFormat | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChartSpec":
        """Create a ChartSpec from a plain dictionary.

        Raises:
            TypeError: for invalid runtime types.
            ValueError: for unknown fields or unsupported option values.
        """
        _expect_type(data, dict, field="chart_spec")
        allowed = {
            "chart_type",
            "x",
            "y",
            "color",
            "aggregation",
            "filters",
            "sort",
            "top_n",
            "title",
            "time_grain",
            "date_column",
            "bins",
            "columns",
            "corr_method",
            "convert_dates",
            "date_invalid_policy",
            "include_missing_groups",
            "value_format",
            "x_format",
            "y_format",
        }
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"Unknown chart spec field(s): {', '.join(unknown)}.")

        chart_type = data.get("chart_type")
        _expect_type(chart_type, str, field="chart_type")
        if chart_type not in CHART_TYPES:
            raise ValueError(f"chart_type must be one of: {', '.join(CHART_TYPES)}.")

        x = _expect_optional_str(data.get("x"), field="x")
        y = _expect_optional_str(data.get("y"), field="y")
        color = _expect_optional_str(data.get("color"), field="color")
        title = _expect_optional_str(data.get("title"), field="title")
        date_column = _expect_optional_str(data.get("date_column"), field="date_column")

        aggregation = data.get("aggregation")
        if aggregation is not None:
            _expect_type(aggregation, str, field="aggregation")
            if aggregation not in AGGREGATIONS:
                raise ValueError(
                    f"aggregation must be one of: {', '.join(AGGREGATIONS)}."
                )

        sort = data.get("sort", "none")
        _expect_type(sort, str, field="sort")
        if sort not in SORT_ORDERS:
            raise ValueError(f"sort must be one of: {', '.join(SORT_ORDERS)}.")

        time_grain = data.get("time_grain")
        if time_grain is not None:
            _expect_type(time_grain, str, field="time_grain")
            if time_grain not in TIME_GRAINS:
                raise ValueError(
                    f"time_grain must be one of: {', '.join(TIME_GRAINS)}."
                )

        top_n = _expect_optional_positive_int(data.get("top_n"), field="top_n")
        bins = _expect_optional_positive_int(data.get("bins"), field="bins")

        columns_raw = data.get("columns", [])
        columns = _expect_string_list(columns_raw, field="columns")

        corr_method = data.get("corr_method", "pearson")
        _expect_type(corr_method, str, field="corr_method")
        if corr_method not in CORR_METHODS:
            raise ValueError(
                f"corr_method must be one of: {', '.join(CORR_METHODS)}."
            )

        convert_dates = data.get("convert_dates", False)
        if not isinstance(convert_dates, bool):
            raise TypeError("convert_dates must be a boolean.")

        date_invalid_policy = data.get("date_invalid_policy", "coerce_drop")
        _expect_type(date_invalid_policy, str, field="date_invalid_policy")
        if date_invalid_policy not in DATE_INVALID_POLICIES:
            raise ValueError(
                "date_invalid_policy must be one of: "
                f"{', '.join(DATE_INVALID_POLICIES)}."
            )

        include_missing_groups = data.get("include_missing_groups", True)
        if not isinstance(include_missing_groups, bool):
            raise TypeError("include_missing_groups must be a boolean.")

        formats: dict[str, NumericFormat | None] = {}
        for name in ("value_format", "x_format", "y_format"):
            raw_format = data.get(name)
            formats[name] = (
                NumericFormat.from_dict(raw_format) if raw_format is not None else None
            )

        filters_raw = data.get("filters", [])
        _expect_type(filters_raw, list, field="filters")
        filters = tuple(
            FilterSpec.from_dict(item) for index, item in enumerate(filters_raw)
        )

        spec = cls(
            chart_type=chart_type,
            x=x,
            y=y,
            color=color,
            aggregation=aggregation,
            filters=filters,
            sort=sort,
            top_n=top_n,
            title=title,
            time_grain=time_grain,
            date_column=date_column,
            bins=bins,
            columns=columns,
            corr_method=corr_method,
            convert_dates=convert_dates,
            date_invalid_policy=date_invalid_policy,
            include_missing_groups=include_missing_groups,
            value_format=formats["value_format"],
            x_format=formats["x_format"],
            y_format=formats["y_format"],
        )
        # Ensure the constructed object is JSON-safe (defensive).
        _ensure_json_compatible(spec.to_dict(), field="chart_spec")
        return spec

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary representation."""
        data: dict[str, Any] = {
            "chart_type": self.chart_type,
            "x": self.x,
            "y": self.y,
            "color": self.color,
            "aggregation": self.aggregation,
            "filters": [f.to_dict() for f in self.filters],
            "sort": self.sort,
            "top_n": self.top_n,
            "title": self.title,
            "time_grain": self.time_grain,
            "date_column": self.date_column,
            "bins": self.bins,
            "columns": list(self.columns),
            "corr_method": self.corr_method,
        }
        # New Phase 2 fields are emitted only when non-default so Phase 1
        # round-trip comparisons remain stable.
        if self.convert_dates:
            data["convert_dates"] = True
        if self.date_invalid_policy != "coerce_drop":
            data["date_invalid_policy"] = self.date_invalid_policy
        if not self.include_missing_groups:
            data["include_missing_groups"] = False
        for name in ("value_format", "x_format", "y_format"):
            numeric_format = getattr(self, name)
            if numeric_format is not None:
                data[name] = numeric_format.to_dict()
        _ensure_json_compatible(data, field="chart_spec")
        return data
