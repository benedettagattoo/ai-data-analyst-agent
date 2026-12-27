"""Public API for the visualization engine.

Phase 1 API (specification + validation) is preserved. Phase 2 adds data
preparation, filtering, and aggregation helpers. Phase 3 adds Plotly Graph
Objects chart generation. Streamlit code never belongs in this package.
"""

from src.visualization.aggregations import (
    VALUE_COLUMN,
    apply_aggregation,
    supported_aggregations,
)
from src.visualization.charts import (
    ADDITIVE_AGGREGATIONS,
    HIGH_CARDINALITY_LIMIT,
    build_chart,
    build_figure,
    histogram_bins,
)
from src.visualization.dtypes import is_decimal_series, is_numeric_measure_series
from src.visualization.filters import FilterReport, apply_filters, count_infinite_values
from src.visualization.prepare import (
    PERIOD_ALIASES,
    TRUNCATED_SOURCE_WARNING,
    PreparedChartData,
    PreparationReport,
    prepare_chart_data,
)
from src.visualization.spec import (
    AGGREGATE_FUNCTIONS,
    AGGREGATIONS,
    CHART_TYPES,
    CORR_METHODS,
    DATE_INVALID_POLICIES,
    FILTER_KINDS,
    NUMERIC_AGGREGATIONS,
    SORT_ORDERS,
    TIME_GRAINS,
    VALUE_FORMATS,
    ChartSpec,
    FilterSpec,
    NumericFormat,
)
from src.visualization.style import (
    CATEGORY_PALETTE,
    DIVERGING_COLORSCALE,
    PALETTE,
)
from src.visualization.validation import (
    ValidationIssue,
    ValidationResult,
    assert_valid_chart_spec,
    validate_chart_spec,
)

__all__ = [
    "ADDITIVE_AGGREGATIONS",
    "AGGREGATE_FUNCTIONS",
    "AGGREGATIONS",
    "CATEGORY_PALETTE",
    "CHART_TYPES",
    "CORR_METHODS",
    "DATE_INVALID_POLICIES",
    "DIVERGING_COLORSCALE",
    "FILTER_KINDS",
    "HIGH_CARDINALITY_LIMIT",
    "NUMERIC_AGGREGATIONS",
    "PALETTE",
    "PERIOD_ALIASES",
    "SORT_ORDERS",
    "TIME_GRAINS",
    "TRUNCATED_SOURCE_WARNING",
    "VALUE_COLUMN",
    "VALUE_FORMATS",
    "ChartSpec",
    "FilterSpec",
    "NumericFormat",
    "FilterReport",
    "PreparedChartData",
    "PreparationReport",
    "ValidationIssue",
    "ValidationResult",
    "apply_aggregation",
    "apply_filters",
    "assert_valid_chart_spec",
    "build_chart",
    "build_figure",
    "count_infinite_values",
    "histogram_bins",
    "is_decimal_series",
    "is_numeric_measure_series",
    "prepare_chart_data",
    "supported_aggregations",
    "validate_chart_spec",
]
