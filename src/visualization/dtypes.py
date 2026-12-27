"""Dtype classification helpers shared by the visualization engine and UI.

DuckDB ``DECIMAL`` columns arrive as pandas ``object`` columns containing
Python ``Decimal`` objects. These are genuine numeric measures and must be
handled without silently coercing the source values to floats. Arbitrary
numeric-looking strings are intentionally *not* treated as numeric.
"""

from __future__ import annotations

from decimal import Decimal

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


def is_decimal_series(series: pd.Series) -> bool:
    """Return True for non-empty object columns holding only Decimal values."""
    if str(series.dtype) != "object":
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    return bool(non_null.map(lambda value: isinstance(value, Decimal)).all())


def is_numeric_measure_series(series: pd.Series) -> bool:
    """Return True for numeric non-bool columns, including Decimal objects."""
    if is_bool_dtype(series.dtype):
        return False
    if is_numeric_dtype(series.dtype):
        return True
    return is_decimal_series(series)
