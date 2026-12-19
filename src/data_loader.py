"""CSV data loading and profiling utilities.

This module loads CSV files from local paths or file-like objects (including
Streamlit uploads), validates their structure, returns a pandas DataFrame, and
provides JSON-compatible profiling helpers for downstream analysis.

Validation behavior:
- Empty files, header-only files, invalid UTF-8 input, embedded nulls, and
  invalid separators are rejected with clear errors.
- CSV rows are scanned incrementally with strict parsing. This prevents pandas
  from silently treating an extra field as an index or filling a missing field
  with NaN, both of which would hide malformed CSV content.
- The source is still read into memory as text first, so this is not a fully
  streaming loader.
- Profiling functions do not modify the input DataFrame.
"""

from __future__ import annotations

import csv
import io
import math
from datetime import date, datetime
from os import PathLike
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd

CsvSource = str | PathLike[str] | IO[str] | IO[bytes]
JsonScalar = str | int | float | bool | None


def _validate_sep(sep: object) -> str:
    """Return a validated single-character CSV separator."""
    if not isinstance(sep, str):
        raise TypeError("sep must be a string.")
    if len(sep) != 1:
        raise ValueError("sep must be exactly one character, e.g. ',' or ';'.")
    if sep in {"\n", "\r", "\x00"}:
        raise ValueError("sep cannot be a newline or null character.")
    return sep


def _read_source_text(source: object) -> str:
    """Validate a source and return its decoded CSV text."""
    if isinstance(source, (str, PathLike)):
        path = Path(source).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")
        if not path.is_file():
            raise IsADirectoryError(f"Expected a file but got a directory: {path}")
        try:
            return path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("CSV file could not be decoded as UTF-8.") from exc
        except PermissionError:
            raise

    read = getattr(source, "read", None)
    if not callable(read):
        raise TypeError(
            "source must be a local path or a file-like object with a read() method."
        )
    if getattr(source, "closed", False):
        raise ValueError("The file-like object is closed.")

    seek = getattr(source, "seek", None)
    if callable(seek):
        seek(0)

    try:
        content = read()
    except UnicodeDecodeError as exc:
        raise ValueError("CSV file could not be decoded as UTF-8.") from exc

    if isinstance(content, bytes):
        try:
            return content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("CSV file could not be decoded as UTF-8.") from exc
    if isinstance(content, str):
        return content.lstrip("\ufeff")

    raise TypeError("read() must return str or bytes.")


def _validate_csv_text(text: str, sep: str) -> None:
    """Validate CSV text incrementally with strict CSV parsing.

    Blank lines and unquoted whitespace-only lines are skipped, matching pandas'
    default behavior. Rows containing explicitly empty fields (for example
    ``a,,b``) are kept, while rows with fewer or more fields than the header are
    rejected. ``reader.line_num`` is used so error messages retain line numbers.
    """
    if not text.strip():
        raise ValueError("CSV file is empty.")
    if "\x00" in text:
        raise ValueError("CSV file contains embedded null characters.")

    raw_lines = io.StringIO(text, newline="")
    record_lines: list[str] = []

    def tracked_lines():
        for line in raw_lines:
            record_lines.append(line)
            yield line

    try:
        reader = csv.reader(tracked_lines(), delimiter=sep, strict=True)
        header: list[str] | None = None
        data_row_count = 0

        for row in reader:
            raw_record = "".join(record_lines)
            record_lines.clear()
            line_number = reader.line_num

            is_blank_row = not row or (
                len(row) == 1
                and not row[0].strip()
                and '"' not in raw_record
            )
            if is_blank_row:
                continue

            if header is None:
                header = row
                stripped_header = [name.strip() for name in header]
                empty_positions = [
                    position
                    for position, name in enumerate(stripped_header, start=1)
                    if not name
                ]
                if empty_positions:
                    raise ValueError(
                        f"Empty column name at position {empty_positions[0]} "
                        f"near line {line_number}."
                    )
                duplicates = sorted(
                    {
                        name
                        for name in stripped_header
                        if stripped_header.count(name) > 1
                    }
                )
                if duplicates:
                    raise ValueError(
                        f"Duplicate column name(s): {', '.join(duplicates)} "
                        f"near line {line_number}."
                    )
                continue

            if len(row) != len(header):
                raise ValueError(
                    f"Inconsistent number of fields near line {line_number}: "
                    f"expected {len(header)}, found {len(row)}."
                )
            data_row_count += 1

    except csv.Error as exc:
        raise ValueError(f"Malformed CSV: {exc}") from exc

    if header is None:
        raise ValueError("CSV file is empty.")
    if data_row_count == 0:
        raise ValueError("CSV file contains headers but no data rows.")


def _to_json_value(value: object) -> JsonScalar:
    """Convert a scalar value into a strict JSON-compatible Python scalar."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    return str(value)


def _to_json_data(value: object) -> Any:
    """Recursively convert values into strict JSON-compatible Python data."""
    if isinstance(value, dict):
        return {str(key): _to_json_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_data(item) for item in value]
    return _to_json_value(value)


def _validate_dataframe(df: object) -> None:
    """Raise a clear TypeError if df is not a pandas DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df must be a pandas DataFrame, got {type(df).__name__}.")


def load_csv(source: CsvSource, sep: str = ",") -> pd.DataFrame:
    """Load and validate a CSV file into a pandas DataFrame.

    Args:
        source: Local path (``str``/``Path``) or file-like object such as
            ``io.StringIO``, ``io.BytesIO``, or a Streamlit upload.
        sep: Single-character delimiter. Defaults to ``","``; use ``";"`` for
            semicolon-separated files.

    Returns:
        A pandas DataFrame containing the validated CSV data.

    Raises:
        TypeError: If ``source`` or ``sep`` has an invalid type.
        FileNotFoundError: If a local path does not exist.
        IsADirectoryError: If a local path points to a directory.
        ValueError: If the CSV is empty, header-only, invalid UTF-8, malformed,
            contains nulls or invalid headers, or has inconsistent row lengths.
    """
    separator = _validate_sep(sep)
    text = _read_source_text(source)
    _validate_csv_text(text, separator)

    try:
        return pd.read_csv(
            io.StringIO(text, newline=""),
            sep=separator,
            index_col=False,
        )
    except pd.errors.ParserError as exc:
        raise ValueError(f"Malformed CSV: {exc}") from exc


def get_column_names(df: pd.DataFrame) -> list[str]:
    """Return the DataFrame column names as strings."""
    _validate_dataframe(df)
    return [str(column) for column in df.columns]


def get_column_dtypes(df: pd.DataFrame) -> dict[str, str]:
    """Return each column name mapped to its pandas dtype string."""
    _validate_dataframe(df)
    return {str(column): str(dtype) for column, dtype in df.dtypes.items()}


def get_missing_values(df: pd.DataFrame) -> dict[str, int]:
    """Return the number of missing values in each column."""
    _validate_dataframe(df)
    return {str(column): int(count) for column, count in df.isna().sum().items()}


def count_duplicate_rows(df: pd.DataFrame) -> int:
    """Return the number of fully duplicated rows."""
    _validate_dataframe(df)
    return int(df.duplicated().sum())


def get_descriptive_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """Return JSON-compatible descriptive statistics for all columns.

    This wraps ``DataFrame.describe(include="all")`` and converts the result
    directly with ``to_dict()`` plus the JSON normalization helpers, preserving
    numerical precision. ``allow_nan=False`` serialization is supported.
    """
    _validate_dataframe(df)
    description = df.describe(include="all")
    result = _to_json_data(description.to_dict())
    return result if isinstance(result, dict) else {}


def get_dataset_metadata(
    df: pd.DataFrame,
    *,
    source_name: str | None = None,
) -> dict[str, Any]:
    """Return a JSON-compatible summary of a loaded dataset.

    Descriptive statistics are intentionally kept separate; call
    :func:`get_descriptive_statistics` for those. The input DataFrame is not
    modified.
    """
    _validate_dataframe(df)
    metadata: dict[str, Any] = {
        "source_name": _to_json_value(source_name),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": get_column_names(df),
        "dtypes": get_column_dtypes(df),
        "missing_values": get_missing_values(df),
        "duplicate_rows": count_duplicate_rows(df),
        "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
    }
    return _to_json_data(metadata)
