"""Tests for the CSV data loading module."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import (
    count_duplicate_rows,
    get_column_dtypes,
    get_column_names,
    get_dataset_metadata,
    get_descriptive_statistics,
    get_missing_values,
    load_csv,
)

SAMPLE_CSV = (
    "name,age,city\n"
    "Ana,30,Rome\n"
    "Ben,25,Paris\n"
    "Ben,25,Paris\n"
    "Cara,,Rome\n"
)


@pytest.fixture
def sample_csv_path(tmp_path: Path) -> Path:
    """Create a small CSV file for path-based tests."""
    path = tmp_path / "people.csv"
    path.write_text(SAMPLE_CSV, encoding="utf-8")
    return path


@pytest.fixture
def sample_dataframe(sample_csv_path: Path) -> pd.DataFrame:
    """Load the sample CSV into a DataFrame for profiling tests."""
    return load_csv(sample_csv_path)


def test_load_csv_from_pathlib_path_returns_dataframe(
    sample_csv_path: Path,
) -> None:
    df = load_csv(sample_csv_path)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (4, 3)
    assert get_column_names(df) == ["name", "age", "city"]
    assert df["name"].tolist() == ["Ana", "Ben", "Ben", "Cara"]


def test_load_csv_from_string_path_returns_dataframe(
    sample_csv_path: Path,
) -> None:
    df = load_csv(str(sample_csv_path))

    assert df.shape == (4, 3)


def test_load_csv_from_stringio_returns_dataframe() -> None:
    df = load_csv(io.StringIO(SAMPLE_CSV))

    assert df.shape == (4, 3)
    assert df["city"].tolist() == ["Rome", "Paris", "Paris", "Rome"]


def test_load_csv_from_bytesio_returns_dataframe() -> None:
    df = load_csv(io.BytesIO(SAMPLE_CSV.encode("utf-8")))

    assert df.shape == (4, 3)


def test_load_csv_rewinds_file_like_object() -> None:
    buffer = io.StringIO(SAMPLE_CSV)
    buffer.readline()
    assert buffer.tell() > 0

    df = load_csv(buffer)

    assert df.shape == (4, 3)


def test_load_csv_supports_semicolon_separator() -> None:
    csv_text = "name;age\nAna;30\nBen;25\n"

    df = load_csv(io.StringIO(csv_text), sep=";")

    assert get_column_names(df) == ["name", "age"]
    assert df["age"].tolist() == [30, 25]


def test_load_csv_rejects_invalid_separator() -> None:
    with pytest.raises(TypeError, match="sep must be a string"):
        load_csv(io.StringIO(SAMPLE_CSV), sep=1)

    with pytest.raises(ValueError, match="exactly one character"):
        load_csv(io.StringIO(SAMPLE_CSV), sep=";;")


def test_load_csv_rejects_empty_file(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.csv"
    empty_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        load_csv(empty_path)

    with pytest.raises(ValueError, match="empty"):
        load_csv(io.StringIO("   \n"))


def test_load_csv_rejects_header_only_file() -> None:
    with pytest.raises(ValueError, match="headers but no data rows"):
        load_csv(io.StringIO("name,age,city\n"))


def test_load_csv_rejects_malformed_csv() -> None:
    malformed_csv = "name,age\nAna,30,extra\n"

    with pytest.raises(ValueError, match="Inconsistent number of fields"):
        load_csv(io.StringIO(malformed_csv))


def test_load_csv_rejects_row_with_too_few_fields() -> None:
    # pandas would otherwise fill the missing age with NaN; the loader rejects it.
    csv_text = "name,age\nAna\n"

    with pytest.raises(ValueError, match="Inconsistent number of fields"):
        load_csv(io.StringIO(csv_text))


def test_load_csv_rejects_extra_fields_that_pandas_could_treat_as_index() -> None:
    # pandas may silently use the first column as an index when every row has
    # one extra field. The loader validates against the header before reading.
    csv_text = "name,age\nAna,30,extra\nBen,25,extra\n"

    with pytest.raises(ValueError, match="Inconsistent number of fields"):
        load_csv(io.StringIO(csv_text))


def test_load_csv_rejects_nonexistent_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "missing.csv")


def test_load_csv_rejects_directory(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        load_csv(tmp_path)


@pytest.mark.parametrize("invalid_source", [None, 123, {}, ["name,age"]])
def test_load_csv_rejects_invalid_input_type(invalid_source: object) -> None:
    with pytest.raises(TypeError, match="source must be"):
        load_csv(invalid_source)  # type: ignore[arg-type]


def test_load_csv_rejects_invalid_utf8() -> None:
    with pytest.raises(ValueError, match="UTF-8"):
        load_csv(io.BytesIO(b"name,age\n\xff,30\n"))


def test_load_csv_rejects_closed_file_like_object() -> None:
    buffer = io.StringIO(SAMPLE_CSV)
    buffer.close()

    with pytest.raises(ValueError, match="closed"):
        load_csv(buffer)


def test_get_column_names_returns_string_names(
    sample_dataframe: pd.DataFrame,
) -> None:
    column_names = get_column_names(sample_dataframe)

    assert column_names == ["name", "age", "city"]
    assert all(isinstance(name, str) for name in column_names)


def test_get_column_dtypes_returns_dtype_strings(
    sample_dataframe: pd.DataFrame,
) -> None:
    dtypes = get_column_dtypes(sample_dataframe)

    assert dtypes["age"] == "float64"
    assert all(isinstance(dtype, str) for dtype in dtypes.values())


def test_get_missing_values_counts_missing_per_column(
    sample_dataframe: pd.DataFrame,
) -> None:
    missing_values = get_missing_values(sample_dataframe)

    assert missing_values == {"name": 0, "age": 1, "city": 0}


def test_count_duplicate_rows_returns_expected_count(
    sample_dataframe: pd.DataFrame,
) -> None:
    assert count_duplicate_rows(sample_dataframe) == 1


def test_get_dataset_metadata_returns_expected_structure(
    sample_dataframe: pd.DataFrame,
) -> None:
    metadata = get_dataset_metadata(sample_dataframe, source_name="people.csv")

    assert metadata["source_name"] == "people.csv"
    assert metadata["rows"] == 4
    assert metadata["columns"] == 3
    assert metadata["column_names"] == ["name", "age", "city"]
    assert metadata["dtypes"] == get_column_dtypes(sample_dataframe)
    assert metadata["missing_values"] == {"name": 0, "age": 1, "city": 0}
    assert metadata["duplicate_rows"] == 1
    assert isinstance(metadata["memory_usage_bytes"], int)
    assert get_dataset_metadata(sample_dataframe)["source_name"] is None


@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_get_descriptive_statistics_is_json_serializable() -> None:
    df = pd.DataFrame(
        {
            "score": [1.0, 2.0, float("inf")],
            "group": ["a", "b", "a"],
        }
    )

    metadata = get_dataset_metadata(df)
    statistics = get_descriptive_statistics(df)

    json.dumps(metadata, allow_nan=False)
    json.dumps(statistics, allow_nan=False)
    assert statistics["score"]["max"] is None


def test_profiling_functions_do_not_modify_original_dataframe(
    sample_dataframe: pd.DataFrame,
) -> None:
    original = sample_dataframe.copy(deep=True)

    get_column_names(sample_dataframe)
    get_column_dtypes(sample_dataframe)
    get_missing_values(sample_dataframe)
    count_duplicate_rows(sample_dataframe)
    get_dataset_metadata(sample_dataframe, source_name="people.csv")
    get_descriptive_statistics(sample_dataframe)

    pd.testing.assert_frame_equal(sample_dataframe, original)


@pytest.mark.parametrize(
    "function",
    [
        get_column_names,
        get_column_dtypes,
        get_missing_values,
        count_duplicate_rows,
        get_descriptive_statistics,
    ],
)
def test_profiling_functions_reject_non_dataframe(
    function: object,
) -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        function("not a dataframe")  # type: ignore[operator]


def test_get_dataset_metadata_rejects_non_dataframe() -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        get_dataset_metadata("not a dataframe")  # type: ignore[arg-type]


def test_get_descriptive_statistics_preserves_small_float_values() -> None:
    df = pd.DataFrame({"value": [1.23e-11, 2.46e-11]})

    statistics = get_descriptive_statistics(df)

    assert statistics["value"]["min"] == 1.23e-11
    assert statistics["value"]["max"] == 2.46e-11
    assert statistics["value"]["mean"] == pytest.approx(1.845e-11, rel=1e-12)
    json.dumps(statistics, allow_nan=False)


def test_profiling_output_is_strict_json_serializable(
    sample_dataframe: pd.DataFrame,
) -> None:
    metadata = get_dataset_metadata(sample_dataframe, source_name="people.csv")
    statistics = get_descriptive_statistics(sample_dataframe)

    assert json.dumps(metadata, allow_nan=False)
    assert json.dumps(statistics, allow_nan=False)


def test_load_csv_rejects_duplicate_column_names() -> None:
    with pytest.raises(ValueError, match="Duplicate column name"):
        load_csv(io.StringIO("name,name\nAna,Ben\n"))


def test_load_csv_rejects_empty_column_names() -> None:
    with pytest.raises(ValueError, match="Empty column name"):
        load_csv(io.StringIO("name,,city\nAna,30,Rome\n"))


def test_load_csv_rejects_whitespace_only_column_names() -> None:
    with pytest.raises(ValueError, match="Empty column name"):
        load_csv(io.StringIO("name, ,city\nAna,30,Rome\n"))


def test_load_csv_skips_whitespace_only_blank_lines() -> None:
    csv_text = "name,age\nAna,30\n   \n\t\nBen,25\n"

    df = load_csv(io.StringIO(csv_text))

    assert df.shape == (2, 2)
    assert df["name"].tolist() == ["Ana", "Ben"]


def test_load_csv_preserves_quoted_whitespace_field() -> None:
    df = load_csv(io.StringIO('note\n"   "\n'))

    assert df["note"].tolist() == ["   "]


def test_load_csv_preserves_explicitly_empty_fields() -> None:
    df = load_csv(io.StringIO("name,age\nAna,\n,25\n"))

    assert df.shape == (2, 2)
    assert df["name"].isna().tolist() == [False, True]
    assert df["age"].isna().tolist() == [True, False]


def test_load_csv_rejects_malformed_quotation_marks() -> None:
    with pytest.raises(ValueError, match="Malformed CSV"):
        load_csv(io.StringIO('name,note\nAna,"unclosed\n'))


def test_load_csv_rejects_embedded_null_characters() -> None:
    with pytest.raises(ValueError, match="null characters"):
        load_csv(io.StringIO("name,age\nAn\x00a,30\n"))


def test_load_csv_preserves_quoted_delimiters() -> None:
    csv_text = 'name,note\nAna,"likes, pizza"\nBen,"plain"\n'

    df = load_csv(io.StringIO(csv_text))

    assert df["note"].tolist() == ["likes, pizza", "plain"]


def test_load_csv_preserves_multiline_quoted_fields() -> None:
    csv_text = 'name,note\nAna,"first line\nsecond line"\n'

    df = load_csv(io.StringIO(csv_text))

    assert df["note"].tolist() == ["first line\nsecond line"]


@pytest.mark.parametrize("invalid_sep", ["", "\n", "\r", "\x00"])
def test_load_csv_rejects_newline_null_and_empty_separators(
    invalid_sep: str,
) -> None:
    with pytest.raises(ValueError, match="sep"):
        load_csv(io.StringIO(SAMPLE_CSV), sep=invalid_sep)
