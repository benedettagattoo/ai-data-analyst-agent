"""Structural validation tests for the Phase 5 evaluation benchmark dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

BENCHMARK_PATH = Path(__file__).resolve().parents[1] / "evaluation" / "benchmark.json"

EXPECTED_CATEGORIES = {
    "Basic analytics",
    "Grouped aggregation",
    "Time series analysis",
    "Data visualization",
    "Data quality assessment",
    "Robustness and ambiguity handling",
}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}
REQUIRED_FIELDS = {
    "id",
    "category",
    "difficulty",
    "question",
    "expected_behavior",
    "expected_artifacts",
    "evaluation_criteria",
}
FORBIDDEN_ANSWER_FIELDS = {
    "expected_value",
    "expected_answer",
    "ground_truth",
    "ground_truth_value",
    "numeric_answer",
}


@pytest.fixture(scope="module")
def benchmark_data() -> dict[str, object]:
    """Load the benchmark JSON without any network, API, or .env access."""
    with BENCHMARK_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


@pytest.fixture(scope="module")
def questions(benchmark_data: dict[str, object]) -> list[dict[str, object]]:
    """Return the benchmark question entries."""
    raw = benchmark_data["questions"]
    assert isinstance(raw, list)
    return [entry for entry in raw if isinstance(entry, dict)]


def test_benchmark_is_valid_json(benchmark_data: dict[str, object]) -> None:
    assert isinstance(benchmark_data, dict)
    assert benchmark_data.get("schema_version")
    assert benchmark_data.get("dataset")
    assert isinstance(benchmark_data.get("categories"), list)
    assert set(benchmark_data["categories"]) == EXPECTED_CATEGORIES
    assert benchmark_data.get("difficulty_levels") == ["easy", "medium", "hard"]


def test_benchmark_has_exactly_30_questions(
    benchmark_data: dict[str, object], questions: list[dict[str, object]]
) -> None:
    raw = benchmark_data["questions"]
    assert isinstance(raw, list)
    assert len(raw) == 30
    assert len(questions) == 30


def test_ids_are_unique_and_non_empty(questions: list[dict[str, object]]) -> None:
    ids = [entry.get("id") for entry in questions]
    assert all(isinstance(item, str) and item.strip() for item in ids)
    assert len(set(ids)) == len(ids)


def test_questions_are_unique_and_non_empty(questions: list[dict[str, object]]) -> None:
    texts = [entry.get("question") for entry in questions]
    assert all(isinstance(item, str) and item.strip() for item in texts)
    normalized = [" ".join(item.split()).lower() for item in texts if isinstance(item, str)]
    assert len(set(normalized)) == len(normalized)


def test_exactly_five_questions_per_category(questions: list[dict[str, object]]) -> None:
    counts: dict[str, int] = {}
    for entry in questions:
        category = entry.get("category")
        counts[category] = counts.get(category, 0) + 1
    assert set(counts) == EXPECTED_CATEGORIES
    assert all(count == 5 for count in counts.values())


def test_valid_difficulty_values(questions: list[dict[str, object]]) -> None:
    difficulties = [entry.get("difficulty") for entry in questions]
    assert all(isinstance(item, str) and item in VALID_DIFFICULTIES for item in difficulties)


def test_required_fields_present_and_non_empty(questions: list[dict[str, object]]) -> None:
    for entry in questions:
        missing = REQUIRED_FIELDS - set(entry)
        assert not missing, f"Missing fields in {entry.get('id')}: {sorted(missing)}"
        assert not (FORBIDDEN_ANSWER_FIELDS & set(entry)), (
            f"Hardcoded answer field in {entry.get('id')}"
        )
        for field in ("id", "category", "difficulty", "question", "expected_behavior"):
            value = entry[field]
            assert isinstance(value, str) and value.strip(), (
                f"Empty or invalid {field} in {entry.get('id')}"
            )
        assert isinstance(entry["expected_artifacts"], list) and entry["expected_artifacts"]
        assert all(
            isinstance(item, str) and item.strip() for item in entry["expected_artifacts"]
        )


def test_evaluation_criteria_are_non_empty(questions: list[dict[str, object]]) -> None:
    for entry in questions:
        criteria = entry.get("evaluation_criteria")
        assert isinstance(criteria, list) and criteria, (
            f"Empty evaluation criteria in {entry.get('id')}"
        )
        assert all(isinstance(item, str) and item.strip() for item in criteria)
