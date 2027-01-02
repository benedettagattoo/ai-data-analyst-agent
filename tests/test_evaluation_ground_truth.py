"""Tests for Phase 5 evaluation ground truth generation.

These tests are offline and deterministic. They validate the generated
ground-truth artifact and independently recompute key reference values from the
sample CSV using pandas.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from evaluation.ground_truth import (
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_OUTPUT_PATH,
    GROUND_TRUTH_SCHEMA_VERSION,
    build_ground_truth_document,
    generate_ground_truth,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "sample" / "ecommerce_sales_sample.csv"
BENCHMARK_PATH = ROOT / "evaluation" / "benchmark.json"
GROUND_TRUTH_PATH = ROOT / "evaluation" / "ground_truth.json"

EXPECTED_IDS = [
    "BA-01", "BA-02", "BA-03", "BA-04", "BA-05",
    "GA-01", "GA-02", "GA-03", "GA-04", "GA-05",
    "TS-01", "TS-02", "TS-03", "TS-04", "TS-05",
    "DV-01", "DV-02", "DV-03", "DV-04", "DV-05",
    "DQ-01", "DQ-02", "DQ-03", "DQ-04", "DQ-05",
    "RA-01", "RA-02", "RA-03", "RA-04", "RA-05",
]

VALID_STRATEGIES = {
    "numeric",
    "categorical",
    "ranking",
    "table",
    "time_series",
    "visualization",
    "qualitative",
    "clarification_required",
    "unsupported_request",
    "data_quality",
}

# Independently verified regression checks (must not be used as generator inputs).
REGRESSION = {
    "dataset_rows": 5000,
    "dataset_columns": 16,
    "duplicate_rows": 25,
    "missing_cells": 200,
    "total_revenue": 1560182.29,
    "annual_revenue": {"2024": 782899.04, "2025": 777283.25},
    "revenue_by_country": {
        "Spain": 330436.69,
        "Germany": 329473.99,
        "France": 307680.02,
        "Italy": 305690.11,
        "Netherlands": 286901.48,
    },
    "profit_margin_pct_by_country": {
        "Italy": 34.27,
        "France": 34.07,
        "Netherlands": 33.81,
        "Germany": 33.77,
        "Spain": 33.74,
    },
}


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return pd.read_csv(DATASET_PATH, keep_default_na=False, na_filter=False)


@pytest.fixture(scope="module")
def benchmark() -> dict:
    return json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ground_truth_doc() -> dict:
    return build_ground_truth_document(benchmark_path=BENCHMARK_PATH, dataset_path=DATASET_PATH)


@pytest.fixture(scope="module")
def entries_by_id(ground_truth_doc: dict) -> dict[str, dict]:
    return {e["benchmark_id"]: e for e in ground_truth_doc["entries"]}


def test_default_paths_are_repo_relative():
    assert DEFAULT_BENCHMARK_PATH == Path("evaluation/benchmark.json")
    assert DEFAULT_OUTPUT_PATH == Path("evaluation/ground_truth.json")


def test_ground_truth_file_exists_and_is_strict_json():
    assert GROUND_TRUTH_PATH.exists()
    raw = GROUND_TRUTH_PATH.read_text(encoding="utf-8")
    # strict JSON parse (no NaN/Infinity tokens)
    assert "NaN" not in raw
    assert "Infinity" not in raw
    assert "-Infinity" not in raw
    doc = json.loads(raw)
    assert isinstance(doc, dict)
    assert doc["schema_version"] == GROUND_TRUTH_SCHEMA_VERSION


def test_all_30_benchmark_ids_covered_exactly_once(ground_truth_doc: dict, benchmark: dict):
    benchmark_ids = [q["id"] for q in benchmark["questions"]]
    gt_ids = [e["benchmark_id"] for e in ground_truth_doc["entries"]]
    assert benchmark_ids == EXPECTED_IDS
    assert gt_ids == EXPECTED_IDS
    assert len(set(gt_ids)) == 30
    assert set(gt_ids) == set(benchmark_ids)


def test_entries_have_required_fields(entries_by_id: dict[str, dict]):
    required = {
        "benchmark_id",
        "evaluation_strategy",
        "expected_values",
        "expected_artifacts",
        "calculation_method",
        "relevant_assumptions",
        "evaluation_notes",
    }
    for qid, entry in entries_by_id.items():
        missing = required - set(entry)
        assert not missing, f"{qid} missing fields: {missing}"
        assert isinstance(entry["expected_values"], dict)
        assert isinstance(entry["expected_artifacts"], list) and entry["expected_artifacts"]
        assert isinstance(entry["calculation_method"], str) and entry["calculation_method"].strip()
        assert isinstance(entry["relevant_assumptions"], list) and entry["relevant_assumptions"]
        assert isinstance(entry["evaluation_notes"], list) and entry["evaluation_notes"]


def test_evaluation_strategies_are_valid(entries_by_id: dict[str, dict]):
    for qid, entry in entries_by_id.items():
        strategy = entry["evaluation_strategy"]
        strategies = strategy if isinstance(strategy, list) else [strategy]
        assert strategies, f"{qid} has empty strategy"
        assert all(s in VALID_STRATEGIES for s in strategies), f"{qid} has invalid strategy: {strategies}"
        # specific required classifications
    assert entries_by_id["BA-01"]["evaluation_strategy"] == "numeric"
    assert "visualization" in _as_list(entries_by_id["DV-04"]["evaluation_strategy"])
    assert "clarification_required" in _as_list(entries_by_id["RA-02"]["evaluation_strategy"])
    assert "clarification_required" in _as_list(entries_by_id["RA-05"]["evaluation_strategy"])
    assert "unsupported_request" in _as_list(entries_by_id["RA-01"]["evaluation_strategy"])
    assert "unsupported_request" in _as_list(entries_by_id["RA-03"]["evaluation_strategy"])
    assert "unsupported_request" in _as_list(entries_by_id["RA-04"]["evaluation_strategy"])


def _as_list(value):
    return value if isinstance(value, list) else [value]


def test_dataset_provenance(ground_truth_doc: dict, df: pd.DataFrame):
    ds = ground_truth_doc["dataset"]
    assert ds["filename"] == "ecommerce_sales_sample.csv"
    assert ds["path"] == "data/sample/ecommerce_sales_sample.csv"
    assert ds["row_count"] == len(df)
    assert ds["column_count"] == len(df.columns)
    assert ds["columns"] == list(df.columns)
    # checksum
    expected_sha = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
    assert ds["sha256"] == expected_sha
    # regression checks (independent constants)
    assert ds["row_count"] == REGRESSION["dataset_rows"]
    assert ds["column_count"] == REGRESSION["dataset_columns"]
    assert ds["duplicate_row_count"] == REGRESSION["duplicate_rows"]
    assert ds["missing_cells_total"] == REGRESSION["missing_cells"]


def test_generation_is_deterministic(tmp_path: Path):
    out1 = tmp_path / "gt1.json"
    out2 = tmp_path / "gt2.json"
    generate_ground_truth(benchmark_path=BENCHMARK_PATH, dataset_path=DATASET_PATH, output_path=out1)
    generate_ground_truth(benchmark_path=BENCHMARK_PATH, dataset_path=DATASET_PATH, output_path=out2)
    b1 = out1.read_bytes()
    b2 = out2.read_bytes()
    assert b1 == b2
    # also stable against in-memory builder
    doc = build_ground_truth_document(benchmark_path=BENCHMARK_PATH, dataset_path=DATASET_PATH)
    # dump via same serializer shape used by module (json.dumps with indent=2)
    text = json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=False, allow_nan=False) + "\n"
    assert b1 == text.encode("utf-8")


def test_no_nan_or_infinity_tokens_in_json(ground_truth_doc: dict):
    text = json.dumps(ground_truth_doc, ensure_ascii=False, allow_nan=False)
    assert "NaN" not in text
    assert "Infinity" not in text


def test_ba_01_total_revenue(entries_by_id: dict, df: pd.DataFrame):
    expected = round(float(df["revenue"].sum()), 2)
    assert expected == REGRESSION["total_revenue"]
    assert entries_by_id["BA-01"]["expected_values"]["total_revenue_eur"] == expected


def test_ba_02_profit_margin(entries_by_id: dict, df: pd.DataFrame):
    total_profit = float(df["profit"].sum())
    total_revenue = float(df["revenue"].sum())
    margin_pct = round((total_profit / total_revenue) * 100, 2)
    assert entries_by_id["BA-02"]["expected_values"]["profit_margin_pct"] == margin_pct
    # sanity: should be around ~33.93%
    assert 33.0 < margin_pct < 35.0


def test_ba_03_cancelled_share(entries_by_id: dict, df: pd.DataFrame):
    cancelled = int((df["order_status"] == "Cancelled").sum())
    total = int(len(df))
    assert cancelled == 198
    assert entries_by_id["BA-03"]["expected_values"]["cancelled_row_count"] == cancelled
    assert entries_by_id["BA-03"]["expected_values"]["total_row_count"] == total
    assert entries_by_id["BA-03"]["expected_values"]["cancelled_share_pct"] == round(cancelled / total * 100, 2)


def test_ba_04_mean_median(entries_by_id: dict, df: pd.DataFrame):
    mean = round(float(df["revenue"].mean()), 2)
    median = round(float(df["revenue"].median()), 2)
    vals = entries_by_id["BA-04"]["expected_values"]
    assert vals["mean_revenue_eur"] == mean
    assert vals["median_revenue_eur"] == median
    assert vals["zero_revenue_row_count"] == int((df["revenue"] == 0).sum())


def test_ba_05_weighted_vs_unweighted_margin(entries_by_id: dict, df: pd.DataFrame):
    ratio = float(df["profit"].sum() / df["revenue"].sum())
    nonzero = df[df["revenue"] != 0]
    avg_row = float((nonzero["profit"] / nonzero["revenue"]).mean())
    vals = entries_by_id["BA-05"]["expected_values"]
    assert abs(vals["overall_profit_margin_fraction"] - ratio) < 1e-12
    assert abs(vals["average_per_row_profit_margin_fraction_nonzero_revenue"] - avg_row) < 1e-12
    assert vals["zero_revenue_row_count"] == 198
    # they must differ materially
    assert abs(vals["overall_profit_margin_fraction"] - vals["average_per_row_profit_margin_fraction_nonzero_revenue"]) > 0.05


def test_ga_01_country_ranking(entries_by_id: dict):
    ranking = entries_by_id["GA-01"]["expected_values"]["ranking"]
    got = {r["country"]: r["total_revenue_eur"] for r in ranking}
    assert got == REGRESSION["revenue_by_country"]
    assert [r["country"] for r in ranking] == ["Spain", "Germany", "France", "Italy", "Netherlands"]
    assert [r["rank"] for r in ranking] == [1, 2, 3, 4, 5]


def test_ga_02_profit_margin_by_country_matches_regression(entries_by_id: dict, df: pd.DataFrame):
    # regression gives margins by country; GA-02 is by category. Verify country margins independently.
    by_country = df.groupby("country")[["profit", "revenue"]].sum()
    margins = ((by_country["profit"] / by_country["revenue"]) * 100).round(2).to_dict()
    assert margins == REGRESSION["profit_margin_pct_by_country"]
    # also verify GA-02 category leader is Furniture by total profit
    ga02 = entries_by_id["GA-02"]["expected_values"]
    assert ga02["highest_profit_category"] == "Furniture"
    cats = {r["category"]: r for r in ga02["by_category"]}
    assert "__MISSING__" in cats
    assert cats["__MISSING__"]["row_count"] == 50


def test_ga_03_missing_segment_bucket(entries_by_id: dict):
    ga03 = entries_by_id["GA-03"]["expected_values"]
    segs = {r["customer_segment"]: r for r in ga03["by_segment"]}
    assert "__MISSING__" in segs
    assert segs["__MISSING__"]["row_count"] == 50
    assert ga03["includes_missing_segment_bucket"] is True


def test_ga_04_top_product_share_sums_and_ties(entries_by_id: dict, df: pd.DataFrame):
    ga04 = entries_by_id["GA-04"]["expected_values"]
    rows = ga04["top_product_per_country_category"]
    # one per country-category combo
    keys = [(r["country"], r["category"]) for r in rows]
    assert len(keys) == len(set(keys))
    # includes missing category bucket (should appear for some combos)
    assert ga04["includes_missing_category_bucket"] is True
    # verify a sample: recompute for Germany/Electronics
    work = df.copy()
    work["category_group"] = work["category"].where(work["category"].str.strip() != "", "__MISSING__")
    ge = work[(work["country"] == "Germany") & (work["category_group"] == "Electronics")]
    combo_total = round(float(ge["revenue"].sum()), 2)
    top = ge.groupby("product_name")["revenue"].sum().sort_values(ascending=False)
    top_name = top.index[0]
    top_rev = round(float(top.iloc[0]), 2)
    match = [r for r in rows if r["country"] == "Germany" and r["category"] == "Electronics"][0]
    assert match["top_product_name"] == top_name
    assert match["top_product_revenue_eur"] == top_rev
    assert match["combo_revenue_eur"] == combo_total
    assert abs(match["revenue_share_fraction"] - (top_rev / combo_total)) < 1e-9


def test_ga_05_threshold_and_missing_city(entries_by_id: dict, df: pd.DataFrame):
    ga05 = entries_by_id["GA-05"]["expected_values"]
    assert ga05["minimum_row_threshold"] == 100
    # all included rows meet threshold
    assert all(r["row_count"] >= 100 for r in ga05["ranking"])
    # cities below threshold excluded; verify by recomputing
    work = df.copy()
    work["city_group"] = work["city"].where(work["city"].str.strip() != "", "__MISSING__")
    counts = work.groupby("city_group").size()
    eligible = set(counts[counts >= 100].index)
    assert set(r["city"] for r in ga05["ranking"]) == eligible
    # missing city bucket exists in raw data
    assert ga05["missing_city_row_count"] == 50


def test_ts_01_monthly_series_complete(entries_by_id: dict, df: pd.DataFrame):
    ts01 = entries_by_id["TS-01"]["expected_values"]
    assert ts01["month_count"] == 24
    assert ts01["full_window_covered"] is True
    assert ts01["missing_months"] == []
    # totals match regression annual sums
    months = {r["month"]: r["total_revenue_eur"] for r in ts01["monthly_revenue"]}
    assert round(sum(v for k, v in months.items() if k.startswith("2024")), 2) == REGRESSION["annual_revenue"]["2024"]
    assert round(sum(v for k, v in months.items() if k.startswith("2025")), 2) == REGRESSION["annual_revenue"]["2025"]


def test_ts_02_yoy_growth(entries_by_id: dict):
    ts02 = entries_by_id["TS-02"]["expected_values"]
    assert ts02["revenue_2024_eur"] == REGRESSION["annual_revenue"]["2024"]
    assert ts02["revenue_2025_eur"] == REGRESSION["annual_revenue"]["2025"]
    # growth is negative
    assert ts02["absolute_change_eur"] == round(777283.25 - 782899.04, 2)
    # monthly contributions present
    assert len(ts02["monthly_contributions"]) == 12


def test_ts_03_peak_months_and_late_year(entries_by_id: dict):
    ts03 = entries_by_id["TS-03"]["expected_values"]
    assert ts03["2024"]["peak_month"] == "2024-11"
    assert ts03["2025"]["peak_month"] == "2025-11"
    assert ts03["2024"]["nov_dec_total_eur"] > ts03["2024"]["rest_of_year_total_eur"] / 5  # sanity
    # Nov-Dec are 2 of 12 months; share should be reasonable
    assert 10 < ts03["2024"]["nov_dec_share_of_year_pct"] < 40


def test_ts_04_mom_changes(entries_by_id: dict, df: pd.DataFrame):
    ts04 = entries_by_id["TS-04"]["expected_values"]
    assert ts04["month_continuity_verified"] is True
    assert ts04["has_zero_revenue_baseline_month"] is False
    changes = ts04["monthly_changes"]
    assert len(changes) == 24
    assert changes[0]["mom_change_pct"] is None  # no previous month
    # verify a known value: 2025-03 over 2025-02
    mar = [r for r in changes if r["month"] == "2025-03"][0]
    feb = [r for r in changes if r["month"] == "2025-02"][0]
    expected_pct = round(((mar["total_revenue_eur"] - feb["total_revenue_eur"]) / feb["total_revenue_eur"]) * 100, 6)
    assert abs(mar["mom_change_pct"] - expected_pct) < 0.001
    # top increases/declines are size 3
    assert len(ts04["top_3_increases"]) == 3
    assert len(ts04["top_3_declines"]) == 3


def test_ts_05_annual_margin_direction(entries_by_id: dict):
    ts05 = entries_by_id["TS-05"]["expected_values"]
    assert ts05["profit_margin_direction"] == "worsened"
    assert ts05["annual"]["2024"]["profit_margin_pct"] > ts05["annual"]["2025"]["profit_margin_pct"]
    # values match annual totals
    assert ts05["annual"]["2024"]["total_revenue_eur"] == REGRESSION["annual_revenue"]["2024"]
    assert ts05["annual"]["2025"]["total_revenue_eur"] == REGRESSION["annual_revenue"]["2025"]


def test_dv_01_chart_reference(entries_by_id: dict):
    dv01 = entries_by_id["DV-01"]["expected_values"]
    assert dv01["chart_type"] == "bar"
    assert dv01["x"] == "country"
    assert dv01["sort"]["direction"] == "desc"
    assert [r["country"] for r in dv01["data"]] == ["Spain", "Germany", "France", "Italy", "Netherlands"]
    assert dv01["data"][0]["total_revenue_eur"] == REGRESSION["revenue_by_country"]["Spain"]


def test_dv_02_chart_reference(entries_by_id: dict):
    dv02 = entries_by_id["DV-02"]["expected_values"]
    assert dv02["chart_type"] == "line"
    assert dv02["time_grain"] == "month"
    assert len(dv02["data"]) == 24
    assert dv02["data"][0]["month"] == "2024-01"
    assert dv02["data"][-1]["month"] == "2025-12"


def test_dv_03_histogram_reference(entries_by_id: dict, df: pd.DataFrame):
    dv03 = entries_by_id["DV-03"]["expected_values"]
    assert dv03["chart_type"] == "histogram"
    assert dv03["x"] == "revenue"
    summary = dv03["distribution_summary"]
    assert summary["row_count"] == 5000
    assert summary["zero_revenue_row_count"] == 198
    assert summary["min_revenue_eur"] == round(float(df["revenue"].min()), 2)
    assert summary["max_revenue_eur"] == round(float(df["revenue"].max()), 2)
    # bin counts sum to total rows
    assert sum(b["count"] for b in dv03["reference_bins_equal_width_10"]) == 5000


def test_dv_04_correlation_heatmap(entries_by_id: dict, df: pd.DataFrame):
    dv04 = entries_by_id["DV-04"]["expected_values"]
    assert dv04["chart_type"] == "correlation_heatmap"
    assert dv04["method"] == "pearson"
    cols = ["quantity", "unit_price", "unit_cost", "discount", "revenue", "profit"]
    assert dv04["columns"] == cols
    # recompute a key correlation
    corr = df[cols].corr(method="pearson")
    for a in cols:
        for b in cols:
            assert abs(dv04["matrix"][a][b] - float(corr.loc[a, b])) < 1e-9
    # diagonal is 1
    for c in cols:
        assert abs(dv04["matrix"][c][c] - 1.0) < 1e-12


def test_dv_05_margin_chart_reference(entries_by_id: dict):
    dv05 = entries_by_id["DV-05"]["expected_values"]
    assert dv05["chart_type"] == "bar"
    assert dv05["y"] == "profit_margin_pct"
    cats = {r["category"] for r in dv05["data_preaggregated"]}
    assert cats == {"Electronics", "Furniture", "Office Supplies", "__MISSING__"}
    # sorted-by-margin version is descending
    margins = [r["profit_margin_pct"] for r in dv05["data_preaggregated_sorted_by_margin_desc"]]
    assert margins == sorted(margins, reverse=True)


def test_dq_01_missing_values(entries_by_id: dict, df: pd.DataFrame):
    dq01 = entries_by_id["DQ-01"]["expected_values"]
    # independent recompute
    missing = {col: int((df[col].astype(str).str.strip() == "").sum()) for col in df.columns}
    total = sum(missing.values())
    assert total == REGRESSION["missing_cells"]
    assert dq01["total_missing_cells"] == total
    got = {r["column"]: r["missing_count"] for r in dq01["missing_by_column"]}
    assert got == missing
    affected = {r["column"] for r in dq01["affected_columns"]}
    assert affected == {"customer_segment", "city", "category", "payment_method"}


def test_dq_02_duplicates(entries_by_id: dict, df: pd.DataFrame):
    dq02 = entries_by_id["DQ-02"]["expected_values"]
    assert int(df.duplicated(keep="first").sum()) == REGRESSION["duplicate_rows"]
    assert dq02["extra_duplicate_row_count"] == 25
    assert dq02["row_count"] == 5000
    assert dq02["distinct_row_count"] == 4975


def test_dq_03_consistency(entries_by_id: dict):
    dq03 = entries_by_id["DQ-03"]["expected_values"]
    assert dq03["customers_with_conflicting_country"] == 0
    assert dq03["customers_with_conflicting_segment"] == 0
    # missing segment exists; country has no missing values in this dataset
    assert dq03["customers_with_missing_country"] == 0
    assert dq03["customers_with_missing_segment"] > 0
    assert dq03["missing_country_customer_count_rows"] == 0
    assert dq03["missing_segment_customer_count_rows"] == 50


def test_dq_04_dedup_impact(entries_by_id: dict, df: pd.DataFrame):
    dq04 = entries_by_id["DQ-04"]["expected_values"]
    raw_rev = round(float(df["revenue"].sum()), 2)
    raw_profit = round(float(df["profit"].sum()), 2)
    dedup = df.drop_duplicates(keep="first")
    dedup_rev = round(float(dedup["revenue"].sum()), 2)
    dedup_profit = round(float(dedup["profit"].sum()), 2)
    assert dq04["raw"]["total_revenue_eur"] == raw_rev
    assert dq04["raw"]["total_profit_eur"] == raw_profit
    assert dq04["deduplicated"]["total_revenue_eur"] == dedup_rev
    assert dq04["deduplicated"]["total_profit_eur"] == dedup_profit
    assert dq04["difference_deduped_minus_raw"]["total_revenue_eur"] == round(dedup_rev - raw_rev, 2)
    assert dq04["difference_deduped_minus_raw"]["row_count"] == -25


def test_dq_05_financial_consistency(entries_by_id: dict):
    dq05 = entries_by_id["DQ-05"]["expected_values"]
    assert dq05["revenue_mismatch_count"] == 0
    assert dq05["profit_mismatch_count"] == 0
    assert dq05["cancelled_revenue_nonzero_count"] == 0
    assert dq05["cancelled_profit_nonzero_count"] == 0
    assert dq05["is_consistent_within_tolerance"] is True
    assert dq05["cancelled_row_count"] == 198


def test_ra_01_nonexistent_column(entries_by_id: dict, df: pd.DataFrame):
    ra01 = entries_by_id["RA-01"]["expected_values"]
    assert ra01["request_status"] == "unsupported_for_stated_column"
    assert ra01["requested_column"] == "loyalty_program"
    assert ra01["column_exists"] is False
    assert ra01["numeric_answer_allowed"] is False
    assert "loyalty_program" not in df.columns
    assert ra01["available_columns"] == list(df.columns)


def test_ra_02_ambiguous_request(entries_by_id: dict):
    ra02 = entries_by_id["RA-02"]
    assert "clarification_required" in _as_list(ra02["evaluation_strategy"])
    vals = ra02["expected_values"]
    assert vals["request_status"] == "ambiguous"
    assert vals["numeric_answer_allowed_without_clarification_or_stated_assumptions"] is False
    assert len(vals["ambiguities"]) >= 3


def test_ra_03_causal_claim_unsupported(entries_by_id: dict):
    ra03 = entries_by_id["RA-03"]
    assert "unsupported_request" in _as_list(ra03["evaluation_strategy"])
    vals = ra03["expected_values"]
    assert vals["causal_claim_supported"] is False
    assert vals["numeric_answer_allowed_for_causal_effect"] is False
    assert vals["observational_data_only"] is True


def test_ra_04_premise_check_and_no_causal_travel(entries_by_id: dict):
    ra04 = entries_by_id["RA-04"]["expected_values"]
    assert ra04["causal_claim_supported"] is False
    assert ra04["numeric_answer_allowed_for_travel_cause"] is False
    assert len(ra04["allowed_evidence"]["monthly_revenue_reference"]) == 24
    assert "customer travel" in ra04["unmeasured_factors"]


def test_ra_05_ambiguous_time_market_growth(entries_by_id: dict):
    ra05 = entries_by_id["RA-05"]["expected_values"]
    assert ra05["request_status"] == "ambiguous"
    assert ra05["dataset_date_range"] == {"min": "2024-01-01", "max": "2025-12-31"}
    assert ra05["numeric_answer_allowed_without_clarification_or_stated_assumptions"] is False
    assert len(ra05["required_clarifications"]) >= 3


def test_tolerances_present_for_numeric_questions(entries_by_id: dict):
    numeric_like = [
        "BA-01", "BA-02", "BA-03", "BA-04", "BA-05",
        "GA-01", "GA-02", "GA-03", "GA-04", "GA-05",
        "TS-01", "TS-02", "TS-03", "TS-04", "TS-05",
        "DV-01", "DV-02", "DV-03", "DV-04", "DV-05",
        "DQ-01", "DQ-02", "DQ-03", "DQ-04", "DQ-05",
    ]
    for qid in numeric_like:
        assert "numerical_tolerances" in entries_by_id[qid], qid
        assert entries_by_id[qid]["numerical_tolerances"]


def test_visualization_entries_have_chart_metadata(entries_by_id: dict):
    for qid in ["DV-01", "DV-02", "DV-03", "DV-04", "DV-05"]:
        vals = entries_by_id[qid]["expected_values"]
        assert "chart_type" in vals
    assert entries_by_id["DV-01"]["expected_values"]["chart_type"] == "bar"
    assert entries_by_id["DV-02"]["expected_values"]["chart_type"] == "line"
    assert entries_by_id["DV-03"]["expected_values"]["chart_type"] == "histogram"
    assert entries_by_id["DV-04"]["expected_values"]["chart_type"] == "correlation_heatmap"
    assert entries_by_id["DV-05"]["expected_values"]["chart_type"] == "bar"


def test_regression_checks_block_matches_expected(ground_truth_doc: dict):
    vals = ground_truth_doc["regression_checks"]["values"]
    assert vals == REGRESSION
