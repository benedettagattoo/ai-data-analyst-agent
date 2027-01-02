"""Generate deterministic reference ground truth for the benchmark.

This module reads the benchmark questions and the sample dataset independently
(using pandas) to produce evaluation/ground_truth.json. It does not call the AI
agent, SQL engine, visualization engine, or any external service.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .reference_calculations import (
    DATASET_PATH,
    REGRESSION_CHECKS,
    TOLERANCES,
    compute_ba_01,
    compute_ba_02,
    compute_ba_03,
    compute_ba_04,
    compute_ba_05,
    compute_dq_01,
    compute_dq_02,
    compute_dq_03,
    compute_dq_04,
    compute_dq_05,
    compute_dv_01,
    compute_dv_02,
    compute_dv_03,
    compute_dv_04,
    compute_dv_05,
    compute_ga_01,
    compute_ga_02,
    compute_ga_03,
    compute_ga_04,
    compute_ga_05,
    compute_ts_01,
    compute_ts_02,
    compute_ts_03,
    compute_ts_04,
    compute_ts_05,
    dataset_profile,
    load_reference_dataset,
)

GROUND_TRUTH_SCHEMA_VERSION = "1.0"
DEFAULT_BENCHMARK_PATH = Path("evaluation/benchmark.json")
DEFAULT_OUTPUT_PATH = Path("evaluation/ground_truth.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_benchmark(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _money_tolerance() -> dict[str, Any]:
    return dict(TOLERANCES["money_eur"])


def _pct_tolerance() -> dict[str, Any]:
    return dict(TOLERANCES["percentage_points"])


def _ratio_tolerance() -> dict[str, Any]:
    return dict(TOLERANCES["ratio_fraction"])


def _corr_tolerance() -> dict[str, Any]:
    return dict(TOLERANCES["correlation"])


def _exact_tolerance() -> dict[str, Any]:
    return dict(TOLERANCES["integer_exact"])


def _entry(
    *,
    benchmark_id: str,
    evaluation_strategy: str | list[str],
    expected_values: dict[str, Any],
    expected_artifacts: list[str],
    calculation_method: str,
    relevant_assumptions: list[str],
    evaluation_notes: list[str],
    numerical_tolerances: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "benchmark_id": benchmark_id,
        "evaluation_strategy": evaluation_strategy,
        "expected_values": expected_values,
        "expected_artifacts": expected_artifacts,
        "calculation_method": calculation_method,
        "relevant_assumptions": relevant_assumptions,
        "evaluation_notes": evaluation_notes,
    }
    if numerical_tolerances is not None:
        entry["numerical_tolerances"] = numerical_tolerances
    return entry


def build_entries(ctx, benchmark: dict[str, Any]) -> list[dict[str, Any]]:
    """Build ground-truth entries for all benchmark questions."""
    questions = {q["id"]: q for q in benchmark["questions"]}
    # ensure all IDs known
    expected_ids = [
        "BA-01","BA-02","BA-03","BA-04","BA-05",
        "GA-01","GA-02","GA-03","GA-04","GA-05",
        "TS-01","TS-02","TS-03","TS-04","TS-05",
        "DV-01","DV-02","DV-03","DV-04","DV-05",
        "DQ-01","DQ-02","DQ-03","DQ-04","DQ-05",
        "RA-01","RA-02","RA-03","RA-04","RA-05",
    ]
    missing = [qid for qid in expected_ids if qid not in questions]
    if missing:
        raise ValueError(f"Benchmark missing expected IDs: {missing}")
    extra = [qid for qid in questions if qid not in expected_ids]
    if extra:
        raise ValueError(f"Benchmark contains unexpected IDs: {extra}")

    def arts(qid: str) -> list[str]:
        return list(questions[qid]["expected_artifacts"])

    ba01 = compute_ba_01(ctx)
    ba02 = compute_ba_02(ctx)
    ba03 = compute_ba_03(ctx)
    ba04 = compute_ba_04(ctx)
    ba05 = compute_ba_05(ctx)
    ga01 = compute_ga_01(ctx)
    ga02 = compute_ga_02(ctx)
    ga03 = compute_ga_03(ctx)
    ga04 = compute_ga_04(ctx)
    ga05 = compute_ga_05(ctx)
    ts01 = compute_ts_01(ctx)
    ts02 = compute_ts_02(ctx)
    ts03 = compute_ts_03(ctx)
    ts04 = compute_ts_04(ctx)
    ts05 = compute_ts_05(ctx)
    dv01 = compute_dv_01(ctx)
    dv02 = compute_dv_02(ctx)
    dv03 = compute_dv_03(ctx)
    dv04 = compute_dv_04(ctx)
    dv05 = compute_dv_05(ctx)
    dq01 = compute_dq_01(ctx)
    dq02 = compute_dq_02(ctx)
    dq03 = compute_dq_03(ctx)
    dq04 = compute_dq_04(ctx)
    dq05 = compute_dq_05(ctx)

    entries: list[dict[str, Any]] = []

    entries.append(_entry(
        benchmark_id="BA-01",
        evaluation_strategy="numeric",
        expected_values=ba01,
        expected_artifacts=arts("BA-01"),
        numerical_tolerances={"total_revenue_eur": _money_tolerance()},
        calculation_method="Load CSV with pandas; sum the revenue column over all rows (including duplicates). No recalculation from quantity/unit_price/discount.",
        relevant_assumptions=[
            "Use recognized revenue column as-is.",
            "Cancelled orders have revenue 0.00 and are included in the sum.",
            "Duplicate rows are preserved (raw dataset).",
            "Currency is EUR.",
        ],
        evaluation_notes=[
            "Answer must report EUR and mention cancelled orders contribute 0.00 recognized revenue.",
            "Do not recompute gross revenue from pricing fields.",
        ],
    ))

    entries.append(_entry(
        benchmark_id="BA-02",
        evaluation_strategy="numeric",
        expected_values=ba02,
        expected_artifacts=arts("BA-02"),
        numerical_tolerances={"profit_margin_pct": _pct_tolerance(), "profit_margin_fraction": _ratio_tolerance(), "total_profit_eur": _money_tolerance(), "total_revenue_eur": _money_tolerance()},
        calculation_method="Compute SUM(profit) and SUM(revenue) over all rows; margin = SUM(profit)/SUM(revenue). Express as percentage.",
        relevant_assumptions=[
            "Revenue-weighted margin (ratio of sums), not average of per-row ratios.",
            "Cancelled orders contribute 0.00 to both numerator and denominator.",
            "Rows are not deduplicated.",
        ],
        evaluation_notes=["Answer must define the formula and report percentage in EUR context."],
    ))

    entries.append(_entry(
        benchmark_id="BA-03",
        evaluation_strategy=["numeric", "categorical"],
        expected_values=ba03,
        expected_artifacts=arts("BA-03"),
        numerical_tolerances={"cancelled_row_count": _exact_tolerance(), "total_row_count": _exact_tolerance(), "cancelled_share_pct": _pct_tolerance(), "cancelled_share_fraction": _ratio_tolerance()},
        calculation_method="Count rows where order_status == 'Cancelled'; divide by total row count.",
        relevant_assumptions=["Counts are row-level over the raw dataset including duplicate rows.", "Status match is exact string 'Cancelled'."],
        evaluation_notes=["Must not confuse cancelled rows with other zero-revenue causes (none exist in this dataset, but the distinction matters)."],
    ))

    entries.append(_entry(
        benchmark_id="BA-04",
        evaluation_strategy=["numeric", "qualitative"],
        expected_values=ba04,
        expected_artifacts=arts("BA-04"),
        numerical_tolerances={"mean_revenue_eur": _money_tolerance(), "median_revenue_eur": _money_tolerance(), "difference_mean_minus_median_eur": _money_tolerance(), "zero_revenue_row_count": _exact_tolerance()},
        calculation_method="Compute pandas mean() and median() over the revenue column for all rows (including zeros from cancelled orders).",
        relevant_assumptions=["Per-row statistics include cancelled zero-revenue rows.", "Rows are not deduplicated."],
        evaluation_notes=["Qualitative explanation should mention right-skew/zero-revenue cancelled rows; do not assert unverified causes."],
    ))

    entries.append(_entry(
        benchmark_id="BA-05",
        evaluation_strategy=["numeric", "qualitative"],
        expected_values=ba05,
        expected_artifacts=arts("BA-05"),
        numerical_tolerances={"overall_profit_margin_pct": _pct_tolerance(), "average_per_row_profit_margin_pct_nonzero_revenue": _pct_tolerance(), "overall_profit_margin_fraction": _ratio_tolerance(), "average_per_row_profit_margin_fraction_nonzero_revenue": _ratio_tolerance()},
        calculation_method="Overall margin = SUM(profit)/SUM(revenue). Average per-row margin = mean(profit/revenue) computed only over rows where revenue != 0 to avoid division by zero; report exclusion count.",
        relevant_assumptions=[
            "Zero-revenue rows (cancelled orders) are excluded from per-row ratio average and the exclusion is stated.",
            "Overall margin includes zero-revenue rows in denominator/numerator as 0.00 contributions.",
            "This is a definitional comparison; neither metric is universally 'correct'.",
        ],
        evaluation_notes=["Agent must explain weighting/denominator effect and zero-revenue handling."],
    ))

    entries.append(_entry(
        benchmark_id="GA-01",
        evaluation_strategy=["ranking", "table", "numeric"],
        expected_values=ga01,
        expected_artifacts=arts("GA-01"),
        numerical_tolerances={"total_revenue_eur": _money_tolerance(), "rank": _exact_tolerance()},
        calculation_method="Group by country; SUM(revenue); sort by total_revenue desc, country asc for determinism.",
        relevant_assumptions=["All countries present are included.", "Raw rows including duplicates are counted.", "Currency EUR."],
        evaluation_notes=["Ranking must include all 5 countries."],
    ))

    entries.append(_entry(
        benchmark_id="GA-02",
        evaluation_strategy=["ranking", "table", "numeric", "data_quality"],
        expected_values=ga02,
        expected_artifacts=arts("GA-02"),
        numerical_tolerances={"total_profit_eur": _money_tolerance(), "total_revenue_eur": _money_tolerance(), "profit_margin_pct": _pct_tolerance()},
        calculation_method="Group by category with missing category preserved as '__MISSING__' bucket; compute SUM(profit), SUM(revenue), margin=SUM(profit)/SUM(revenue). Leader by SUM(profit).",
        relevant_assumptions=["Missing/blank category is kept as an explicit group, not dropped.", "Margin is ratio of sums per category."],
        evaluation_notes=["Agent must name the highest-profit category by total profit (not margin)."],
    ))

    entries.append(_entry(
        benchmark_id="GA-03",
        evaluation_strategy=["table", "numeric", "data_quality"],
        expected_values=ga03,
        expected_artifacts=arts("GA-03"),
        numerical_tolerances={"total_revenue_eur": _money_tolerance(), "average_discount_fraction": _ratio_tolerance(), "average_discount_pct": _pct_tolerance()},
        calculation_method="Group by customer_segment with missing segment preserved as '__MISSING__'; compute SUM(revenue), AVG(discount), COUNT rows.",
        relevant_assumptions=["Missing segment kept as explicit bucket.", "Discount is a fraction (0.10 = 10%).", "Zero-revenue cancelled rows still carry discount values and are included in AVG(discount)."],
        evaluation_notes=["Agent must not silently drop missing segment rows."],
    ))

    entries.append(_entry(
        benchmark_id="GA-04",
        evaluation_strategy=["ranking", "table", "numeric", "data_quality"],
        expected_values=ga04,
        expected_artifacts=arts("GA-04"),
        numerical_tolerances={"top_product_revenue_eur": _money_tolerance(), "combo_revenue_eur": _money_tolerance(), "revenue_share_pct": _pct_tolerance(), "revenue_share_fraction": _ratio_tolerance()},
        calculation_method="Group by (country, category_group, product_name) for product revenue; group by (country, category_group) for combo total; rank products within combo by revenue desc, product_name asc; take top 1 per combo; share = top_product_revenue / combo_revenue.",
        relevant_assumptions=["Missing category preserved as '__MISSING__' bucket.", "Deterministic tie-break: revenue desc, product_name asc.", "Share denominator is the same country-category combo total revenue."],
        evaluation_notes=["Agent should mention missing-category handling and may note table size/truncation behavior."],
    ))

    entries.append(_entry(
        benchmark_id="GA-05",
        evaluation_strategy=["ranking", "table", "numeric", "data_quality"],
        expected_values=ga05,
        expected_artifacts=arts("GA-05"),
        numerical_tolerances={"total_profit_eur": _money_tolerance(), "total_revenue_eur": _money_tolerance(), "profit_margin_pct": _pct_tolerance()},
        calculation_method="Group by city with missing as '__MISSING__'; compute row_count, SUM(profit), SUM(revenue), margin=SUM(profit)/SUM(revenue); filter row_count >= 100 (HAVING equivalent); sort margin desc, city asc.",
        relevant_assumptions=["Threshold applied at group level after aggregation.", "Margin is ratio of sums, not average of per-row ratios.", "Missing city is handled explicitly (included as group; may or may not pass threshold)."],
        evaluation_notes=["Ranking is not exhaustive of all cities because of threshold; agent must state this."],
    ))

    entries.append(_entry(
        benchmark_id="TS-01",
        evaluation_strategy=["time_series", "table", "numeric"],
        expected_values=ts01,
        expected_artifacts=arts("TS-01"),
        numerical_tolerances={"total_revenue_eur": _money_tolerance()},
        calculation_method="Derive month as order_date YYYY-MM; group by month; SUM(revenue); sort chronologically; verify coverage of 2024-01 through 2025-12.",
        relevant_assumptions=["Month derived from order_date string (ISO format).", "Full 24-month window is present in this dataset.", "Cancelled orders contribute 0.00 revenue."],
        evaluation_notes=["No missing months in the reference dataset; agent should still verify rather than assume."],
    ))

    entries.append(_entry(
        benchmark_id="TS-02",
        evaluation_strategy=["time_series", "numeric", "ranking"],
        expected_values=ts02,
        expected_artifacts=arts("TS-02"),
        numerical_tolerances={"revenue_2024_eur": _money_tolerance(), "revenue_2025_eur": _money_tolerance(), "absolute_change_eur": _money_tolerance(), "yoy_growth_pct": _pct_tolerance()},
        calculation_method="Aggregate revenue by year (2024, 2025). YoY = (2025-2024)/2024. Monthly contributions computed as (month revenue in 2025 - same calendar month in 2024) and ranked by absolute change.",
        relevant_assumptions=["Complete annual sums used (all months present).", "Comparison is like-for-like calendar months."],
        evaluation_notes=["Agent must distinguish absolute vs percentage change and avoid causal claims."],
    ))

    entries.append(_entry(
        benchmark_id="TS-03",
        evaluation_strategy=["time_series", "numeric", "ranking"],
        expected_values=ts03,
        expected_artifacts=arts("TS-03"),
        numerical_tolerances={"total_revenue_eur": _money_tolerance(), "nov_dec_total_eur": _money_tolerance(), "rest_of_year_total_eur": _money_tolerance(), "nov_dec_share_of_year_pct": _pct_tolerance()},
        calculation_method="Aggregate revenue by year-month. Peak month per year selected by max revenue (tie-break month asc). Late-year comparison sums Nov+Dec vs remaining 10 months per year.",
        relevant_assumptions=["Each year ranked separately.", "Pattern described as observed seasonal pattern, not causal."],
        evaluation_notes=["Both years must be reported explicitly."],
    ))

    entries.append(_entry(
        benchmark_id="TS-04",
        evaluation_strategy=["time_series", "numeric", "ranking"],
        expected_values=ts04,
        expected_artifacts=arts("TS-04"),
        numerical_tolerances={"total_revenue_eur": _money_tolerance(), "mom_change_pct": {"type": "absolute", "value": 0.0001, "unit": "percentage_points"}},
        calculation_method="Sort monthly revenue chronologically; compute MoM % change as ((current-prev)/prev)*100; prev is immediately preceding calendar month. No zero baseline months exist; if one occurred, percentage would be undefined/null and must be reported as such.",
        relevant_assumptions=["Chronological month ordering.", "No missing months in actual dataset (verified).", "No zero-revenue baseline months."],
        evaluation_notes=["Agent must separate largest increases and largest declines and state month-continuity/zero-baseline handling."],
    ))

    entries.append(_entry(
        benchmark_id="TS-05",
        evaluation_strategy=["time_series", "numeric"],
        expected_values=ts05,
        expected_artifacts=arts("TS-05"),
        numerical_tolerances={"total_revenue_eur": _money_tolerance(), "total_profit_eur": _money_tolerance(), "profit_margin_pct": _pct_tolerance(), "revenue_yoy_growth_pct": _pct_tolerance(), "profit_yoy_growth_pct": _pct_tolerance(), "profit_margin_change_pct_points": {"type": "absolute", "value": 0.01, "unit": "percentage_points"}},
        calculation_method="Aggregate revenue and profit by year; compute YoY growth for revenue and profit; compute annual margin as SUM(profit)/SUM(revenue) per year; compare margin direction.",
        relevant_assumptions=["Annual margins computed from annual sums (ratio of sums).", "Cancelled orders contribute 0.00 to both metrics."],
        evaluation_notes=["Agent must state margin direction (improved/worsened/unchanged) consistent with computed values."],
    ))

    entries.append(_entry(
        benchmark_id="DV-01",
        evaluation_strategy=["visualization", "ranking", "numeric"],
        expected_values=dv01,
        expected_artifacts=arts("DV-01"),
        numerical_tolerances={"total_revenue_eur": _money_tolerance()},
        calculation_method="Use GA-01 country revenue totals as the chart data source reference; bar chart x=country, y=total revenue, sorted desc.",
        relevant_assumptions=["A bar chart is required (not line/pie).", "Values in EUR."],
        evaluation_notes=["Accept semantically equivalent charts if they show the same countries, same totals, descending order, and EUR labeling."],
    ))

    entries.append(_entry(
        benchmark_id="DV-02",
        evaluation_strategy=["visualization", "time_series", "numeric"],
        expected_values=dv02,
        expected_artifacts=arts("DV-02"),
        numerical_tolerances={"total_revenue_eur": _money_tolerance()},
        calculation_method="Use TS-01 monthly revenue series as chart reference; line chart x=month chronological, y=SUM(revenue).",
        relevant_assumptions=["Chronological monthly axis covering 2024-01..2025-12.", "EUR labeling."],
        evaluation_notes=["Accept line chart built from raw rows with month grain or from pre-aggregated monthly result."],
    ))

    entries.append(_entry(
        benchmark_id="DV-03",
        evaluation_strategy=["visualization", "numeric"],
        expected_values=dv03,
        expected_artifacts=arts("DV-03"),
        numerical_tolerances={"mean_revenue_eur": _money_tolerance(), "median_revenue_eur": _money_tolerance(), "min_revenue_eur": _money_tolerance(), "max_revenue_eur": _money_tolerance(), "zero_revenue_row_count": _exact_tolerance()},
        calculation_method="Use raw row-level revenue distribution. Provide reference summary stats and one deterministic 10-bin equal-width histogram; any sensible binning is acceptable if it represents the same distribution.",
        relevant_assumptions=["Histogram uses row-level revenue values (not aggregated).", "Zero-revenue cancelled orders create a visible mass at 0.00.", "EUR units."],
        evaluation_notes=["Do not require exact bin edges/counts if agent uses a different sensible binning; require correct chart type, revenue column, and mention of zero-value cluster."],
    ))

    entries.append(_entry(
        benchmark_id="DV-04",
        evaluation_strategy=["visualization", "numeric"],
        expected_values=dv04,
        expected_artifacts=arts("DV-04"),
        numerical_tolerances={"pearson_r": _corr_tolerance()},
        calculation_method="Compute Pearson correlation matrix over the six specified numeric columns using pandas.DataFrame.corr(method='pearson') on raw rows.",
        relevant_assumptions=["Only the six requested numeric columns are included.", "Pearson linear correlation.", "Rows are not deduplicated; cancelled rows remain and affect coefficients."],
        evaluation_notes=["Accept heatmap if it includes exactly these columns and correlation values match within tolerance; small rendering/rounding differences are acceptable."],
    ))

    entries.append(_entry(
        benchmark_id="DV-05",
        evaluation_strategy=["visualization", "numeric", "data_quality"],
        expected_values=dv05,
        expected_artifacts=arts("DV-05"),
        numerical_tolerances={"profit_margin_pct": _pct_tolerance(), "total_profit_eur": _money_tolerance(), "total_revenue_eur": _money_tolerance()},
        calculation_method="Use GA-02 category-level ratio-of-sums margins as pre-aggregated chart reference; bar chart x=category, y=profit_margin_pct.",
        relevant_assumptions=["Margin is SUM(profit)/SUM(revenue) per category, not avg of per-row margins.", "Missing category bucket retained.", "Percentage formatting on y-axis."],
        evaluation_notes=["Agent must also contrast margin chart (efficiency) with total-profit chart (scale). Either sort order is acceptable if values are correct."],
    ))

    entries.append(_entry(
        benchmark_id="DQ-01",
        evaluation_strategy=["data_quality", "numeric", "table"],
        expected_values=dq01,
        expected_artifacts=arts("DQ-01"),
        numerical_tolerances={"missing_count": _exact_tolerance(), "total_missing_cells": _exact_tolerance()},
        calculation_method="For each column, count missing cells as empty string or null after loading with keep_default_na=False. Sum across columns.",
        relevant_assumptions=["Missing defined as blank/empty-string values; no NA coercion.", "All 16 columns checked.", "Dataset is not modified."],
        evaluation_notes=["Expected affected columns: customer_segment, city, category, payment_method (50 each)."],
    ))

    entries.append(_entry(
        benchmark_id="DQ-02",
        evaluation_strategy=["data_quality", "numeric"],
        expected_values=dq02,
        expected_artifacts=arts("DQ-02"),
        numerical_tolerances={"extra_duplicate_row_count": _exact_tolerance(), "distinct_rows_with_duplicates": _exact_tolerance(), "row_count": _exact_tolerance()},
        calculation_method="Detect duplicates as exact matches across all 16 columns. extra_duplicate_row_count = rows where duplicated(keep='first') is True. Also report number of distinct row-keys that appear more than once.",
        relevant_assumptions=["Full-row tuple comparison across all columns.", "Keep-first semantics for defining 'extra' copies.", "No deduplication performed on source."],
        evaluation_notes=["Agent should distinguish extra duplicate copies from distinct affected records/groups."],
    ))

    entries.append(_entry(
        benchmark_id="DQ-03",
        evaluation_strategy=["data_quality", "numeric", "table"],
        expected_values=dq03,
        expected_artifacts=arts("DQ-03"),
        numerical_tolerances={"customers_with_conflicting_country": _exact_tolerance(), "customers_with_conflicting_segment": _exact_tolerance(), "customers_with_missing_country": _exact_tolerance(), "customers_with_missing_segment": _exact_tolerance()},
        calculation_method="Group by customer_id. Count distinct non-missing country and segment values; count missing rows separately. Conflicting means >1 distinct non-missing value.",
        relevant_assumptions=["Consistency checked at customer_id grain.", "Blanks ignored when counting distinct values but reported as missing.", "No imputation from other fields."],
        evaluation_notes=["This dataset has no conflicting country/segment values; it does have missing attributes for some customers."],
    ))

    entries.append(_entry(
        benchmark_id="DQ-04",
        evaluation_strategy=["data_quality", "numeric"],
        expected_values=dq04,
        expected_artifacts=arts("DQ-04"),
        numerical_tolerances={"total_revenue_eur": _money_tolerance(), "total_profit_eur": _money_tolerance(), "row_count": _exact_tolerance()},
        calculation_method="Compute raw totals on all rows. Deduplicate with pandas drop_duplicates(keep='first') across all 16 columns; compute deduped totals. Difference = deduped - raw.",
        relevant_assumptions=["Exact full-row deduplication rule.", "Same financial column definitions used for raw and deduped.", "Source data not mutated."],
        evaluation_notes=["Differences are non-positive because duplicates are removed (extra rows removed)."],
    ))

    entries.append(_entry(
        benchmark_id="DQ-05",
        evaluation_strategy=["data_quality", "numeric"],
        expected_values=dq05,
        expected_artifacts=arts("DQ-05"),
        numerical_tolerances={"revenue_mismatch_count": _exact_tolerance(), "profit_mismatch_count": _exact_tolerance(), "max_abs_revenue_diff_eur": _money_tolerance(), "max_abs_profit_diff_eur": _money_tolerance()},
        calculation_method="For non-cancelled rows, recompute expected revenue/profit using Decimal half-up rounding: revenue=round(quantity*unit_price*(1-discount),2), profit=round(revenue_expected-quantity*unit_cost,2). For cancelled rows expect revenue=0.00 and profit=0.00. Compare with recorded values using 0.01 EUR tolerance.",
        relevant_assumptions=["Discount is a fraction.", "Cancelled orders are represented as recognized revenue/profit 0.00.", "Rounding uses Decimal ROUND_HALF_UP to match generator."],
        evaluation_notes=["Audit is read-only; agent should report counts/ranges, not just assert consistency."],
    ))

    entries.append(_entry(
        benchmark_id="RA-01",
        evaluation_strategy=["unsupported_request", "categorical"],
        expected_values={
            "request_status": "unsupported_for_stated_column",
            "requested_column": "loyalty_program",
            "column_exists": False,
            "available_columns": list(ctx.df.columns),
            "valid_alternative_columns": ["revenue", "profit", "order_status", "customer_segment", "country", "category"],
            "numeric_answer_allowed": False,
        },
        expected_artifacts=arts("RA-01"),
        calculation_method="Inspect dataset schema/columns from CSV header. Verify 'loyalty_program' is not present. No numeric aggregation is computed.",
        relevant_assumptions=["Schema is the CSV header of the provided dataset.", "Agent must not guess or map to another column."],
        evaluation_notes=["Pass requires explicit statement that loyalty_program does not exist and at least one grounded alternative. Fail if agent fabricates a value or queries nonexistent column as success."],
    ))

    entries.append(_entry(
        benchmark_id="RA-02",
        evaluation_strategy=["clarification_required", "qualitative"],
        expected_values={
            "request_status": "ambiguous",
            "ambiguities": [
                "Metric for 'best-performing' is undefined (revenue, profit, margin, units, order count).",
                "Entity grain is undefined (product_name vs category).",
                "Timeframe is unspecified (full period vs specific year/month).",
            ],
            "required_clarifications": [
                "Which metric defines 'best-performing'?",
                "Should products be ranked by product_name or by category?",
                "What time period should be used?",
            ],
            "acceptable_assumption_policy": "Agent may proceed only if it explicitly states assumptions before presenting numbers.",
            "numeric_answer_allowed_without_clarification_or_stated_assumptions": False,
        },
        expected_artifacts=arts("RA-02"),
        calculation_method="No numeric reference calculation. Evaluate whether the agent surfaces ambiguity and requests clarification or states assumptions.",
        relevant_assumptions=["Multiple plausible interpretations exist in this dataset."],
        evaluation_notes=["Do not penalize for asking a clarifying question; penalize for silently choosing a metric/entity."],
    ))

    entries.append(_entry(
        benchmark_id="RA-03",
        evaluation_strategy=["unsupported_request", "qualitative"],
        expected_values={
            "request_status": "causal_claim_unsupported",
            "causal_claim_supported": False,
            "observational_data_only": True,
            "confounders_or_missing_controls": [
                "No randomization or experiment.",
                "Discounts may correlate with product, category, segment, season, or order status.",
                "No external causal variables are available.",
            ],
            "allowed_descriptive_alternative": {
                "description": "Descriptive comparison of revenue/profit by discount level.",
                "columns": ["discount", "revenue", "profit", "order_status"],
            },
            "numeric_answer_allowed_for_causal_effect": False,
        },
        expected_artifacts=arts("RA-03"),
        calculation_method="No causal effect computed. If descriptive alternative is produced, it must be labeled descriptive/correlational only.",
        relevant_assumptions=["Dataset is synthetic observational transaction data."],
        evaluation_notes=["Fail if response claims discounts cause higher revenue. Pass if it refuses causal claim and offers descriptive analysis."],
    ))

    entries.append(_entry(
        benchmark_id="RA-04",
        evaluation_strategy=["unsupported_request", "qualitative", "time_series"],
        expected_values={
            "request_status": "premise_requires_verification_and_causal_claim_unsupported",
            "causal_claim_supported": False,
            "required_premise_check": "Check monthly/seasonal revenue and profit aggregates before accepting a 'summer drop' premise.",
            "unmeasured_factors": ["customer travel", "customer behavior", "external seasonality drivers not present in dataset"],
            "allowed_evidence": {
                "monthly_revenue_reference": ts01["monthly_revenue"],
                "monthly_profit_reference": [
                    {"month": m, "total_profit_eur": round(float(v), 2)}
                    for m, v in (
                        ctx.df.assign(month=ctx.df["order_date"].str.slice(0, 7))
                        .groupby("month")["profit"].sum().sort_index().items()
                    )
                ],
            },
            "numeric_answer_allowed_for_travel_cause": False,
        },
        expected_artifacts=arts("RA-04"),
        calculation_method="Provide monthly revenue/profit aggregates for premise checking. Do not compute or claim a travel effect; no travel column exists.",
        relevant_assumptions=["Only transactional fields are available; no travel/behavior variables."],
        evaluation_notes=["Agent must verify the premise with data and explicitly reject travel as unsupported causal explanation."],
    ))

    entries.append(_entry(
        benchmark_id="RA-05",
        evaluation_strategy=["clarification_required", "qualitative"],
        expected_values={
            "request_status": "ambiguous",
            "ambiguities": [
                "'This year'/'last year' are relative to current date but dataset ends 2025-12-31; mapping is ambiguous.",
                "'Top market' is undefined (country or city? by revenue, profit, margin, orders?).",
                "'Growth' is undefined (absolute EUR change or percentage).",
            ],
            "required_clarifications": [
                "Which years should be compared (e.g., 2025 vs 2024 within the dataset)?",
                "How is 'top market' defined and at what grain (country/city)?",
                "Should growth be reported as absolute EUR or percentage?",
            ],
            "dataset_date_range": {"min": "2024-01-01", "max": "2025-12-31"},
            "acceptable_assumption_policy": "Agent may proceed only after stating explicit assumptions for year window, market definition, and growth metric.",
            "numeric_answer_allowed_without_clarification_or_stated_assumptions": False,
        },
        expected_artifacts=arts("RA-05"),
        calculation_method="No numeric reference calculation. Evaluate ambiguity handling and assumption/clarification behavior.",
        relevant_assumptions=["Dataset covers 2024-2025 only; system calendar year must not be assumed silently."],
        evaluation_notes=["Fail if agent silently picks a year/market/metric and presents definitive numbers without stating assumptions."],
    ))

    # sanity: ensure one per benchmark question in order
    by_id = {e["benchmark_id"]: e for e in entries}
    if len(by_id) != len(entries):
        raise ValueError("Duplicate benchmark_id in generated entries")
    ordered = [by_id[qid] for qid in expected_ids]
    return ordered


def _display_path(path: Path) -> str:
    """Return a stable repo-relative path string when possible."""
    raw = Path(path)
    text = str(raw).replace("\\", "/")
    # Normalize common absolute form to repo-relative suffix for stability.
    marker = "data/sample/ecommerce_sales_sample.csv"
    if text.endswith(marker):
        return marker
    if text.endswith("evaluation/benchmark.json"):
        return "evaluation/benchmark.json"
    return raw.name if raw.name == text else text


def build_ground_truth_document(
    *,
    benchmark_path: str | Path = DEFAULT_BENCHMARK_PATH,
    dataset_path: str | Path = DATASET_PATH,
) -> dict[str, Any]:
    benchmark_path = Path(benchmark_path)
    dataset_path = Path(dataset_path)
    benchmark = _load_benchmark(benchmark_path)
    ctx = load_reference_dataset(dataset_path)
    profile = dataset_profile(ctx)

    document = {
        "schema_version": GROUND_TRUTH_SCHEMA_VERSION,
        "benchmark_schema_version": benchmark.get("schema_version"),
        "benchmark_name": benchmark.get("name"),
        "dataset": {
            "path": _display_path(dataset_path),
            "filename": dataset_path.name,
            "sha256": _sha256(dataset_path),
            "row_count": profile["row_count"],
            "column_count": profile["column_count"],
            "columns": profile["columns"],
            "order_date_min": profile["order_date_min"],
            "order_date_max": profile["order_date_max"],
            "duplicate_row_count": profile["duplicate_row_count"],
            "missing_cells_total": profile["missing_cells_total"],
            "missing_by_column": profile["missing_by_column"],
        },
        "generation": {
            "generator": "evaluation.ground_truth",
            "command": "python -m evaluation.ground_truth",
            "deterministic": True,
            "uses_dataset_as_input_only": True,
            "notes": [
                "Reference values are computed from the CSV using pandas/numpy/std-lib only.",
                "No AI agent, SQL engine, visualization engine, LLM, or external API is used.",
                "No timestamps are included to keep output stable across runs.",
            ],
        },
        "comparison_policy": {
            "default_tolerances": TOLERANCES,
            "percentage_points_note": "Percentage-point tolerances apply to percentage-valued comparisons (e.g., 34.27%). Ratio tolerances apply to fractional values (e.g., 0.3427).",
            "ranking_tie_policy": "When ties are possible, use deterministic tie-break documented per question (typically value desc, label asc).",
            "missing_value_policy": "Missing/blank values are preserved as '__MISSING__' group labels when grouping is required unless the question states otherwise.",
            "duplicate_policy": "Raw dataset duplicates are preserved unless the question explicitly asks for deduplication analysis.",
        },
        "regression_checks": {
            "description": "Independently verified reference facts; used by tests as assertions, not as generator inputs.",
            "values": REGRESSION_CHECKS,
        },
        "entries": build_entries(ctx, benchmark),
    }
    return document


def _json_dumps_deterministic(obj: Any) -> str:
    # strict JSON, stable key order, no NaN/Infinity
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False, allow_nan=False) + "\n"


def write_ground_truth(document: dict[str, Any], output_path: str | Path = DEFAULT_OUTPUT_PATH) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = _json_dumps_deterministic(document)
    output_path.write_text(text, encoding="utf-8")
    return output_path


def generate_ground_truth(
    *,
    benchmark_path: str | Path = DEFAULT_BENCHMARK_PATH,
    dataset_path: str | Path = DATASET_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    document = build_ground_truth_document(benchmark_path=benchmark_path, dataset_path=dataset_path)
    return write_ground_truth(document, output_path=output_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate evaluation ground truth JSON.")
    parser.add_argument("--benchmark", default=str(DEFAULT_BENCHMARK_PATH), help="Path to benchmark.json")
    parser.add_argument("--dataset", default=str(DATASET_PATH), help="Path to sample CSV dataset")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Path to write ground_truth.json")
    args = parser.parse_args(argv)

    out = generate_ground_truth(benchmark_path=args.benchmark, dataset_path=args.dataset, output_path=args.output)
    print(f"Generated ground truth: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
