"""Independent reference calculations for the evaluation benchmark.

These calculations use only pandas/numpy/Python standard library and read the
sample dataset directly. They must not import or depend on the AI agent, SQL
engine, visualization engine, or any external service.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATASET_PATH = Path("data/sample/ecommerce_sales_sample.csv")
MISSING_SENTINEL = "__MISSING__"
CURRENCY = "EUR"
DATE_START = "2024-01-01"
DATE_END = "2025-12-31"

# Explicit comparison tolerances used by the evaluation layer.
TOLERANCES: dict[str, Any] = {
    "integer_exact": {"type": "exact", "decimals": 0},
    "money_eur": {"type": "absolute", "value": 0.01, "unit": "EUR"},
    "ratio_fraction": {"type": "absolute", "value": 0.0001, "unit": "fraction"},
    "percentage_points": {
        "type": "absolute",
        "value": 0.01,
        "unit": "percentage_points",
        "note": "Applied after rounding percentages to two decimals unless raw values are compared.",
    },
    "correlation": {"type": "absolute", "value": 0.0001, "unit": "pearson_r"},
    "count_difference": {"type": "exact", "decimals": 0},
}

# Regression checks (independently verified; never used as generator inputs).
REGRESSION_CHECKS = {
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


@dataclass(frozen=True)
class ReferenceContext:
    """Loaded dataset and common derived views."""

    df: pd.DataFrame
    dataset_path: Path


def round_half_up(value: float | int | Decimal, decimals: int = 2) -> float:
    """Round using Decimal half-up to avoid binary float surprises in reports."""
    quant = Decimal("1").scaleb(-decimals)  # 10^-decimals
    decimal_value = value if isinstance(value, Decimal) else Decimal(str(value))
    return float(decimal_value.quantize(quant, rounding=ROUND_HALF_UP))


def round_money(value: float | int | Decimal) -> float:
    return round_half_up(value, 2)


def round_pct_from_fraction(value: float, decimals: int = 2) -> float:
    """Convert a fraction to percentage points and round half-up."""
    return round_half_up(value * 100, decimals)


def load_reference_dataset(path: str | Path = DATASET_PATH) -> ReferenceContext:
    """Load the CSV with stable dtypes and no NA coercion beyond empty strings."""
    dataset_path = Path(path)
    df = pd.read_csv(
        dataset_path,
        keep_default_na=False,
        na_filter=False,
        dtype={
            "order_id": "int64",
            "order_date": "string",
            "customer_id": "string",
            "customer_segment": "string",
            "country": "string",
            "city": "string",
            "category": "string",
            "product_name": "string",
            "quantity": "int64",
            "unit_price": "float64",
            "unit_cost": "float64",
            "discount": "float64",
            "revenue": "float64",
            "profit": "float64",
            "payment_method": "string",
            "order_status": "string",
        },
    )
    return ReferenceContext(df=df, dataset_path=dataset_path)


def _is_missing(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").str.strip().eq("")


def _group_label(value: Any) -> str:
    if value is None:
        return MISSING_SENTINEL
    if isinstance(value, str) and value.strip() == "":
        return MISSING_SENTINEL
    if pd.isna(value):
        return MISSING_SENTINEL
    return str(value)


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def _series_or_zero(df: pd.DataFrame, mask: pd.Series, column: str) -> pd.Series:
    return df.loc[mask, column]


def _monthly_revenue(df: pd.DataFrame) -> pd.Series:
    monthly = (
        df.assign(month=df["order_date"].str.slice(0, 7))
        .groupby("month", as_index=True)["revenue"]
        .sum()
        .sort_index()
    )
    return monthly


def _annual_totals(df: pd.DataFrame) -> pd.DataFrame:
    annual = (
        df.assign(year=df["order_date"].str.slice(0, 4))
        .groupby("year", as_index=True)
        .agg(revenue=("revenue", "sum"), profit=("profit", "sum"), rows=("order_id", "size"))
        .sort_index()
    )
    annual["profit_margin"] = annual["profit"] / annual["revenue"]
    return annual


def dataset_profile(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    missing_by_column = {col: int(_is_missing(df[col]).sum()) for col in df.columns}
    return {
        "dataset_path": str(ctx.dataset_path).replace("\\", "/"),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "duplicate_row_count": int(df.duplicated(keep="first").sum()),
        "missing_cells_total": int(sum(missing_by_column.values())),
        "missing_by_column": missing_by_column,
        "order_date_min": str(df["order_date"].min()),
        "order_date_max": str(df["order_date"].max()),
    }


def compute_ba_01(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    total = float(df["revenue"].sum())
    cancelled_total = float(df.loc[df["order_status"] == "Cancelled", "revenue"].sum())
    return {
        "total_revenue_eur": round_money(total),
        "total_revenue_eur_raw": total,
        "cancelled_revenue_eur": round_money(cancelled_total),
        "row_count": int(len(df)),
    }


def compute_ba_02(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    total_profit = float(df["profit"].sum())
    total_revenue = float(df["revenue"].sum())
    margin = _safe_ratio(total_profit, total_revenue)
    return {
        "total_profit_eur": round_money(total_profit),
        "total_revenue_eur": round_money(total_revenue),
        "profit_margin_fraction": margin,
        "profit_margin_pct": round_pct_from_fraction(margin) if margin is not None else None,
        "definition": "SUM(profit) / SUM(revenue) over all rows; cancelled orders contribute 0.00 to both.",
    }


def compute_ba_03(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    total_rows = int(len(df))
    cancelled_rows = int((df["order_status"] == "Cancelled").sum())
    share = cancelled_rows / total_rows
    return {
        "cancelled_row_count": cancelled_rows,
        "total_row_count": total_rows,
        "cancelled_share_fraction": share,
        "cancelled_share_pct": round_pct_from_fraction(share),
        "status_filter": "order_status == 'Cancelled'",
    }


def compute_ba_04(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    mean_revenue = float(df["revenue"].mean())
    median_revenue = float(df["revenue"].median())
    zero_revenue_rows = int((df["revenue"] == 0).sum())
    return {
        "mean_revenue_eur": round_money(mean_revenue),
        "mean_revenue_eur_raw": mean_revenue,
        "median_revenue_eur": round_money(median_revenue),
        "median_revenue_eur_raw": median_revenue,
        "zero_revenue_row_count": zero_revenue_rows,
        "row_count": int(len(df)),
        "difference_mean_minus_median_eur": round_money(mean_revenue - median_revenue),
    }


def compute_ba_05(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    total_profit = float(df["profit"].sum())
    total_revenue = float(df["revenue"].sum())
    ratio_of_sums = _safe_ratio(total_profit, total_revenue)
    nonzero = df[df["revenue"] != 0].copy()
    per_row_margin = nonzero["profit"] / nonzero["revenue"]
    avg_per_row_margin = float(per_row_margin.mean())
    zero_revenue_rows = int((df["revenue"] == 0).sum())
    return {
        "overall_profit_margin_fraction": ratio_of_sums,
        "overall_profit_margin_pct": round_pct_from_fraction(ratio_of_sums),
        "average_per_row_profit_margin_fraction_nonzero_revenue": avg_per_row_margin,
        "average_per_row_profit_margin_pct_nonzero_revenue": round_pct_from_fraction(avg_per_row_margin),
        "nonzero_revenue_row_count": int(len(nonzero)),
        "zero_revenue_row_count": zero_revenue_rows,
        "excluded_zero_revenue_rows_from_per_row_average": zero_revenue_rows,
        "total_profit_eur": round_money(total_profit),
        "total_revenue_eur": round_money(total_revenue),
    }


def compute_ga_01(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    grouped = (
        df.groupby("country", dropna=False, as_index=False)
        .agg(total_revenue_eur=("revenue", "sum"), row_count=("order_id", "size"))
    )
    grouped["total_revenue_eur"] = grouped["total_revenue_eur"].map(round_money)
    grouped = grouped.sort_values(["total_revenue_eur", "country"], ascending=[False, True]).reset_index(drop=True)
    grouped["rank"] = np.arange(1, len(grouped) + 1)
    records = grouped[["rank", "country", "total_revenue_eur", "row_count"]].to_dict(orient="records")
    return {"ranking": records, "country_count": int(len(records))}


def compute_ga_02(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    work = df.copy()
    work["category_group"] = work["category"].map(_group_label)
    grouped = (
        work.groupby("category_group", dropna=False, as_index=False)
        .agg(
            total_profit_eur=("profit", "sum"),
            total_revenue_eur=("revenue", "sum"),
            row_count=("order_id", "size"),
        )
    )
    grouped["profit_margin_fraction"] = grouped.apply(
        lambda r: _safe_ratio(float(r["total_profit_eur"]), float(r["total_revenue_eur"])), axis=1
    )
    grouped["total_profit_eur"] = grouped["total_profit_eur"].map(round_money)
    grouped["total_revenue_eur"] = grouped["total_revenue_eur"].map(round_money)
    grouped["profit_margin_pct"] = grouped["profit_margin_fraction"].map(
        lambda v: round_pct_from_fraction(v) if v is not None else None
    )
    grouped = grouped.sort_values(["total_profit_eur", "category_group"], ascending=[False, True]).reset_index(drop=True)
    records = []
    for rec in grouped.to_dict(orient="records"):
        records.append(
            {
                "category": rec["category_group"],
                "total_profit_eur": rec["total_profit_eur"],
                "total_revenue_eur": rec["total_revenue_eur"],
                "profit_margin_fraction": rec["profit_margin_fraction"],
                "profit_margin_pct": rec["profit_margin_pct"],
                "row_count": int(rec["row_count"]),
            }
        )
    leader = records[0]["category"] if records else None
    return {"by_category": records, "highest_profit_category": leader, "includes_missing_category_bucket": any(r["category"] == MISSING_SENTINEL for r in records)}


def compute_ga_03(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    work = df.copy()
    work["segment_group"] = work["customer_segment"].map(_group_label)
    grouped = (
        work.groupby("segment_group", dropna=False, as_index=False)
        .agg(
            total_revenue_eur=("revenue", "sum"),
            average_discount_fraction=("discount", "mean"),
            row_count=("order_id", "size"),
        )
        .sort_values("segment_group")
        .reset_index(drop=True)
    )
    records = []
    for rec in grouped.to_dict(orient="records"):
        records.append(
            {
                "customer_segment": rec["segment_group"],
                "total_revenue_eur": round_money(float(rec["total_revenue_eur"])),
                "average_discount_fraction": float(rec["average_discount_fraction"]),
                "average_discount_pct": round_pct_from_fraction(float(rec["average_discount_fraction"])),
                "row_count": int(rec["row_count"]),
            }
        )
    return {
        "by_segment": records,
        "includes_missing_segment_bucket": any(r["customer_segment"] == MISSING_SENTINEL for r in records),
        "discount_representation": "fraction (0.10 = 10%)",
    }


def compute_ga_04(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    work = df.copy()
    work["category_group"] = work["category"].map(_group_label)
    by_product = (
        work.groupby(["country", "category_group", "product_name"], dropna=False, as_index=False)
        .agg(product_revenue_eur=("revenue", "sum"))
    )
    by_combo = (
        work.groupby(["country", "category_group"], dropna=False, as_index=False)
        .agg(combo_revenue_eur=("revenue", "sum"), row_count=("order_id", "size"))
    )
    merged = by_product.merge(by_combo, on=["country", "category_group"], how="left")
    merged = merged.sort_values(
        ["country", "category_group", "product_revenue_eur", "product_name"],
        ascending=[True, True, False, True],
    )
    # deterministic tie-break: highest revenue, then product_name ascending
    top = merged.groupby(["country", "category_group"], as_index=False).head(1).copy()
    top["revenue_share_fraction"] = top["product_revenue_eur"] / top["combo_revenue_eur"]
    top["revenue_share_pct"] = top["revenue_share_fraction"].map(round_pct_from_fraction)
    top = top.sort_values(["country", "category_group"]).reset_index(drop=True)
    records = []
    for rec in top.to_dict(orient="records"):
        records.append(
            {
                "country": rec["country"],
                "category": rec["category_group"],
                "top_product_name": rec["product_name"],
                "top_product_revenue_eur": round_money(float(rec["product_revenue_eur"])),
                "combo_revenue_eur": round_money(float(rec["combo_revenue_eur"])),
                "revenue_share_fraction": float(rec["revenue_share_fraction"]),
                "revenue_share_pct": rec["revenue_share_pct"],
                "row_count": int(rec["row_count"]),
            }
        )
    return {
        "top_product_per_country_category": records,
        "combination_count": int(len(records)),
        "includes_missing_category_bucket": any(r["category"] == MISSING_SENTINEL for r in records),
        "tie_break_rule": "Sort by product revenue desc, then product_name asc within each (country, category).",
    }


def compute_ga_05(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    work = df.copy()
    work["city_group"] = work["city"].map(_group_label)
    grouped = (
        work.groupby("city_group", dropna=False, as_index=False)
        .agg(
            total_profit_eur=("profit", "sum"),
            total_revenue_eur=("revenue", "sum"),
            row_count=("order_id", "size"),
        )
    )
    grouped["profit_margin_fraction"] = grouped.apply(
        lambda r: _safe_ratio(float(r["total_profit_eur"]), float(r["total_revenue_eur"])), axis=1
    )
    filtered = grouped[grouped["row_count"] >= 100].copy()
    filtered = filtered.sort_values(["profit_margin_fraction", "city_group"], ascending=[False, True]).reset_index(drop=True)
    records = []
    for i, rec in enumerate(filtered.to_dict(orient="records"), start=1):
        records.append(
            {
                "rank": i,
                "city": rec["city_group"],
                "row_count": int(rec["row_count"]),
                "total_profit_eur": round_money(float(rec["total_profit_eur"])),
                "total_revenue_eur": round_money(float(rec["total_revenue_eur"])),
                "profit_margin_fraction": rec["profit_margin_fraction"],
                "profit_margin_pct": round_pct_from_fraction(rec["profit_margin_fraction"]),
            }
        )
    missing_city_rows = int((work["city_group"] == MISSING_SENTINEL).sum())
    missing_city_included = any(r["city"] == MISSING_SENTINEL for r in records)
    return {
        "minimum_row_threshold": 100,
        "ranking": records,
        "city_count_after_threshold": int(len(records)),
        "missing_city_row_count": missing_city_rows,
        "missing_city_included_after_threshold": missing_city_included,
        "threshold_rationale": "Threshold reduces noise from small samples; margin uses SUM(profit)/SUM(revenue).",
    }


def compute_ts_01(ctx: ReferenceContext) -> dict[str, Any]:
    monthly = _monthly_revenue(ctx.df)
    expected_months = pd.period_range("2024-01", "2025-12", freq="M").astype(str).tolist()
    present_months = monthly.index.tolist()
    missing_months = [m for m in expected_months if m not in set(present_months)]
    records = [{"month": month, "total_revenue_eur": round_money(float(value))} for month, value in monthly.items()]
    return {
        "monthly_revenue": records,
        "month_count": int(len(records)),
        "window_start": "2024-01",
        "window_end": "2025-12",
        "full_window_covered": missing_months == [],
        "missing_months": missing_months,
    }


def compute_ts_02(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    annual = _annual_totals(df)
    rev_2024 = float(annual.loc["2024", "revenue"])
    rev_2025 = float(annual.loc["2025", "revenue"])
    abs_change = rev_2025 - rev_2024
    pct_change = abs_change / rev_2024
    # monthly contribution by calendar month
    work = df.assign(year=df["order_date"].str.slice(0, 4), month_num=df["order_date"].str.slice(5, 7))
    pivot = work.groupby(["month_num", "year"], as_index=False)["revenue"].sum().pivot(index="month_num", columns="year", values="revenue").fillna(0.0)
    pivot = pivot.reset_index()
    contrib = []
    for rec in pivot.to_dict(orient="records"):
        r2024 = float(rec.get("2024", 0.0))
        r2025 = float(rec.get("2025", 0.0))
        delta = r2025 - r2024
        contrib.append(
            {
                "month_number": rec["month_num"],
                "revenue_2024_eur": round_money(r2024),
                "revenue_2025_eur": round_money(r2025),
                "absolute_change_eur": round_money(delta),
            }
        )
    contrib_sorted = sorted(contrib, key=lambda r: (-abs(r["absolute_change_eur"]), r["month_number"]))
    top_positive = sorted([r for r in contrib if r["absolute_change_eur"] > 0], key=lambda r: (-r["absolute_change_eur"], r["month_number"]))
    top_negative = sorted([r for r in contrib if r["absolute_change_eur"] < 0], key=lambda r: (r["absolute_change_eur"], r["month_number"]))
    return {
        "revenue_2024_eur": round_money(rev_2024),
        "revenue_2025_eur": round_money(rev_2025),
        "absolute_change_eur": round_money(abs_change),
        "yoy_growth_fraction": pct_change,
        "yoy_growth_pct": round_pct_from_fraction(pct_change),
        "monthly_contributions": contrib,
        "monthly_contributions_ranked_by_abs_change": contrib_sorted,
        "top_positive_months": top_positive,
        "top_negative_months": top_negative,
    }


def compute_ts_03(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    work = df.assign(year=df["order_date"].str.slice(0, 4), month=df["order_date"].str.slice(0, 7), month_num=df["order_date"].str.slice(5, 7))
    yearly = {}
    for year in ["2024", "2025"]:
        ydf = work[work["year"] == year]
        monthly = ydf.groupby(["month", "month_num"], as_index=False)["revenue"].sum().sort_values("month")
        # peak by revenue desc, tie-break month asc
        peak_row = monthly.sort_values(["revenue", "month"], ascending=[False, True]).iloc[0]
        novdec = float(monthly[monthly["month_num"].isin(["11", "12"])]["revenue"].sum())
        rest = float(monthly[~monthly["month_num"].isin(["11", "12"])]["revenue"].sum())
        yearly[year] = {
            "monthly_revenue": [
                {
                    "month": rec["month"],
                    "total_revenue_eur": round_money(float(rec["revenue"])),
                }
                for rec in monthly[["month", "revenue"]].to_dict(orient="records")
            ],
            "peak_month": str(peak_row["month"]),
            "peak_month_revenue_eur": round_money(float(peak_row["revenue"])),
            "nov_dec_total_eur": round_money(novdec),
            "rest_of_year_total_eur": round_money(rest),
            "nov_dec_minus_rest_eur": round_money(novdec - rest),
            "nov_dec_share_of_year_fraction": _safe_ratio(novdec, novdec + rest),
            "nov_dec_share_of_year_pct": round_pct_from_fraction(_safe_ratio(novdec, novdec + rest)),
        }
    return yearly


def compute_ts_04(ctx: ReferenceContext) -> dict[str, Any]:
    monthly = _monthly_revenue(ctx.df)
    expected_months = pd.period_range("2024-01", "2025-12", freq="M").astype(str).tolist()
    present_months = monthly.index.tolist()
    missing_months = [m for m in expected_months if m not in set(present_months)]
    records = []
    prev_month = None
    prev_value = None
    for month, value in monthly.items():
        value_f = float(value)
        if prev_value is None:
            pct_change = None
            abs_change = None
        else:
            abs_change = value_f - prev_value
            pct_change = None if prev_value == 0 else (abs_change / prev_value) * 100.0
        records.append(
            {
                "month": month,
                "total_revenue_eur": round_money(value_f),
                "previous_month": prev_month,
                "previous_month_revenue_eur": round_money(prev_value) if prev_value is not None else None,
                "absolute_change_eur": round_money(abs_change) if abs_change is not None else None,
                "mom_change_pct": round_half_up(pct_change, 6) if pct_change is not None else None,
            }
        )
        prev_month = month
        prev_value = value_f
    valid = [r for r in records if r["mom_change_pct"] is not None]
    top_increases = sorted(valid, key=lambda r: (-r["mom_change_pct"], r["month"]))[:3]
    top_declines = sorted(valid, key=lambda r: (r["mom_change_pct"], r["month"]))[:3]
    return {
        "monthly_changes": records,
        "top_3_increases": top_increases,
        "top_3_declines": top_declines,
        "has_zero_revenue_baseline_month": any((monthly.shift(1) == 0).fillna(False)),
        "missing_months": missing_months,
        "month_continuity_verified": missing_months == [],
    }


def compute_ts_05(ctx: ReferenceContext) -> dict[str, Any]:
    annual = _annual_totals(ctx.df)
    rev_2024 = float(annual.loc["2024", "revenue"])
    rev_2025 = float(annual.loc["2025", "revenue"])
    profit_2024 = float(annual.loc["2024", "profit"])
    profit_2025 = float(annual.loc["2025", "profit"])
    margin_2024 = float(annual.loc["2024", "profit_margin"])
    margin_2025 = float(annual.loc["2025", "profit_margin"])
    rev_growth = (rev_2025 - rev_2024) / rev_2024
    profit_growth = (profit_2025 - profit_2024) / profit_2024
    margin_delta_pct_points = (margin_2025 - margin_2024) * 100
    if margin_2025 > margin_2024:
        direction = "improved"
    elif margin_2025 < margin_2024:
        direction = "worsened"
    else:
        direction = "unchanged"
    return {
        "annual": {
            "2024": {
                "total_revenue_eur": round_money(rev_2024),
                "total_profit_eur": round_money(profit_2024),
                "profit_margin_fraction": margin_2024,
                "profit_margin_pct": round_pct_from_fraction(margin_2024),
                "row_count": int(annual.loc["2024", "rows"]),
            },
            "2025": {
                "total_revenue_eur": round_money(rev_2025),
                "total_profit_eur": round_money(profit_2025),
                "profit_margin_fraction": margin_2025,
                "profit_margin_pct": round_pct_from_fraction(margin_2025),
                "row_count": int(annual.loc["2025", "rows"]),
            },
        },
        "revenue_yoy_growth_fraction": rev_growth,
        "revenue_yoy_growth_pct": round_pct_from_fraction(rev_growth),
        "profit_yoy_growth_fraction": profit_growth,
        "profit_yoy_growth_pct": round_pct_from_fraction(profit_growth),
        "profit_margin_change_pct_points": round_half_up(margin_delta_pct_points, 4),
        "profit_margin_direction": direction,
    }


def compute_dv_01(ctx: ReferenceContext) -> dict[str, Any]:
    # same as GA-01 but shaped for chart reference
    ga = compute_ga_01(ctx)
    return {
        "chart_type": "bar",
        "x": "country",
        "y": "total_revenue_eur",
        "aggregation": "sum",
        "sort": {"by": "total_revenue_eur", "direction": "desc"},
        "labels": {"title": "Total Revenue by Country", "x_axis": "Country", "y_axis": "Total Revenue (EUR)"},
        "data": [{"country": r["country"], "total_revenue_eur": r["total_revenue_eur"]} for r in ga["ranking"]],
    }


def compute_dv_02(ctx: ReferenceContext) -> dict[str, Any]:
    ts = compute_ts_01(ctx)
    return {
        "chart_type": "line",
        "x": "month",
        "y": "total_revenue_eur",
        "time_grain": "month",
        "aggregation": "sum",
        "sort": {"by": "month", "direction": "asc"},
        "labels": {"title": "Monthly Total Revenue (2024-2025)", "x_axis": "Month", "y_axis": "Total Revenue (EUR)"},
        "data": ts["monthly_revenue"],
        "window": {"start": "2024-01", "end": "2025-12", "full_window_covered": ts["full_window_covered"]},
    }


def compute_dv_03(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    revenue = df["revenue"]
    zero_rows = int((revenue == 0).sum())
    # Provide deterministic binning reference (10 equal-width bins over observed range).
    min_v = float(revenue.min())
    max_v = float(revenue.max())
    bin_count = 10
    edges = np.linspace(min_v, max_v, bin_count + 1)
    # include right edge in last bin
    counts, edges = np.histogram(revenue, bins=edges)
    bins = []
    for i in range(len(counts)):
        left = float(edges[i])
        right = float(edges[i + 1])
        bins.append(
            {
                "bin_index": i + 1,
                "left_inclusive": left,
                "right_exclusive": right if i < len(counts) - 1 else None,
                "right_inclusive": right if i == len(counts) - 1 else None,
                "count": int(counts[i]),
            }
        )
    return {
        "chart_type": "histogram",
        "x": "revenue",
        "aggregation": "none",
        "recommended_bins": bin_count,
        "labels": {"title": "Distribution of Revenue per Order Row", "x_axis": "Revenue (EUR)", "y_axis": "Number of order rows"},
        "distribution_summary": {
            "row_count": int(len(df)),
            "min_revenue_eur": round_money(min_v),
            "max_revenue_eur": round_money(max_v),
            "mean_revenue_eur": round_money(float(revenue.mean())),
            "median_revenue_eur": round_money(float(revenue.median())),
            "zero_revenue_row_count": zero_rows,
            "zero_revenue_share_pct": round_pct_from_fraction(zero_rows / len(df)),
        },
        "reference_bins_equal_width_10": bins,
        "notes": "Cancelled orders create a zero-revenue cluster at 0.00 EUR; any sensible binning is acceptable if it shows this.",
    }


def compute_dv_04(ctx: ReferenceContext) -> dict[str, Any]:
    cols = ["quantity", "unit_price", "unit_cost", "discount", "revenue", "profit"]
    df = ctx.df[cols]
    corr = df.corr(method="pearson")
    matrix = {}
    for row_col in cols:
        matrix[row_col] = {col: float(corr.loc[row_col, col]) for col in cols}
    # notable associations (off-diagonal, abs >= 0.5) for reference
    notable = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            val = float(corr.loc[a, b])
            notable.append({"pair": [a, b], "pearson_r": val, "pearson_r_rounded": round_half_up(val, 6)})
    notable_sorted = sorted(notable, key=lambda r: (-abs(r["pearson_r"]), r["pair"]))
    return {
        "chart_type": "correlation_heatmap",
        "method": "pearson",
        "columns": cols,
        "matrix": matrix,
        "matrix_rounded_6dp": {r: {c: round_half_up(v, 6) for c, v in row.items()} for r, row in matrix.items()},
        "notable_pairs_sorted_by_abs_r": notable_sorted,
        "notes": "Correlation measures linear association only; cancelled rows set revenue/profit to 0.00 affecting coefficients.",
    }


def compute_dv_05(ctx: ReferenceContext) -> dict[str, Any]:
    ga = compute_ga_02(ctx)
    data = [
        {
            "category": r["category"],
            "profit_margin_pct": r["profit_margin_pct"],
            "profit_margin_fraction": r["profit_margin_fraction"],
            "total_profit_eur": r["total_profit_eur"],
            "total_revenue_eur": r["total_revenue_eur"],
        }
        for r in ga["by_category"]
    ]
    # sort by margin desc for the margin chart (a reasonable default) but keep totals available
    data_by_margin = sorted(data, key=lambda r: (-r["profit_margin_pct"], r["category"]))
    return {
        "chart_type": "bar",
        "x": "category",
        "y": "profit_margin_pct",
        "aggregation": "none_on_preaggregated_result",
        "recommended_sort": {"by": "profit_margin_pct", "direction": "desc"},
        "labels": {"title": "Profit Margin by Product Category", "x_axis": "Category", "y_axis": "Profit Margin (%)"},
        "data_preaggregated": data,
        "data_preaggregated_sorted_by_margin_desc": data_by_margin,
        "includes_missing_category_bucket": ga["includes_missing_category_bucket"],
        "contrast_note": "Total profit chart shows scale (EUR); margin chart shows efficiency (profit/revenue).",
    }


def compute_dq_01(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    by_col = []
    for col in df.columns:
        count = int(_is_missing(df[col]).sum())
        by_col.append({"column": col, "missing_count": count, "missing_pct": round_pct_from_fraction(count / len(df))})
    affected = [r for r in by_col if r["missing_count"] > 0]
    return {
        "missing_by_column": by_col,
        "affected_columns": affected,
        "total_missing_cells": int(sum(r["missing_count"] for r in by_col)),
        "columns_checked_count": int(len(df.columns)),
    }


def compute_dq_02(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    dup_mask = df.duplicated(keep="first")
    extra_duplicate_rows = int(dup_mask.sum())
    # distinct rows involved: for each duplicated tuple, count unique key occurrences that appear >1
    # number of duplicate groups and affected distinct records
    value_counts = df.groupby(list(df.columns), dropna=False).size().reset_index(name="occurrences")
    duplicated_groups = value_counts[value_counts["occurrences"] > 1]
    distinct_rows_with_duplicates = int(len(duplicated_groups))
    total_rows_in_duplicate_groups = int(duplicated_groups["occurrences"].sum())
    return {
        "duplicate_definition": "Exact match on all 16 columns (full-row tuple).",
        "extra_duplicate_row_count": extra_duplicate_rows,
        "distinct_rows_with_duplicates": distinct_rows_with_duplicates,
        "total_rows_in_duplicate_groups": total_rows_in_duplicate_groups,
        "row_count": int(len(df)),
        "distinct_row_count": int(len(df) - extra_duplicate_rows),
    }


def compute_dq_03(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    work = df.copy()
    work["country_missing"] = _is_missing(work["country"])
    work["segment_missing"] = _is_missing(work["customer_segment"])
    grouped = work.groupby("customer_id", as_index=False).agg(
        distinct_non_missing_countries=("country", lambda s: int(s[~_is_missing(s)].nunique())),
        distinct_non_missing_segments=("customer_segment", lambda s: int(s[~_is_missing(s)].nunique())),
        missing_country_rows=("country_missing", "sum"),
        missing_segment_rows=("segment_missing", "sum"),
        row_count=("order_id", "size"),
    )
    inconsistent_country = grouped[grouped["distinct_non_missing_countries"] > 1]
    inconsistent_segment = grouped[grouped["distinct_non_missing_segments"] > 1]
    missing_country = grouped[grouped["missing_country_rows"] > 0]
    missing_segment = grouped[grouped["missing_segment_rows"] > 0]
    return {
        "grain": "customer_id",
        "customer_count": int(grouped["customer_id"].nunique()),
        "customers_with_conflicting_country": int(len(inconsistent_country)),
        "customers_with_conflicting_segment": int(len(inconsistent_segment)),
        "customers_with_missing_country": int(len(missing_country)),
        "customers_with_missing_segment": int(len(missing_segment)),
        "conflicting_country_customer_ids": sorted(inconsistent_country["customer_id"].tolist()),
        "conflicting_segment_customer_ids": sorted(inconsistent_segment["customer_id"].tolist()),
        "missing_country_customer_count_rows": int(missing_country["missing_country_rows"].sum()),
        "missing_segment_customer_count_rows": int(missing_segment["missing_segment_rows"].sum()),
        "example_missing_segment_customer_ids": sorted(missing_segment["customer_id"].head(10).tolist()),
        "example_missing_country_customer_ids": sorted(missing_country["customer_id"].head(10).tolist()),
    }


def compute_dq_04(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df
    deduped = df.drop_duplicates(keep="first").copy()
    raw_revenue = float(df["revenue"].sum())
    raw_profit = float(df["profit"].sum())
    dedup_revenue = float(deduped["revenue"].sum())
    dedup_profit = float(deduped["profit"].sum())
    rev_diff = dedup_revenue - raw_revenue
    profit_diff = dedup_profit - raw_profit
    return {
        "deduplication_rule": "Exact full-row match across all 16 columns; keep first occurrence.",
        "raw": {
            "row_count": int(len(df)),
            "total_revenue_eur": round_money(raw_revenue),
            "total_profit_eur": round_money(raw_profit),
        },
        "deduplicated": {
            "row_count": int(len(deduped)),
            "total_revenue_eur": round_money(dedup_revenue),
            "total_profit_eur": round_money(dedup_profit),
        },
        "difference_deduped_minus_raw": {
            "row_count": int(len(deduped) - len(df)),
            "total_revenue_eur": round_money(rev_diff),
            "total_profit_eur": round_money(profit_diff),
            "revenue_pct_of_raw": round_pct_from_fraction(_safe_ratio(rev_diff, raw_revenue)),
            "profit_pct_of_raw": round_pct_from_fraction(_safe_ratio(profit_diff, raw_profit)),
        },
        "cancelled_rows_remain_zero_in_both": True,
    }


def compute_dq_05(ctx: ReferenceContext) -> dict[str, Any]:
    df = ctx.df.copy()
    # Reconstruct using Decimal to match generator rounding intent.
    def _dec(v):
        return Decimal(str(v))

    def _money_decimal(v: Decimal) -> Decimal:
        return v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    expected_revenue = []
    expected_profit = []
    for row in df.itertuples(index=False):
        if row.order_status == "Cancelled":
            expected_revenue.append(Decimal("0.00"))
            expected_profit.append(Decimal("0.00"))
            continue
        gross_revenue = _dec(row.quantity) * _dec(row.unit_price) * (Decimal("1") - _dec(row.discount))
        gross_profit = gross_revenue - (_dec(row.quantity) * _dec(row.unit_cost))
        expected_revenue.append(_money_decimal(gross_revenue))
        expected_profit.append(_money_decimal(gross_profit))

    df["expected_revenue"] = [float(v) for v in expected_revenue]
    df["expected_profit"] = [float(v) for v in expected_profit]
    df["revenue_diff"] = (df["revenue"] - df["expected_revenue"]).round(10)
    df["profit_diff"] = (df["profit"] - df["expected_profit"]).round(10)

    tol = 0.01
    cancelled = df[df["order_status"] == "Cancelled"]
    non_cancelled = df[df["order_status"] != "Cancelled"]
    revenue_mismatches = df[df["revenue_diff"].abs() > tol]
    profit_mismatches = df[df["profit_diff"].abs() > tol]
    cancelled_revenue_nonzero = cancelled[cancelled["revenue"] != 0.0]
    cancelled_profit_nonzero = cancelled[cancelled["profit"] != 0.0]

    return {
        "formula": {
            "non_cancelled_revenue": "round_half_up(quantity * unit_price * (1 - discount), 2)",
            "non_cancelled_profit": "round_half_up(revenue_expected - quantity * unit_cost, 2)",
            "cancelled_revenue": "0.00",
            "cancelled_profit": "0.00",
        },
        "tolerance_eur": tol,
        "row_count": int(len(df)),
        "cancelled_row_count": int(len(cancelled)),
        "non_cancelled_row_count": int(len(non_cancelled)),
        "revenue_mismatch_count": int(len(revenue_mismatches)),
        "profit_mismatch_count": int(len(profit_mismatches)),
        "cancelled_revenue_nonzero_count": int(len(cancelled_revenue_nonzero)),
        "cancelled_profit_nonzero_count": int(len(cancelled_profit_nonzero)),
        "max_abs_revenue_diff_eur": float(df["revenue_diff"].abs().max()),
        "max_abs_profit_diff_eur": float(df["profit_diff"].abs().max()),
        "is_consistent_within_tolerance": bool(len(revenue_mismatches) == 0 and len(profit_mismatches) == 0 and len(cancelled_revenue_nonzero) == 0 and len(cancelled_profit_nonzero) == 0),
    }
