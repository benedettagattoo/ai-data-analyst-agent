"""Generate the offline Plotly chart gallery for the visualization engine.

Run from the repository root with:

    /opt/anaconda3/bin/conda run -n ai-analyst python scripts/generate_chart_gallery.py

The output is a single self-contained HTML file at ``artifacts/chart_gallery.html``.
Plotly JavaScript is embedded exactly once; every figure stores only its own
serialized data and layout. No external service or Streamlit runtime is used.
"""

from __future__ import annotations

import html
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from plotly.offline import get_plotlyjs

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.data_loader import get_dataset_metadata, load_csv  # noqa: E402
from src.ui.sample_data import SAMPLE_DATASET_PATH  # noqa: E402
from src.visualization import build_chart  # noqa: E402

OUTPUT_PATH = REPO_ROOT / "artifacts" / "chart_gallery.html"


@dataclass(frozen=True, slots=True)
class ChartExample:
    """One gallery card built from a real dataset and a chart specification."""

    title: str
    description: str
    spec: dict[str, Any]
    wide: bool = False


EXAMPLES: tuple[ChartExample, ...] = (
    ChartExample(
        title="Top five countries by total revenue",
        description=(
            "Aggregated revenue summed by country, ranked by the overall metric "
            "before rendering. Top N truncation happens in preparation, not in the chart layer. "
            "Revenue is displayed with an explicit EUR symbol."
        ),
        spec={
            "chart_type": "bar",
            "x": "country",
            "y": "revenue",
            "aggregation": "sum",
            "sort": "y_desc",
            "top_n": 5,
            "value_format": {
                "kind": "currency",
                "currency_symbol": "EUR ",
                "precision": 2,
            },
        },
    ),
    ChartExample(
        title="Monthly revenue across 2024 and 2025",
        description=(
            "Date strings are explicitly converted, bucketed to calendar months, and "
            "summed. The line trace stays chronological; missing periods are gaps. "
            "Revenue is displayed with an explicit EUR symbol."
        ),
        spec={
            "chart_type": "line",
            "x": "order_date",
            "date_column": "order_date",
            "convert_dates": True,
            "date_invalid_policy": "coerce_drop",
            "y": "revenue",
            "aggregation": "sum",
            "time_grain": "month",
            "sort": "x_asc",
            "value_format": {
                "kind": "currency",
                "currency_symbol": "EUR ",
                "precision": 2,
            },
        },
        wide=True,
    ),
    ChartExample(
        title="Distribution of unit prices",
        description=(
            "Deterministic numpy histogram bins over finite observations. Exact bin "
            "edges and frequencies are retained in the figure metadata for later export. "
            "Bin ranges are displayed with an explicit EUR symbol."
        ),
        spec={
            "chart_type": "histogram",
            "x": "unit_price",
            "bins": 30,
            "x_format": {
                "kind": "currency",
                "currency_symbol": "EUR ",
                "precision": 2,
            },
        },
    ),
    ChartExample(
        title="Discount versus profit",
        description=(
            "All valid observations are rendered with a WebGL scatter trace. No sampling, "
            "filtering, or value transformation happens during chart construction. "
            "Discount is displayed as a percentage fraction and profit as EUR."
        ),
        spec={
            "chart_type": "scatter",
            "x": "discount",
            "y": "profit",
            "x_format": {"kind": "percentage", "precision": 1},
            "y_format": {
                "kind": "currency",
                "currency_symbol": "EUR ",
                "precision": 2,
            },
        },
    ),
    ChartExample(
        title="Profit distribution by product category",
        description=(
            "Box-and-whisker summaries with visible outliers. Plotly's linear quartile "
            "method is set explicitly. Missing category labels are retained as an explicit "
            "(missing) group by default; missing numeric values would be excluded and reported."
        ),
        spec={
            "chart_type": "box",
            "x": "category",
            "y": "profit",
            "include_missing_groups": True,
            "y_format": {
                "kind": "currency",
                "currency_symbol": "EUR ",
                "precision": 2,
            },
        },
        wide=True,
    ),
    ChartExample(
        title="Correlation matrix",
        description=(
            "Pearson correlations for quantity, prices, discount, revenue, and profit on "
            "a fixed -1 to +1 scale. Undefined correlations stay missing instead of zero."
        ),
        spec={
            "chart_type": "correlation_heatmap",
            "columns": [
                "quantity",
                "unit_price",
                "unit_cost",
                "discount",
                "revenue",
                "profit",
            ],
        },
        wide=True,
    ),
    ChartExample(
        title="Revenue share by payment method",
        description=(
            "Additive revenue shares with Plotly percentages and a central displayed total. "
            "Percentages refer only to the categories present in the prepared data. "
            "Revenue is displayed with an explicit EUR symbol."
        ),
        spec={
            "chart_type": "donut",
            "x": "payment_method",
            "y": "revenue",
            "aggregation": "sum",
            "sort": "y_desc",
            "value_format": {
                "kind": "currency",
                "currency_symbol": "EUR ",
                "precision": 2,
            },
        },
    ),
)


def build_gallery(df: pd.DataFrame, *, output_path: Path = OUTPUT_PATH) -> Path:
    """Build and write the self-contained gallery; return the output path."""
    cards: list[str] = []
    dataset_metadata = get_dataset_metadata(df)
    for index, example in enumerate(EXAMPLES, start=1):
        fig, prepared = build_chart(df, example.spec, dataset_metadata=dataset_metadata)
        meta = fig.layout.meta or {}
        warnings = [str(item) for item in meta.get("warnings", [])]
        duplicate_notice = meta.get("duplicate_notice")
        figure_html = fig.to_html(
            include_plotlyjs=False,
            include_mathjax=False,
            full_html=False,
            div_id=f"chart-{index}",
            config={
                "responsive": True,
                "displaylogo": False,
                "modeBarButtonsToRemove": ["lasso2d", "select2d"],
            },
        )
        cards.append(
            _render_card(
                index,
                example,
                figure_html,
                prepared.report,
                warnings,
                meta,
                duplicate_notice=str(duplicate_notice) if duplicate_notice else None,
            )
        )

    document = _render_document(df, cards)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    return output_path


def _render_card(
    index: int,
    example: ChartExample,
    figure_html: str,
    report: Any,
    warnings: list[str],
    meta: dict[str, Any],
    duplicate_notice: str | None = None,
) -> str:
    wide_class = " card--wide" if example.wide else ""
    warning_html = ""
    if warnings:
        items = "".join(f"<li>{html.escape(item)}</li>" for item in warnings)
        warning_html = f'<div class="warnings"><div class="warnings__title">Preparation notes</div><ul>{items}</ul></div>'

    notice_html = ""
    if duplicate_notice:
        notice_html = (
            '<div class="notice">'
            '<div class="notice__title">Duplicate data notice</div>'
            f"<div>{html.escape(duplicate_notice)}</div>"
            "</div>"
        )

    extra = ""
    displayed_total = meta.get("displayed_total")
    if displayed_total is not None:
        display = meta.get("displayed_total_formatted")
        if display is None:
            display = _format_number(displayed_total)
        extra = (
            '<span class="meta__item"><strong>Displayed total:</strong> '
            f"{html.escape(str(display))}</span>"
        )

    return f"""
      <article class="card{wide_class}">
        <div class="card__head">
          <span class="card__index">{index:02d}</span>
          <h2>{html.escape(example.title)}</h2>
        </div>
        <p class="card__description">{html.escape(example.description)}</p>
        <div class="chart">{figure_html}</div>
        <div class="meta">
          <span class="meta__item"><strong>Input rows:</strong> {report.rows_input:,}</span>
          <span class="meta__item"><strong>Rows used:</strong> {report.rows_used:,}</span>
          <span class="meta__item"><strong>Output rows:</strong> {report.rows_output:,}</span>
          <span class="meta__item"><strong>Chart:</strong> {html.escape(str(meta.get("chart_type", "")))}</span>
          {extra}
        </div>
        {notice_html}
        {warning_html}
      </article>
    """


def _render_document(df: pd.DataFrame, cards: list[str]) -> str:
    card_html = "\n".join(cards)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Visualization engine — chart gallery</title>
  <style>{_STYLES}</style>
  <script type="text/javascript">{get_plotlyjs()}</script>
</head>
<body>
  <main class="shell">
    <header class="hero">
      <div class="hero__top">
        <div>
          <p class="eyebrow">Visualization engine</p>
          <h1>Interactive chart gallery</h1>
          <p class="lede">
            Seven Plotly figures generated from the bundled synthetic dataset through the
            same preparation engine used by the application.
          </p>
        </div>
        <div class="pills">
          <span class="pill">Offline ready</span>
          <span class="pill">Plotly Graph Objects</span>
          <span class="pill">No Streamlit dependency</span>
        </div>
      </div>
      <div class="source">
        <span class="source__label">Source</span>
        <code>{html.escape(SAMPLE_DATASET_PATH.name)}</code>
        <span>{df.shape[0]:,} rows</span>
        <span>{df.shape[1]} columns</span>
      </div>
    </header>

    <section class="grid" aria-label="Chart gallery">
{card_html}
    </section>

    <footer class="footer">
      Figures use transparent backgrounds and the shared analytics palette. Plotly JavaScript
      is embedded once; this file needs no network access.
    </footer>
  </main>
</body>
</html>
"""


def _format_number(value: Any) -> str:
    return f"{float(value):,.2f}"


_STYLES = """
:root {
  --text: #0F172A;
  --muted: #64748B;
  --grid: #E2E8F0;
  --indigo: #6366F1;
  --surface: #FFFFFF;
  --background: #F8FAFC;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  background: var(--background);
  color: var(--text);
  font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
    "Helvetica Neue", Arial, sans-serif;
  font-size: 14px;
  line-height: 1.5;
}
.shell { max-width: 1440px; margin: 0 auto; padding: 40px 32px 64px; }
.hero {
  margin-bottom: 28px;
  padding: 28px 30px;
  background: var(--surface);
  border: 1px solid var(--grid);
  border-radius: 20px;
  box-shadow: 0 12px 32px rgba(15, 23, 42, 0.06);
}
.hero__top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 24px;
  flex-wrap: wrap;
}
.eyebrow {
  margin: 0 0 6px;
  color: var(--indigo);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.10em;
  text-transform: uppercase;
}
h1 { margin: 0; font-size: 30px; line-height: 1.2; letter-spacing: -0.02em; }
.lede { max-width: 720px; margin: 10px 0 0; color: var(--muted); }
.pills { display: flex; gap: 8px; flex-wrap: wrap; }
.pill {
  padding: 6px 12px;
  border: 1px solid #C7D2FE;
  border-radius: 999px;
  background: #EEF2FF;
  color: #4338CA;
  font-size: 12px;
  font-weight: 600;
}
.source {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  margin-top: 22px;
  padding-top: 18px;
  border-top: 1px solid var(--grid);
  color: var(--muted);
  font-size: 12px;
}
.source__label { font-weight: 700; color: var(--text); }
.source code {
  padding: 2px 8px;
  border-radius: 6px;
  background: #F1F5F9;
  color: var(--text);
}
.grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  grid-auto-flow: dense;
  gap: 24px;
}
.card {
  min-width: 0;
  padding: 24px;
  background: var(--surface);
  border: 1px solid var(--grid);
  border-radius: 18px;
  box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
}
.card--wide { grid-column: 1 / -1; }
.card__head { display: flex; align-items: baseline; gap: 12px; }
.card__index {
  color: var(--indigo);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.08em;
}
.card h2 { margin: 0; font-size: 18px; line-height: 1.3; letter-spacing: -0.01em; }
.card__description { margin: 8px 0 16px; color: var(--muted); font-size: 13px; }
.chart { width: 100%; min-height: 460px; }
.meta {
  display: flex;
  gap: 8px 18px;
  flex-wrap: wrap;
  margin-top: 14px;
  padding-top: 14px;
  border-top: 1px solid var(--grid);
}
.meta__item { color: var(--muted); font-size: 12px; }
.meta__item strong { color: var(--text); font-weight: 600; }
.warnings {
  margin-top: 14px;
  padding: 10px 14px;
  border: 1px solid #FDE68A;
  border-radius: 10px;
  background: #FFFBEB;
  color: #92400E;
  font-size: 12px;
}
.warnings__title { font-weight: 700; margin-bottom: 4px; }
.warnings ul { margin: 0; padding-left: 18px; }
.notice {
  margin-top: 14px;
  padding: 10px 14px;
  border: 1px solid #BFDBFE;
  border-radius: 10px;
  background: #EFF6FF;
  color: #1E3A8A;
  font-size: 12px;
}
.notice__title { font-weight: 700; margin-bottom: 4px; }
.footer { margin-top: 32px; color: var(--muted); font-size: 12px; text-align: center; }
@media (max-width: 980px) {
  .shell { padding: 24px 16px 48px; }
  .grid { grid-template-columns: 1fr; }
  .card--wide { grid-column: auto; }
  .chart { min-height: 420px; }
}
"""


def main() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    output_path = build_gallery(df)
    size_kb = output_path.stat().st_size / 1024
    print(f"Wrote {len(EXAMPLES)} charts to {output_path} ({size_kb:,.0f} KB)")


if __name__ == "__main__":
    main()
