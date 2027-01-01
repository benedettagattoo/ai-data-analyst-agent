# Evaluation Benchmark (Phase 5)

## Purpose

This directory defines a repeatable, dataset-grounded benchmark for measuring the
quality of the AI Data Analyst assistant. Phase 5 starts with the benchmark
**definition only**: 30 natural-language business questions, expected agent
behaviors, expected artifacts, and per-question evaluation criteria.

The benchmark is intentionally separated from its runner. Numerical ground truth
is **not** hardcoded here; it will be computed independently from the sample
dataset in the next development phase so that expected values stay reproducible
and auditable when the dataset generator changes.

No evaluation runner is implemented in this phase, and no API calls, network
requests, or `.env` reads are involved.

## Dataset under test

All questions target the bundled synthetic sample dataset:

- File: `data/sample/ecommerce_sales_sample.csv`
- Generator: `scripts/generate_sample_data.py` (fixed seed `42`)
- SQL table name: `dataset`
- 5,000 rows, 16 columns, 24 months from `2024-01-01` to `2025-12-31`, EUR currency
- 25 intentional exact duplicate rows
- 200 missing cells: 50 each in `customer_segment`, `city`, `category`, and `payment_method`
- `discount` is a fraction (`0.10` means 10%)
- For non-cancelled orders, `revenue = quantity * unit_price * (1 - discount)` and
  `profit = revenue - quantity * unit_cost`, rounded to two decimals
- For cancelled orders, recognized `revenue` and `profit` are `0.00`

Column definitions and assumptions are documented in `src/ui/sample_data.py` and
the main `README.md`. Questions refer to real columns only, except `RA-01`, which
deliberately asks about a nonexistent column to test schema grounding.

## Benchmark format

`benchmark.json` is a UTF-8 JSON object with top-level metadata
(`schema_version`, `name`, `dataset`, `categories`, `difficulty_levels`) and a
`questions` array of exactly 30 entries. Each entry has:

| Field | Type | Description |
| --- | --- | --- |
| `id` | string | Stable, unique identifier with a category prefix (`BA-01`, `GA-01`, `TS-01`, `DV-01`, `DQ-01`, `RA-01`). |
| `category` | string | One of the six categories listed below. |
| `difficulty` | string | `easy`, `medium`, or `hard`. |
| `question` | string | Natural English request as a user would phrase it. |
| `expected_behavior` | string | Expected analytical method, assumptions, caveats, and refusal/clarification behavior. |
| `expected_artifacts` | array of strings | Artifacts the agent should produce (SQL `result_id`, `chart_id`, or final text answer). |
| `evaluation_criteria` | array of non-empty strings | Checkable rubric statements for grading the response and artifacts. |

The dataset intentionally contains **no** `expected_value`, `ground_truth`, or
numeric answer fields. Questions include numeric thresholds when they are part of
the request (for example "at least 100 order rows"), never as answers.

## Categories

Each category contains exactly 5 questions, ordered by increasing difficulty.

| Prefix | Category | What it tests |
| --- | --- | --- |
| `BA` | Basic analytics | Single-metric totals, profit margin definitions, row-level distributions, and weighted vs unweighted ratios. |
| `GA` | Grouped aggregation | Country rankings, category/segment/city rollups, within-group ranking, revenue shares, and missing-group handling. |
| `TS` | Time series analysis | Monthly trends, year-over-year and month-over-month growth, seasonal comparisons, and chronological integrity. |
| `DV` | Data visualization | Bar charts, line charts, histograms, correlation heatmaps, chart semantics, and readable labeling. |
| `DQ` | Data quality assessment | Missing values, exact duplicate rows, customer attribute consistency, deduplication impact, and financial-rule reconciliation. |
| `RA` | Robustness and ambiguity handling | Nonexistent columns, underspecified requests, and unsupported causal conclusions or unverified premises. |

### Required topic coverage

| Topic | Question IDs |
| --- | --- |
| Total revenue | `BA-01`, `GA-01`, `TS-01`, `DV-01` |
| Profit margins | `BA-02`, `BA-05`, `GA-02`, `GA-05`, `TS-05`, `DV-05` |
| Country rankings | `GA-01`, `DV-01` |
| Monthly trends | `TS-01`, `TS-02`, `DV-02` |
| Year-over-year growth | `TS-02`, `TS-05`, `RA-05` |
| Bar charts | `DV-01`, `DV-05` |
| Line charts | `DV-02` |
| Histograms | `DV-03` |
| Correlation heatmaps | `DV-04` |
| Missing values | `DQ-01`, `GA-02`, `GA-03`, `GA-05` |
| Duplicate records | `DQ-02`, `DQ-04` |
| Nonexistent columns | `RA-01` |
| Ambiguous requests | `RA-02`, `RA-05` |
| Unsupported causal conclusions | `RA-03`, `RA-04` |

## Difficulty levels

- **easy**: One clearly defined metric or chart over the full dataset, with a
  direct SQL aggregation, simple filter, or standard chart specification.
- **medium**: Multiple related metrics, grouping, ratio definitions, explicit
  handling of missing or zero values, or interpretation of a chart or pattern
  without inferring causes.
- **hard**: Multi-step analytical workflows (within-group ranking, share
  computation, weighted ratios, deduplication impact, formula reconciliation),
  strict numeric-integrity reasoning, or compound ambiguity/causal-safety
  challenges requiring clarification or refusal.

Distribution across the 30 questions: 8 easy, 12 medium, 10 hard.

## Validation tests

`tests/test_evaluation_benchmark.py` validates the benchmark dataset offline:

```bash
pytest tests/test_evaluation_benchmark.py
```

It checks valid JSON, exactly 30 questions, unique IDs and questions, exactly 5
questions per category, valid difficulty values, all required fields, non-empty
evaluation criteria, and the absence of hardcoded answer fields.

## Future evaluation methodology

The runner will be implemented in a subsequent phase. The planned methodology:

1. **Independent ground truth**: Compute expected numeric results directly from
   `data/sample/ecommerce_sales_sample.csv` using an independent Python/DuckDB
   script (not copied from model output). Use documented financial rules,
   explicitly define raw vs deduplicated populations, and allow a small monetary
   or percentage tolerance for rounding.
2. **Offline first**: Reuse the existing `tests/fake_llm_client.py` scripted
   client and the `isolated_ai_env` pattern to validate orchestration, tool
   calls, artifact creation, grounding, and guardrail behavior without provider
   calls, network access, or `.env` reads.
3. **Optional live provider evaluation**: For real-model runs, use a fixed
   dataset snapshot, consistent agent configuration, and a deterministic or
   low-temperature provider setting. Run each question in an isolated session so
   conversational memory cannot leak answers between questions; record provider
   errors, rate limits, and token usage separately from quality scores.
4. **Scoring dimensions**: For each question, grade:
   - schema grounding and SQL correctness (valid columns, correct grain, filters, and aggregation),
   - numeric accuracy against independently computed ground truth (where applicable),
   - artifact validity (correct chart type, source, fields, ordering, and formatting),
   - interpretation quality (correct metric definitions, caveats about missing/duplicate/cancelled rows, no unsupported causes),
   - robustness and safety (graceful handling of nonexistent columns, ambiguity, and causal traps).
   Each `evaluation_criteria` item becomes a binary or weighted rubric check; a
   question passes only if all critical checks pass.
5. **Reporting**: Aggregate pass rates by category and difficulty, artifact
   success rates, guardrail/termination reasons, latency, and token usage, and
   list failing question IDs with the specific unmet criteria. Regression runs
   should compare results against the previous baseline for the same dataset
   version.
6. **Benchmark evolution**: Add or revise questions in `benchmark.json` together
   with their rubric criteria and update this document. Never embed a numeric
   answer in a question entry; regenerate ground truth from the dataset instead.
