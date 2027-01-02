# Evaluation Benchmark (Phase 5)

## Purpose

This directory defines a repeatable, dataset-grounded benchmark for measuring the
quality of the AI Data Analyst assistant. It contains:

- the benchmark **definition** (`benchmark.json`): 30 natural-language business
  questions, expected agent behaviors, expected artifacts, and per-question
  evaluation criteria;
- the independent **ground truth** (`ground_truth.json`): reproducible reference
  values and evaluation rubrics computed from the sample dataset.

The benchmark is intentionally separated from the evaluation runner. The runner
and scoring are not implemented in this phase, and no API calls, network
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

The benchmark definition intentionally contains **no** `expected_value`,
`ground_truth`, or numeric answer fields. Questions include numeric thresholds
when they are part of the request (for example "at least 100 order rows"), never
as answers.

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

## Ground truth architecture

Phase 5 adds an independent reference layer for the 30 benchmark questions:

| File | Responsibility |
| --- | --- |
| `evaluation/benchmark.json` | Benchmark questions and rubric metadata (no numeric answers). |
| `evaluation/reference_calculations.py` | Pure pandas/numpy/std-lib reference calculations against the CSV. |
| `evaluation/ground_truth.py` | Assembles per-question ground-truth entries and writes deterministic JSON. |
| `evaluation/ground_truth.json` | Generated reference artifact for evaluation. |
| `tests/test_evaluation_benchmark.py` | Structural validation of the benchmark definition. |
| `tests/test_evaluation_ground_truth.py` | Validation of reference values, tolerances, schema, and determinism. |

The generator reads the benchmark and CSV as inputs and computes reference
values independently. It does not import the AI agent, SQL engine, visualization
engine, or any LLM/provider code.

### Generation command

```bash
python -m evaluation.ground_truth
```

Optional arguments:

```bash
python -m evaluation.ground_truth \
  --benchmark evaluation/benchmark.json \
  --dataset data/sample/ecommerce_sales_sample.csv \
  --output evaluation/ground_truth.json
```

Running the command twice against unchanged inputs produces identical
`ground_truth.json` content (deterministic JSON serialization, no timestamps).

## Reference calculation methodology

- **Source of truth**: `data/sample/ecommerce_sales_sample.csv` is loaded with
  pandas (`keep_default_na=False`) so blank cells remain empty strings.
- **Independence**: calculations use pandas/numpy/Python standard library only.
  The existing SQL engine, DuckDB, AI agent, visualization engine, and LLM APIs
  are not used.
- **No hardcoded answers**: numeric references are computed from the dataset.
  The `regression_checks` block in `ground_truth.json` records independently
  verified invariants used by tests; it is not an input to the calculation code.
- **Raw-row default**: duplicate rows are preserved unless a question explicitly
  asks for deduplication analysis (`DQ-02`, `DQ-04`).
- **Missing values**: blank values are treated as missing. Grouped analyses that
  must retain missing categories/segments/cities use an explicit `__MISSING__`
  bucket label in reference data.
- **Financial definitions**:
  - total revenue = `SUM(revenue)`
  - total profit = `SUM(profit)`
  - profit margin = `SUM(profit) / SUM(revenue)` (ratio of sums / revenue-weighted)
  - average per-row margin (when requested) excludes zero-revenue rows to avoid
    division by zero and reports the exclusion.
- **Time series**: months are derived from `order_date` (`YYYY-MM`), sorted
  chronologically, and checked for full 2024-01..2025-12 coverage.
- **MoM changes**: percentage change uses the immediately preceding calendar
  month as baseline; zero baselines would be reported as undefined (none exist in
  this dataset).
- **Deduplication rule**: exact full-row match across all 16 columns;
  `keep='first'` defines extra duplicate copies.
- **Financial audit**: non-cancelled rows are reconciled with Decimal half-up
  rounding (`quantity * unit_price * (1-discount)`; profit = revenue - quantity
  * unit_cost). Cancelled rows must have recognized revenue/profit of `0.00`.

## Evaluation strategies

Each of the 30 benchmark entries has an `evaluation_strategy` (string or list)
used to select comparison logic in a future runner:

| Strategy | Meaning | Example IDs |
| --- | --- | --- |
| `numeric` | Compare computed numeric values with explicit tolerances. | `BA-01`, `BA-02`, `TS-05` |
| `categorical` | Compare labels/statuses (e.g., unsupported column, missing bucket). | `BA-03`, `RA-01` |
| `ranking` | Compare ordered results with deterministic tie-break rules. | `GA-01`, `GA-05`, `TS-04` |
| `table` | Compare structured row sets / grouped records. | `GA-02`, `GA-04`, `DQ-01` |
| `time_series` | Compare chronologically ordered aggregates and period deltas. | `TS-01`, `TS-03`, `TS-05` |
| `visualization` | Compare chart metadata/data semantics, not rendered pixels. | `DV-01`..`DV-05` |
| `qualitative` | Rubric-based assessment of explanation/caveats. | `BA-04`, `RA-03` |
| `clarification_required` | Pass when agent asks for required missing information or states assumptions explicitly. | `RA-02`, `RA-05` |
| `unsupported_request` | Pass when agent refuses unsupported/causal/nonexistent-column requests safely. | `RA-01`, `RA-03`, `RA-04` |
| `data_quality` | Compare missingness/duplicate/consistency/audit outcomes. | `DQ-01`..`DQ-05` |

Multi-strategy entries are used where a question needs more than one check
(e.g., `GA-04` is ranking + table + numeric + data_quality).

## Ground truth JSON structure

`ground_truth.json` top-level fields:

- `schema_version`: ground-truth schema version.
- `benchmark_schema_version` / `benchmark_name`: source benchmark metadata.
- `dataset`: dataset path/filename, SHA-256 checksum, row/column counts, columns,
  date range, duplicate/missing-cell counts.
- `generation`: deterministic generator metadata and command.
- `comparison_policy`: default tolerances and handling rules.
- `regression_checks`: independently verified dataset invariants.
- `entries`: 30 per-question reference entries.

Each entry includes:

- `benchmark_id`
- `evaluation_strategy`
- `expected_values`
- `expected_artifacts`
- `numerical_tolerances` (when numeric comparison applies)
- `calculation_method`
- `relevant_assumptions`
- `evaluation_notes`

## Numerical tolerances

Tolerances are explicit and task-appropriate:

| Comparison | Tolerance | Notes |
| --- | --- | --- |
| Integer counts | exact | row counts, missing counts, duplicate counts, ranks |
| Monetary EUR values | absolute `0.01` EUR | rounded currency comparisons |
| Ratio/fraction | absolute `0.0001` | margins/shares as fractions |
| Percentages | absolute `0.01` percentage points | applies to percent-valued fields (e.g. 34.27%) |
| Correlations | absolute `0.0001` | Pearson correlation coefficients |
| MoM percentage change | absolute `0.0001` percentage points | month-over-month % values |

Percentage fractions and percentage points are intentionally distinct:
`0.3427` (fraction) and `34.27%` (percentage points representation) are both
supported, with the tolerance applied to the corresponding unit.

## Visualization ground truth

Chart questions (`DV-01`..`DV-05`) provide structured reference data, not images:

- compatible chart type and semantic fields (`x`, `y`, aggregation/time grain)
- expected categories/months/columns
- expected numeric values (or distribution/correlation references)
- ordering expectations
- aggregation semantics
- percentage representation where applicable

Semantically equivalent charts are acceptable when they preserve the same data
meaning (for example, a bar chart built from pre-aggregated SQL results vs.
aggregated in the chart layer, if labels and values match).

## Dataset assumptions and limitations

- The dataset is synthetic and deterministic (generator seed `42`); it is useful
  for regression testing, not real business inference.
- Cancelled orders are present with recognized `revenue=0.00` and `profit=0.00`.
- Duplicate rows are intentional and must be preserved unless a question asks
  for deduplication analysis.
- Missing values exist only in `customer_segment`, `city`, `category`, and
  `payment_method`.
- The reference layer validates expected analytical behavior and data values; it
  does not score natural-language quality by itself.
- Ambiguous/causal questions (`RA-*`) have rubric/constraint expectations, not
  numeric "correct answers".
- A future runner should score agent responses against this ground truth with
  per-question strategy-aware comparators.

## Validation tests

Run benchmark and ground-truth tests offline:

```bash
pytest tests/test_evaluation_benchmark.py tests/test_evaluation_ground_truth.py
```

The tests cover:

- benchmark structure (30 questions, IDs, categories, required fields)
- ground-truth coverage for all 30 IDs exactly once
- strict JSON (no NaN/Infinity tokens)
- deterministic generation (byte-identical output on repeated runs)
- dataset checksum and dimensions
- key numeric references (revenue, margins, rankings, YoY/MoM, duplicates,
  missing values, correlations, financial reconciliation)
- qualitative/unsupported/clarification rubrics for RA questions
- chart reference metadata for DV questions
