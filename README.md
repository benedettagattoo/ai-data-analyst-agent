# AI Data Analyst

A local-first Streamlit dashboard for exploring CSV datasets. The current release covers a validated CSV loader, a synthetic demo dataset, interactive Overview, Dataset Explorer, Data Quality, Statistics, and Visualizations pages, plus a DuckDB-backed read-only SQL engine and interactive SQL Workspace. AI/LLM features, Python execution, and custom tool orchestration are intentionally planned for later phases.

## What works today

- **CSV Data Loader** (`src/data_loader.py`)
  - Loads local paths, `pathlib.Path`, `StringIO`, `BytesIO`, and Streamlit-style uploaded files.
  - Optional single-character separator (default `,`; semicolon, tab, and pipe are supported by the UI).
  - Strict validation: empty/header-only files, invalid UTF-8, null bytes, malformed quotes, inconsistent row lengths, empty/duplicate column names, and invalid separators are rejected with clear errors.
  - Profiling helpers return JSON-compatible metadata and descriptive statistics without mutating the source DataFrame.

- **Streamlit dashboard** (`app.py`)
  - Modern SaaS-style light theme with centralized tokens in `src/ui/theme.py` and native Streamlit theming in `.streamlit/config.toml`.
  - Dark navy sidebar with custom navigation styling, compact dataset status, and Coming soon badges.
  - Sidebar navigation: Overview, Dataset Explorer, Data Quality, Statistics, Visualizations, SQL Workspace, Ask AI (Coming soon).
  - Welcome screen with CSV drag-and-drop upload, separator selector, explicit **Load dataset** action, and **Try sample dataset** button.
  - Session state stores the active DataFrame, dataset name/source, metadata, statistics, separator preference, current page, and load messages. Data is parsed and profiled only on explicit load actions.
  - Invalid uploads show friendly errors; a previously loaded dataset remains active and is clearly identified in the sidebar.
  - **Clear dataset** resets dataset state, clears the uploader widget, and returns to the welcome screen.
  - **Overview:** four dynamic KPI cards (rows, columns, missing values as a percentage of all cells, duplicate rows), dataset summary with memory usage, data-quality indicators, and an interactive preview with a row-count selector.
  - **Dataset Explorer:** column multiselect, row-limit slider, interactive table, and column names/dtypes.
  - **Data Quality:** Overview-style KPI cards, labeled Plotly charts for missing counts and percentages, dynamic zero-based percentage axis, duplicate count/percentage, and column quality table.
  - **Statistics:** descriptive statistics split by actual pandas dtypes into numerical, categorical (text/category/boolean), and datetime tables, with em dashes for unavailable values and clear empty-state messages.
  - **Visualizations:** interactive chart builder with chart types, explicit date conversion, filters, sorting, formatting, underlying data, analysis report, and CSV/HTML export.
  - **SQL Workspace:** interactive read-only SQL editor against the active dataset (`dataset` table), schema explorer, schema-derived example queries, execution settings, results table with CSV download, structured errors, and session-only query history. Editor text (including unexecuted edits), last results, executed SQL, settings, and history survive in-session page navigation without auto-rerunning queries; clearing or replacing the dataset resets SQL state.
  - No external APIs or LLMs are called; uploaded data stays in the local app session.

- **DuckDB SQL engine** (`src/sql_engine.py`, `src/sql_engine_worker.py`)
  - Executes one read-only `SELECT` (including `WITH ... SELECT`) against a single registered Pandas DataFrame exposed as `dataset`.
  - Runs in a fresh isolated worker process per execution via `python -m src.sql_engine_worker` and a length-framed `multiprocessing` pipe.
  - Wall-clock timeout defaults to 5s (max 30s) and covers worker startup, data/SQL transfer, DuckDB execution, and result transfer.
  - Limits: 1,000 default returned rows (hard max 10,000), 200 result columns, 10 MiB serialized result payload, DuckDB `memory_limit = 512MB`, `threads = 2`; external access and extensions disabled.
  - Returns structured `SqlQueryResult` objects with `ok`, `dataframe`, `columns`, `row_count`, `execution_ms`, `truncated`, `limit_applied`, `error` (typed error code and friendly message), and `warnings`.
  - `get_schema(df)` reports column names, pandas/DuckDB types, row count, and observed missing counts without mutating the input DataFrame.
  - Security note: worker isolation, statement checks, and restrictive DuckDB settings are defense-in-depth controls for controlled local development, not a full OS sandbox.

## Installation

Use the existing Conda environment. Do not install into `base`.

```bash
conda activate ai-analyst
python -m pip install -r requirements-dev.txt
```

If `conda activate` is unavailable:

```bash
source /opt/anaconda3/bin/activate ai-analyst
python -m pip install -r requirements-dev.txt
```

Or without activating the environment:

```bash
/opt/anaconda3/bin/conda run -n ai-analyst python -m pip install -r requirements-dev.txt
```

## Run the app

```bash
/opt/anaconda3/bin/conda run -n ai-analyst streamlit run app.py
```

Equivalent form when the environment is activated:

```bash
streamlit run app.py
```

The default local URL is <http://localhost:8501>. The server is configured as headless, so it will not try to open a browser automatically.

## Run the tests

```bash
/opt/anaconda3/bin/conda run -n ai-analyst python -m pytest -v
```

The suite covers the CSV loader, dashboard helpers, sample dataset structure/financial consistency, session-state reset, redesigned KPI/chart helpers, dtype-aware statistics regression cases, percentage chart scaling, visualization specs/preparation/charts, SQL engine validation, isolation, timeouts and resource limits, and Streamlit AppTest rendering/sample loading including the SQL Workspace.

## Sample dataset

`data/sample/ecommerce_sales_sample.csv` is a reproducible synthetic dataset generated by `scripts/generate_sample_data.py` (fixed seed `42`).

Regenerate it with:

```bash
/opt/anaconda3/bin/conda run -n ai-analyst python scripts/generate_sample_data.py
```

Metadata:

- 5,000 rows and 16 columns.
- 24 months: 2024-01-01 through 2025-12-31.
- 25 intentional exact duplicate rows.
- 200 missing cells: 50 each in `customer_segment`, `city`, `category`, and `payment_method` (about 1% per field).
- European countries with matching cities; repeat customers keep consistent attributes.
- Currency is EUR; discounts are fractions (for example `0.10` means 10%).

Column meanings:

| Column | Meaning |
| --- | --- |
| `order_id` | Synthetic order identifier |
| `order_date` | ISO date (`YYYY-MM-DD`) |
| `customer_id` | Synthetic repeat-customer identifier |
| `customer_segment` | Consumer, Corporate, or Home Office |
| `country` | European country |
| `city` | City matching the country |
| `category` | Product category |
| `product_name` | Product within the category |
| `quantity` | Units ordered |
| `unit_price` | Unit list price in EUR |
| `unit_cost` | Estimated unit cost in EUR |
| `discount` | Discount fraction |
| `revenue` | Recognized revenue in EUR |
| `profit` | Recognized profit in EUR |
| `payment_method` | Payment method |
| `order_status` | Delivered, Shipped, Processing, or Cancelled |

Financial rules:

- For non-cancelled orders: `revenue = quantity * unit_price * (1 - discount)` and `profit = revenue - quantity * unit_cost`, rounded to two decimals.
- For cancelled orders, recognized revenue and profit are `0.00`.
- The data is entirely synthetic and contains no real personal information.

## Usage example (loader)

```python
import io

from src.data_loader import (
    get_dataset_metadata,
    get_descriptive_statistics,
    load_csv,
)

csv_content = (
    "name,age,city\n"
    "Ana,30,Rome\n"
    "Ben,25,Paris\n"
    "Ben,25,Paris\n"
    "Cara,,Rome\n"
)

df = load_csv(io.StringIO(csv_content))
metadata = get_dataset_metadata(df, source_name="people.csv")
statistics = get_descriptive_statistics(df)

print(metadata["rows"])              # 4
print(metadata["duplicate_rows"])    # 1
print(statistics["age"]["count"])    # 3.0
```

## Usage example (SQL)

```python
from src.data_loader import load_csv
from src.sql_engine import SqlQueryRequest, execute_query, get_schema
from src.ui.sample_data import SAMPLE_DATASET_PATH

df = load_csv(SAMPLE_DATASET_PATH)
schema = get_schema(df)  # column names, pandas/DuckDB types, missing counts

result = execute_query(
    df,
    SqlQueryRequest(
        sql=(
            "SELECT country, ROUND(SUM(revenue), 2) AS total_revenue "
            "FROM dataset GROUP BY country ORDER BY total_revenue DESC"
        ),
        max_rows=1000,
        timeout_seconds=5.0,
    ),
)
if result.ok:
    print(result.dataframe)
else:
    print(result.error.code, result.error.message)
```

In the dashboard, open **SQL Workspace**, write a query in the editor, and click **Run Query**. Example queries are generated from the active schema and are only loaded into the editor when you click **Load Example**. Queries never execute automatically on page reruns.

## Project structure

```text
ai-data-analyst-agent/
├── app.py                         # Streamlit entry point
├── README.md
├── requirements.txt               # Runtime dependencies
├── requirements-dev.txt           # Runtime + pytest dependencies
├── .streamlit/config.toml         # Theme and server settings
├── .env.example
├── .gitignore
├── data/
│   └── sample/
│       └── ecommerce_sales_sample.csv
├── scripts/
│   └── generate_sample_data.py    # Reproducible sample generator
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # CSV loading, validation, profiling
│   ├── agent.py                   # Planned
│   ├── python_engine.py           # Planned
│   ├── sql_engine.py              # Read-only DuckDB SQL API, validation, schemas
│   ├── sql_engine_worker.py       # Isolated worker entrypoint
│   ├── tools.py                   # Planned
│   ├── visualization/             # Chart specs, filters, preparation, rendering
│   └── ui/
│       ├── chart_builder.py       # Chart configuration helpers
│       ├── components.py          # KPI/table/chart helpers
│       ├── layout.py              # Sidebar, styles, page header
│       ├── sample_data.py         # Sample path and documentation
│       ├── state.py               # Session state and load actions
│       ├── theme.py               # Centralized design tokens and CSS
│       └── pages/
│           ├── overview.py
│           ├── dataset_explorer.py
│           ├── data_quality.py
│           ├── statistics.py
│           ├── visualizations.py
│           ├── sql_workspace.py   # Interactive SQL editor and results
│           └── ask_ai.py          # Coming soon
└── tests/
    ├── test_data_loader.py
    ├── test_ui_and_sample.py
    ├── test_ui_redesign.py
    ├── test_statistics_regression.py
    ├── test_chart_builder_ui.py
    ├── test_visualization_spec_validation.py
    ├── test_visualization_preparation.py
    ├── test_visualization_charts.py
    ├── test_sql_engine.py
    └── test_sql_workspace.py
```

## Roadmap

- [x] Repository, Conda environment, dependencies, and project structure
- [x] Validated CSV loader with metadata and descriptive statistics
- [x] Synthetic sample dataset and generator
- [x] Streamlit dashboard with Overview, Dataset Explorer, Data Quality, and Statistics
- [x] Visualizations page with configurable charts
- [x] Read-only DuckDB SQL engine with worker isolation, timeouts, and resource limits
- [x] SQL Workspace page with schema explorer, dynamic examples, results, errors, and query history
- [ ] Python analysis execution
- [ ] Agent orchestration and tool selection
- [ ] Ask AI natural-language analysis (no external services connected yet)
- [ ] Additional formats/sources and deployment polish

## Current limitations

- CSV row validation scans rows incrementally but still reads the source into memory as text; it is not a fully streaming loader.
- The Ask AI page is an explicit placeholder; no AI/LLM or external API integration is implemented.
- The SQL engine is read-only (`SELECT` / `WITH ... SELECT` against `dataset`), runs in a local worker process for controlled development, and is not a full OS-level sandbox for untrusted or multi-tenant use.
- SQL result visualization is not part of the SQL Workspace; use the Visualizations page for charts.
- Query history is kept in session memory only (last 20 executions) and is not written to disk.
- No Python execution engine is implemented.
- The dashboard is designed for local, single-session use; dataset state is not persisted after the browser session ends.
