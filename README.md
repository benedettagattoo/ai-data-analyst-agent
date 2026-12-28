# AI Data Analyst

A local-first Streamlit dashboard for exploring CSV datasets. The current release covers a validated CSV loader, a synthetic demo dataset, interactive Overview, Dataset Explorer, Data Quality, Statistics, and Visualizations pages, plus a DuckDB-backed read-only SQL engine and interactive SQL Workspace. Phase 1 adds a reusable, provider-independent LLM client with a Groq implementation. Phase 2 adds deterministic analytical tools with an allowlist-based tool registry, session-independent analysis context, and bounded JSON tool results. Agent orchestration, Python execution, and Streamlit Ask AI integration are intentionally planned for later phases.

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
  - **Visualizations:** interactive chart builder with chart types, explicit date conversion, filters, sorting, formatting, underlying data, analysis report, and CSV/HTML export. Charts can be built from either the **Original dataset** or the last successful **SQL query results** using the data source selector at the top of the page; each source keeps its own configuration, filters, and chart artifacts.
  - **SQL Workspace:** interactive read-only SQL editor against the active dataset (`dataset` table), schema explorer, schema-derived example queries, execution settings, results table with CSV download, **Visualize Results** action, structured errors, and session-only query history. Editor text (including unexecuted edits), last results, executed SQL, settings, and history survive in-session page navigation without auto-rerunning queries; clearing or replacing the dataset resets SQL state.
  - The dashboard never calls external APIs or LLMs automatically; uploaded data stays in the local app session.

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

The suite covers the CSV loader, dashboard helpers, sample dataset structure/financial consistency, session-state reset, redesigned KPI/chart helpers, dtype-aware statistics regression cases, percentage chart scaling, visualization specs/preparation/charts, SQL engine validation, isolation, timeouts and resource limits, Streamlit AppTest rendering/sample loading including the SQL Workspace and SQL result visualizations, the Phase 1 AI configuration and Groq client (mocked responses/exceptions, secret redaction, and network-free isolation), and the Phase 2 tool registry, dataset/SQL/chart tools, output budgets, context independence, and a local no-LLM end-to-end sequence.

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

## Visualizing SQL results

When a query succeeds and returns at least one row and one column, **Visualize Results** appears beside **Download CSV** and **Clear Results**. Clicking it opens **Visualizations** with **SQL query results** selected and makes the raw result DataFrame available to the existing chart engine. The SQL query is **not re-executed**: the page uses the exact stored `SqlQueryResult` and shows its row count, column count, and the executed SQL inside the collapsed **View source SQL** expander (not the current editor text).

- The **Data source** selector defaults to **Original dataset** and offers **SQL query results** only when a valid, non-empty result exists. Switching between sources never carries column selections or filters across; each source has independent chart configuration, filters, widget keys, and generated chart/export state.
- SQL results default to the explicit **None (raw values)** aggregation with **No sorting**, so already-aggregated query output is plotted row-by-row without silent re-aggregation, top-N truncation, or inference from column names/SQL text. Standard aggregations remain available when you want further grouping.
- A new query result invalidates only the SQL chart state (using a monotonic result-generation identifier, so even results with identical column names and row counts are distinguished). A failed, empty, or cleared result, or a dataset change/clear, drops stale SQL charts/exports and falls back to **Original dataset** with a notice. Neither the original dataset nor the SQL result DataFrame is mutated.
- Truncated SQL results display the warning `This chart is based on a truncated SQL result and may not represent the complete query output.` in the UI, preparation report, figure metadata, and HTML export; the query is never automatically re-run with a higher row limit.
- Plotting payloads convert `Decimal` and high-precision numeric values to 64-bit floats for Plotly with a precision warning; underlying data previews and CSV exports preserve the original raw values and dtype-faithful types (including `Decimal`, nullable integers, dates, booleans, and missing values).

## AI client (Phase 1)

A reusable, provider-independent chat completion client is available in `src/ai/`. It is independent of Streamlit and is not wired into the dashboard yet.

| Module | Responsibility |
| --- | --- |
| `src/ai/client.py` | `LLMClient` protocol: a single `complete(LLMRequest) -> LLMResponse` method |
| `src/ai/config.py` | `GroqConfig` and `load_groq_config()` for `GROQ_API_KEY` / `GROQ_MODEL` |
| `src/ai/schemas.py` | Provider-independent `ChatMessage`, `ToolCall`, `ToolDefinition`, `LLMRequest`, `LLMResponse`, `TokenUsage` |
| `src/ai/groq_client.py` | `GroqClient` backed by the official `groq` SDK |
| `src/ai/exceptions.py` | Controlled `AIClientError` hierarchy and `redact_secrets()` |

**Optional configuration.** Copy `.env.example` to `.env` and set `GROQ_API_KEY`, or export it in the environment. `GROQ_MODEL` defaults to `openai/gpt-oss-120b`. Environment variables take precedence over `.env`; no credentials are loaded at import time or when using the existing non-AI features. Missing credentials raise `AIConfigurationError` only when AI functionality is used.

**Quota and privacy boundaries.** The SDK is created with `max_retries=0`, there are no automatic retry loops, `stream=False`, requests are bounded (`max_completion_tokens` defaults to 1,024, capped at 4,096; `timeout_seconds` defaults to 30s, capped at 120s), and `temperature` is only sent when explicitly provided. Tool definitions and tool calls are passed through without executing tools. The client never sends dataset contents, environment variables, filesystem data, or application secrets unless the caller explicitly puts them in `request.messages`. Provider exceptions are translated into controlled errors with user-facing messages that never include credentials or raw provider payloads.

**Usage example (with fake credentials and a mocked SDK client; no API call):**

```python
from types import SimpleNamespace

from src.ai import (
    ChatMessage,
    GroqClient,
    GroqConfig,
    LLMRequest,
    ToolDefinition,
)
from groq.types.chat.chat_completion import ChatCompletion, Choice
from groq.types.chat.chat_completion_message import ChatCompletionMessage
from groq.types.completion_usage import CompletionUsage

fake_response = ChatCompletion(
    id="chatcmpl-fake",
    choices=[
        Choice(
            finish_reason="stop",
            index=0,
            message=ChatCompletionMessage(role="assistant", content="Hello!"),
        )
    ],
    created=0,
    model="openai/gpt-oss-120b",
    object="chat.completion",
    usage=CompletionUsage(prompt_tokens=8, completion_tokens=2, total_tokens=10),
)
fake_sdk = SimpleNamespace(
    chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: fake_response))
)

client = GroqClient(
    GroqConfig(api_key="gsk_fake_credentials_only"), client=fake_sdk
)
response = client.complete(
    LLMRequest(
        messages=[
            ChatMessage(role="system", content="You are a data analyst."),
            ChatMessage(role="user", content="Say hello"),
        ],
        tools=[
            ToolDefinition(
                name="run_sql",
                description="Run a read-only SELECT query",
                parameters={"type": "object", "properties": {"sql": {"type": "string"}}},
            )
        ],
        max_completion_tokens=256,
        timeout_seconds=10.0,
    )
)
print(response.content)                      # Hello!
print(response.usage.total_tokens)           # 10
print(response.model, response.finish_reason, response.duration_seconds)
```

With real credentials configured, omit `config` and `client` (`client = GroqClient()`); credentials are loaded lazily from environment variables or `.env`. Tool-call responses preserve `ToolCall.id`, `.name`, and raw JSON `.arguments`; `LLMResponse.content` may be `None` when the model returns only tool calls.

**Error handling and token tracking.** All failures are raised as `AIClientError` subclasses with `code` attributes: `AIConfigurationError`, `AIAuthenticationError`, `AIRateLimitError`, `AITimeoutError`, `AIConnectionError`, `AIInvalidRequestError` (including invalid model), `AIProviderError`, and `AIMalformedResponseError`. Provider exceptions are never chained (`raise ... from None`), so credentials and response bodies cannot leak through tracebacks. `LLMResponse` reports provider token counts in `TokenUsage` (unavailable fields remain `None` rather than being invented), the response model, `finish_reason`, and measured request `duration_seconds` in wall-clock seconds.

## Analytical tools (Phase 2)

A deterministic, allowlist-based tool layer lives in `src/ai/tools/`, `src/ai/context.py`, and `src/ai/tool_schemas.py` (re-exported by `src/tools.py`). It is independent of Streamlit and Groq, never reads `.env`, never calls an LLM, and never executes tools automatically.

| Module | Responsibility |
| --- | --- |
| `src/ai/context.py` | `AnalysisContext`, `ChartArtifact` and bounded local artifact storage |
| `src/ai/tool_schemas.py` | `ToolResult`, `ToolExecutionData`, `ToolError`, strict JSON handling and budget enforcement |
| `src/ai/tools/registry.py` | `ToolRegistry`, `ToolRegistryConfig`, JSON/schema validation and dictionary-based dispatch |
| `src/ai/tools/dataset_tools.py` | `get_dataset_schema` and `get_dataset_profile` handlers/definitions |
| `src/ai/tools/sql_tools.py` | `execute_sql` handler/definition routed through `src.sql_engine` |
| `src/ai/tools/chart_tools.py` | `create_chart` handler/definition routed through `src.visualization` |

**Registered tools (4):**

| Tool | Arguments | Behavior |
| --- | --- | --- |
| `get_dataset_schema` | `{}` | Registered SQL table name (`dataset`), row/column counts, column names, pandas/DuckDB dtypes, and missing counts from `sql_engine.get_schema`; no raw rows |
| `get_dataset_profile` | `{"columns"?: string[]}` | Dimensions, missing values, duplicate rows, numeric descriptive statistics, categorical cardinality; validates selected columns, explicitly lists omissions, no raw rows or categorical values |
| `execute_sql` | `{"sql": string}` | Read-only query via `src.sql_engine.execute_query(SqlQueryRequest)`, trusted defaults of 100 max returned rows, 5s timeout, 20 model-facing preview rows; stores full result locally with a `result_id` |
| `create_chart` | `{"source": "original_dataset" \| "sql_result", "sql_result_id"?: string, "chart_spec": object}` | Validates `ChartSpec` against the chosen source, builds a real Plotly figure locally, stores it in context, returns compact metadata only |

**Boundaries and lifecycle:**

- `AnalysisContext` is constructed by trusted application code for one session; it keeps a defensive deep copy of the active DataFrame, optional precomputed metadata/statistics, `dataset_id`, current `SqlQueryResult`/`result_id`, and bounded chart artifacts. No global mutable state exists, and the original DataFrame is never mutated.
- `ToolRegistry.execute(ToolCall, AnalysisContext)` validates raw JSON arguments (rejecting unknown tools, duplicate registrations, malformed JSON, unexpected fields, invalid types, non-finite numbers, and oversized payloads) and dispatches through a plain name-to-handler dictionary. There is no `eval`, `exec`, dynamic import or unrestricted `getattr` dispatch.
- `ToolResult` preserves `tool_call_id` on success and failure, serializes strictly with `allow_nan=False`, and converts directly to `ChatMessage(role="tool")` JSON content. Model-facing output defaults to an 8 KiB budget; oversized payloads are truncated deterministically with `truncated=True`, an explicit warning, and an `omitted` list of dropped fields/ranges. Full SQL frames, figures, and prepared DataFrames stay local in `AnalysisContext`.
- Failed or replacement `execute_sql` calls invalidate the previous SQL result and all SQL-derived chart artifacts; `create_chart` rejects unknown, missing or stale `result_id` values. `Decimal` and large integers are preserved exactly in stored results and converted to JSON-safe strings/integers in previews.
- Security note: the SQL worker is a defense-in-depth control for controlled local use, not a complete public/multi-tenant deployment sandbox. Tool arguments, SQL text, and dataset contents are treated as untrusted data, never instructions.

**Usage example (local, no LLM or network calls):**

```python
import json

from src.ai import AnalysisContext, ToolCall, build_default_registry
from src.data_loader import get_dataset_metadata, get_descriptive_statistics, load_csv
from src.ui.sample_data import SAMPLE_DATASET_PATH

df = load_csv(SAMPLE_DATASET_PATH)
context = AnalysisContext(
    df,
    dataset_metadata=get_dataset_metadata(df),
    descriptive_statistics=get_descriptive_statistics(df),
)
registry = build_default_registry()
print([definition.name for definition in registry.definitions()])

def invoke(call_id, name, arguments):
    result = registry.execute(
        ToolCall(id=call_id, name=name, arguments=json.dumps(arguments)),
        context,
    )
    assert result.success, result.error
    return result

invoke("call-1", "get_dataset_schema", {})
invoke("call-2", "get_dataset_profile", {"columns": ["country", "revenue"]})
sql = invoke(
    "call-3",
    "execute_sql",
    {
        "sql": (
            "SELECT country, ROUND(SUM(revenue), 2) AS total_revenue "
            "FROM dataset GROUP BY country ORDER BY total_revenue DESC"
        )
    },
)
result_id = sql.to_dict()["data"]["result_id"]
chart = invoke(
    "call-4",
    "create_chart",
    {
        "source": "sql_result",
        "sql_result_id": result_id,
        "chart_spec": {
            "chart_type": "bar",
            "x": "country",
            "y": "total_revenue",
            "aggregation": "none",
        },
    },
)
print(chart.to_chat_message())  # ChatMessage(role="tool", content=JSON, tool_call_id="call-4")
print(context.get_chart_artifact(chart.to_dict()["data"]["chart_id"]).figure)
```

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
│   ├── ai/                        # Phase 1 LLM client + Phase 2 analytical tools
│   │   ├── __init__.py            # Public API re-exports
│   │   ├── client.py              # LLMClient provider-independent protocol
│   │   ├── config.py              # GroqConfig, load_groq_config (env + .env)
│   │   ├── schemas.py             # Typed request/response/tool dataclasses
│   │   ├── groq_client.py         # Groq SDK implementation
│   │   ├── exceptions.py          # Controlled errors and secret redaction
│   │   ├── context.py             # Session-independent AnalysisContext
│   │   ├── tool_schemas.py        # ToolResult, ToolError, JSON/budget handling
│   │   └── tools/                 # Allowlist registry and deterministic tool handlers
│   │       ├── __init__.py        # build_default_registry
│   │       ├── registry.py        # Validation and allowlist dispatch
│   │       ├── dataset_tools.py   # get_dataset_schema, get_dataset_profile
│   │       ├── sql_tools.py       # execute_sql
│   │       └── chart_tools.py     # create_chart
│   ├── sql_engine.py              # Read-only DuckDB SQL API, validation, schemas
│   ├── sql_engine_worker.py       # Isolated worker entrypoint
│   ├── tools.py                   # Phase 2 compatibility re-exports
│   ├── visualization/             # Chart specs, dtypes, filters, preparation, rendering
│   └── ui/
│       ├── chart_builder.py       # Chart configuration helpers
│       ├── components.py          # KPI/table/chart helpers
│       ├── layout.py              # Sidebar, styles, page header
│       ├── sample_data.py         # Sample path and documentation
│       ├── state.py               # Session state and load actions
│       ├── theme.py               # Centralized design tokens and CSS
│       ├── viz_sources.py         # Source selection, metadata and SQL chart state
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
    ├── test_sql_workspace.py
    ├── test_sql_visualizations.py
    ├── conftest.py                # Shared isolated AI test fixture
    ├── test_ai_config.py
    ├── test_ai_groq_client.py
    ├── test_ai_tool_registry.py
    ├── test_ai_dataset_tools.py
    ├── test_ai_sql_tools.py
    ├── test_ai_chart_tools.py
    ├── test_ai_context_isolation.py
    └── test_ai_phase2_e2e.py
```

## Roadmap

- [x] Repository, Conda environment, dependencies, and project structure
- [x] Validated CSV loader with metadata and descriptive statistics
- [x] Synthetic sample dataset and generator
- [x] Streamlit dashboard with Overview, Dataset Explorer, Data Quality, and Statistics
- [x] Visualizations page with configurable charts
- [x] Read-only DuckDB SQL engine with worker isolation, timeouts, and resource limits
- [x] SQL Workspace page with schema explorer, dynamic examples, results, errors, and query history
- [x] Visualize SQL query results in the Chart Builder without re-running queries
- [x] Phase 1: provider-independent LLM client with Groq implementation
- [x] Phase 2: deterministic analytical tools and allowlist registry (no LLM calls)
- [ ] Python analysis execution
- [ ] Agent orchestration and tool selection
- [ ] Ask AI natural-language analysis (no external services connected yet)
- [ ] Additional formats/sources and deployment polish

## Current limitations

- CSV row validation scans rows incrementally but still reads the source into memory as text; it is not a fully streaming loader.
- The Ask AI page remains an explicit placeholder. The Phase 1 AI client and Phase 2 tool registry are Python APIs only; there is no Streamlit integration, agent orchestration, automatic tool execution, conversation memory, or automatic dataset sending yet. Tool outputs are data, not instructions, and a future orchestration layer must keep that boundary.
- The SQL engine is read-only (`SELECT` / `WITH ... SELECT` against `dataset`), runs in a local worker process for controlled development, and is not a full OS-level sandbox for untrusted or multi-tenant use. The Phase 2 tool layer reuses these controls with conservative defaults (100 returned rows, 5s timeout, 20 preview rows) and does not add a separate OS sandbox.
- Visualizing SQL results reuses the last successful query result in session memory; truncated results are not automatically re-run with a higher limit. Plotly payloads convert `Decimal`/high-precision values to 64-bit floats (with a warning), while the underlying data view and CSV export keep raw values.
- Query history is kept in session memory only (last 20 executions) and is not written to disk.
- No Python execution engine is implemented.
- The dashboard is designed for local, single-session use; dataset state is not persisted after the browser session ends.
