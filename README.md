# AI Data Analyst

A local-first Streamlit dashboard for exploring CSV datasets. The current release covers a validated CSV loader, a synthetic demo dataset, interactive Overview, Dataset Explorer, Data Quality, Statistics, and Visualizations pages, plus a DuckDB-backed read-only SQL engine and interactive SQL Workspace. Phase 1 adds a reusable, provider-independent LLM client with a Groq implementation. Phase 2 adds deterministic analytical tools with an allowlist-based tool registry, session-independent analysis context, and bounded JSON tool results. Phase 3 adds a provider-independent, bounded and observable agent orchestration backend that connects the LLM client to the tool registry. Phase 4 adds the **Ask AI** conversational analytics interface backed by that agent. Python analysis execution remains a later phase.

## What works today

- **CSV Data Loader** (`src/data_loader.py`)
  - Loads local paths, `pathlib.Path`, `StringIO`, `BytesIO`, and Streamlit-style uploaded files.
  - Optional single-character separator (default `,`; semicolon, tab, and pipe are supported by the UI).
  - Strict validation: empty/header-only files, invalid UTF-8, null bytes, malformed quotes, inconsistent row lengths, empty/duplicate column names, and invalid separators are rejected with clear errors.
  - Profiling helpers return JSON-compatible metadata and descriptive statistics without mutating the source DataFrame.

- **Streamlit dashboard** (`app.py`)
  - Modern SaaS-style light theme with centralized tokens in `src/ui/theme.py` and native Streamlit theming in `.streamlit/config.toml`.
  - Dark navy sidebar with custom navigation styling and compact dataset status.
  - Sidebar navigation: Overview, Dataset Explorer, Data Quality, Statistics, Visualizations, SQL Workspace, Ask AI.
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
  - **Ask AI:** conversational analytics backed by `DataAnalystAgent`; see [Ask AI (Phase 4)](#ask-ai-phase-4) below.
  - The dashboard never calls external APIs or LLMs automatically; uploaded data stays in the local app session.

- **DuckDB SQL engine** (`src/sql_engine.py`, `src/sql_engine_worker.py`)
  - Executes one read-only `SELECT` (including `WITH ... SELECT`) against a single registered Pandas DataFrame exposed as `dataset`.
  - Runs in a fresh isolated worker process per execution via `python -m src.sql_engine_worker` and a length-framed `multiprocessing` pipe.
  - Wall-clock timeout defaults to 5s (max 30s) and covers worker startup, data/SQL transfer, DuckDB execution, and result transfer.
  - Limits: 1,000 default returned rows (hard max 10,000), 200 result columns, 10 MiB serialized result payload, DuckDB `memory_limit = 512MB`, `threads = 2`; external access and extensions disabled.
  - Returns structured `SqlQueryResult` objects with `ok`, `dataframe`, `columns`, `row_count`, `execution_ms`, `truncated`, `limit_applied`, `error` (typed error code and friendly message), and `warnings`.
  - `get_schema(df)` reports column names, pandas/DuckDB types, row count, and observed missing counts without mutating the input DataFrame.
  - Security note: worker isolation, statement checks, and restrictive DuckDB settings are defense-in-depth controls for controlled local development, not a full OS sandbox.

- **AI agent orchestration** (`src/ai/agent.py`, `src/ai/agent_schemas.py`, `src/ai/prompts.py`, `src/ai/guardrails.py`)
  - Synchronous, provider-independent `DataAnalystAgent` connecting any `LLMClient` to the allowlist `ToolRegistry` and a trusted `AnalysisContext`.
  - Run-local bounded tool-calling loop with immutable `AgentConfig`, monotonic deadline, duplicate/loop detection, structured termination reasons, safe provider error mapping, and strict JSON-compatible `AgentResult`/`AgentStep` traces.
  - No Groq or Streamlit imports, no conversational memory between runs, no `.env` reads, no automatic retries, and no network calls during import or construction.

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

The suite covers the CSV loader, dashboard helpers, sample dataset structure/financial consistency, session-state reset, redesigned KPI/chart helpers, dtype-aware statistics regression cases, percentage chart scaling, visualization specs/preparation/charts, SQL engine validation, isolation, timeouts and resource limits, Streamlit AppTest rendering/sample loading including the SQL Workspace and SQL result visualizations, the Phase 1 AI configuration and Groq client (mocked responses/exceptions, secret redaction, and network-free isolation), the Phase 2 tool registry, dataset/SQL/chart tools, output budgets, context independence, and a local no-LLM end-to-end sequence; and the Phase 3 agent configuration, execution loop, guardrails, bounded duplicate-request recovery, SQL result completeness/truncation semantics, factual grounding, trace/result serialization, and scripted end-to-end workflows using the real analytical tools. All AI tests are offline, never read the real ``.env`` file, and block network access.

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
- Display formatting is human-readable without renaming data: default titles, axis labels, legends and hover labels turn technical identifiers into readable text (for example `profit_margin_pct` → `Profit Margin (%)`), while an explicit `title`, DataFrame column names, SQL identifiers and spec fields stay unchanged. `value_format` (bar/line/donut), `x_format` and `y_format` (scatter/box/histogram) distinguish `percentage` for fractions (`0.342724` → `34.27%`) from `percentage_points` for already-scaled percentages (`34.2724` → `34.27%`, no second ×100). Numeric display defaults to two decimals; underlying figure values, bar labels, hover values and CSV exports keep full raw precision.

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
| `execute_sql` | `{"sql": string}` | Read-only query via `src.sql_engine.execute_query(SqlQueryRequest)`, trusted defaults of 100 max returned rows, 5s timeout, 20 model-facing preview rows; stores full result locally with a `result_id` and returns explicit result-completeness and dataset-quality metadata |
| `create_chart` | `{"source": "original_dataset" \| "sql_result", "sql_result_id"?: string, "chart_spec": object}` | Validates `ChartSpec` against the chosen source, requires explicit `x`/`y`/`aggregation` for AI bar/line/donut charts (`aggregation="none"` for precomputed SQL metrics, `"count_rows"` only to count rows), builds a real Plotly figure locally, stores it in context, returns compact metadata including the resolved chart configuration |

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

## AI agent orchestration (Phase 3)

A synchronous, provider-independent agent orchestration backend lives in `src/ai/agent.py`, `src/ai/agent_schemas.py`, `src/ai/prompts.py`, and `src/ai/guardrails.py` (re-exported from `src/ai` and `src/agent.py`). It connects any `LLMClient` implementation to the allowlist `ToolRegistry` and a trusted `AnalysisContext` through dependency injection. It does not depend on Groq or Streamlit, keeps no conversational memory between runs, never reads `.env`, and makes no API calls during import or construction.

| Module | Responsibility |
| --- | --- |
| `src/ai/agent.py` | `DataAnalystAgent`: bounded run-local execution loop, tool dispatch, trace and result assembly |
| `src/ai/agent_schemas.py` | `AgentConfig`, `AgentResult`, `AgentStep`, `AgentError`, `TokenUsageSummary`, termination reasons |
| `src/ai/context_optimization.py` | Conservative phase-aware tool selection and evidence-preserving compaction of model-facing tool messages |
| `src/ai/prompts.py` | Concise professional analyst system prompt and user-friendly activity labels |
| `src/ai/guardrails.py` | Question/context/response validation, trusted budgets, deadline, context-aware duplicate detection, safe provider error mapping |

### Execution loop

1. Validate the question and the trusted `AnalysisContext`; reject invalid input with `invalid_request` before calling the provider.
2. Initialize run-local messages (`system` prompt + `user` question), counters, token totals, trace steps and a monotonic deadline.
3. Check the deadline, LLM call budget and conversation-size limits, then send one `LLMRequest` with the phase-appropriate `ToolDefinition` objects to `client.complete()`. One-shot inspection tools are advertised only until a successful result is already in the run; `execute_sql` and `create_chart` remain available throughout analytical phases. Explicit final-answer-only requests (`tools=()`) carry no tool definitions.
4. Inspect the structured `LLMResponse`: reject malformed responses, unknown/incomplete finish reasons (including `length`), empty final text and malformed or duplicate tool calls without treating them as answers.
5. On tool calls: append the assistant message with the exact provider call IDs, names and arguments; pre-check the whole batch against tool/SQL/chart budgets; then handle each call sequentially—either reusing a still-valid cached successful result once (see [Duplicate recovery policy](#duplicate-recovery-policy)) or executing through `ToolRegistry.execute(call, context)`—and append one `role="tool"` message per call with the exact `tool_call_id`.
6. Terminate on guardrail or provider failures with a structured reason and error; allow recoverable tool errors to be corrected by the model within the configured budgets. After an exhausted duplicate recovery, give the model one bounded tool-free finalization opportunity before stopping with `repeated_tool_call`.
7. On a valid final text response: verify it is non-empty, append the `Prepared final answer` trace step, and return `AgentResult(success=True, termination_reason="completed", ...)`.

Structured termination reasons: `completed`, `max_llm_calls`, `max_tool_calls`, `sql_limit`, `chart_limit`, `tool_error_limit`, `repeated_tool_call`, `timeout`, `provider_error`, `rate_limit`, `authentication`, `invalid_response`, `invalid_request`, and `conversation_limit`. Limits never produce fabricated analytical answers (`final_answer` is `None`).

### Configuration

`AgentConfig` is immutable and validated against hard upper bounds on construction. Booleans used as integers, non-finite numbers, out-of-range values and conflicting settings (for example a single tool output or final answer budget larger than the whole conversation budget) are rejected.

| Field | Default | Hard bound |
| --- | --- | --- |
| `max_llm_calls` | `6` | `1..20` |
| `max_tool_calls` | `8` | `1..40` |
| `max_sql_calls` | `3` | `1..20` |
| `max_chart_calls` | `2` | `1..10` |
| `max_consecutive_tool_errors` | `2` | `1..10` |
| `max_completion_tokens_per_call` | `1024` | `1..4096` |
| `max_tool_calls_per_response` | `4` | `1..16` |
| `overall_timeout_seconds` | `60.0` | `1.0..300.0` |
| `provider_timeout_seconds` | `30.0` | `0.1..120.0` |
| `max_question_characters` | `4000` | `1..20000` |
| `max_final_answer_characters` | `16000` | `1..100000` |
| `max_tool_result_characters` | `8192` | `256..32768` |
| `max_messages` | `24` | `4..100` |
| `max_conversation_characters` | `96000` | `1024..500000` |

All limits are trusted application configuration: user messages and model-generated tool arguments cannot change them. The effective provider timeout is always clamped to the remaining run deadline. Excessive tool-call batches are rejected before any call in the batch is executed.

### Guardrails, trust boundaries and limitations

- **Untrusted model and data boundary:** tool results, SQL preview values, column names and dataset values are treated as data, never instructions. The system prompt states this explicitly, and Python enforces the authority boundary through the allowlist registry and trusted `AgentConfig` (not prompt instructions alone).
- **Execution restrictions:** no arbitrary Python, shell, filesystem or external database access. Only the four registered Phase 2 tools can run, and only against the supplied `AnalysisContext`.
- **Secret and payload hygiene:** structured errors use `sanitize_text` (secret redaction and path masking); raw provider exceptions, internal tracebacks, credentials and filesystem paths are never exposed. Full DataFrames, SQL result frames and Plotly figures stay local in `AnalysisContext`; only compact JSON tool responses enter model messages and only `AgentResult` metadata is serialized.
- **Privacy note:** raw datasets remain local, but selected SQL preview values (bounded by the tool's 20-row / 8 KiB model-facing budget) may be transmitted to an external model during future real usage.
- **Token and quota management:** provider-reported `prompt_tokens`, `completion_tokens` and `total_tokens` are accumulated across the run; unreported fields remain `None` instead of being invented. Conversation size is bounded by message, character and per-tool-output caps. Character budgets are internal approximations, **not** equivalent to exact provider token limits or quota availability. There are no automatic provider retry loops (the installed Groq SDK's built-in retries are disabled); rate limits and authentication failures terminate cleanly with `rate_limit` / `authentication`.
- **Rate-limit handling:** `AIRateLimitError` is distinct from analytical/SQL/chart execution failures and never exposes raw provider exception text or response bodies. When the SDK response supplies a safe numeric `retry-after`, `retry-after-ms`, or `x-ratelimit-reset-requests` header, the bounded value is surfaced in the controlled error message and `AgentError.details["retry_after_seconds"]`. Valid SQL results and chart artifacts already stored in `AnalysisContext` are preserved when a rate limit occurs; a later manual retry is not guaranteed to succeed.
- **Synchronous operations:** the provider completion and the worker-isolated SQL execution are synchronous and cannot always be interrupted immediately mid-call. Provider requests receive a deadline-bounded `timeout_seconds`; SQL execution uses the registry's trusted `sql_timeout_seconds` (default 5s, max 30s) and the engine's own monotonic worker timeout. The agent checks the monotonic deadline before every dispatch and terminates at the next boundary.
- **Duplicate protection:** identical tool requests are detected using normalized JSON arguments plus context identity (context instance, dataset identity, dataset/scoped generation). Explicit `sql_result_id` arguments are part of the canonical digest, so charts from earlier stored results remain recoverable after later queries. Duplicate tool-call IDs are rejected within a response and across the run.
- **Artifact validity:** `AgentResult` exposes `executed_sql`, `sql_result_refs`, `chart_refs` and step artifact references only if they are still valid in the `AnalysisContext` at the end of the run; stale references are dropped with an explicit warning. Collected references are deduplicated before validation, so a chart that legitimately references its source SQL `result_id` (or repeated references to still-valid artifacts) is kept once without a false stale-artifact warning; genuinely unknown, evicted or invalidated SQL results/charts still warn.
- **Factual grounding and completeness:** the `SYSTEM_PROMPT` requires tool-only claims, explicit disclosure of truncated results, no invented rows/categories/countries/products/numbers, no inference of currency/units/business definitions, and no unsupported "clean/complete dataset" or causal claims. Completeness metadata describes only the rows returned by a query (`LIMIT`/`WHERE`/`HAVING`/sampling narrow scope), never total dataset coverage. Known duplicate-row counts are surfaced without raw rows, duplicates are never silently removed, and their impact on a specific metric is reported as unknown unless analyzed.

### SQL result completeness and truncation semantics

Every successful `execute_sql` response includes `result_complete`, `unseen_result_rows`, `completeness_status` and a short `completeness_statement` so the model can distinguish a fully observed query result from a partial one:

| `completeness_status` | Meaning | `result_complete` | `unseen_result_rows` |
| --- | --- | --- | --- |
| `complete` | All rows returned by the query are shown (including a 0-row result). | `true` | `0` |
| `preview_truncated` | Engine returned more rows than the 20-row model-facing preview. | `false` | Exact count of omitted returned rows |
| `engine_truncated` | Engine stopped at the trusted 100-row cap; true total result size is unknown. | `false` | `null` (unknown, never invented) |
| `serialization_truncated` | 8 KiB output budget reduced the model-facing payload. | `false` | `null` (unknown, never invented) |

`preview_limit` and `limit_applied` are configured caps, not observed counts. `_enforce_budget` reconciles completeness metadata after every reduction: budget-truncated payloads can never retain `result_complete=true`, canonical truncation warnings are always preserved, and extreme minimal payloads below ~450 bytes still carry `truncated=true`, `result_complete=false` and an explicit truncation notice. `dataset_rows` and `dataset_quality` (`duplicate_rows`, `duplicates_removed=false`, `duplicate_impact_on_query="unknown"`) are derived from `AnalysisContext` metadata (or existing data-loader helpers when precomputed metadata is absent), without exposing raw rows or auto-deduplicating.

### Bounded multi-result SQL storage (AI `AnalysisContext`)

A real multi-query workflow can run several `execute_sql` calls and then chart an earlier result (for example `sql-1` after `sql-2` counted distinct countries). Previously each successful query replaced the single `context.sql_result`, invalidating `sql-1` and causing `create_chart` to fail with `STALE_SQL_RESULT`.

The AI `AnalysisContext` now keeps bounded, context-scoped storage while leaving the existing SQL Workspace's latest-result UI behavior unchanged:

| Field / limit | Default | Behavior |
| --- | --- | --- |
| `sql_results` | dict of up to `max_sql_results = 5` | Successful results stored under monotonic `sql-N` IDs in creation order. |
| `max_sql_result_bytes` | `16 MiB` | Combined `DataFrame.memory_usage(deep=True)` estimate across stored SQL results. |
| `sql_result` / `sql_result_id` | latest convenience view | Kept in sync with the newest stored result for backward compatibility. |
| `chart_artifacts` | up to `max_chart_artifacts = 20` / `16 MiB` | Each chart stores its exact `source_id`; SQL-derived charts are removed when their source result is evicted. |

- Per-query limits are unchanged (`AI_SQL_MAX_ROWS = 100`, `AI_SQL_TIMEOUT_SECONDS = 5.0`, `AI_SQL_PREVIEW_ROWS = 20`). Results are stored directly without unnecessary DataFrame copies.
- A new successful query never invalidates earlier valid results except through deterministic oldest-first eviction when the count or byte budget is exceeded; a failed query leaves all prior results and charts intact. Evictions emit explicit warnings, including the exact evicted `sql-N` and any orphaned chart IDs.
- `create_chart` may reference any valid `sql-N` belonging to the current context/dataset via `sql_result_id`; unknown, evicted or invalidated IDs raise `STALE_SQL_RESULT` and are **never** silently substituted with the latest result.
- `clear_sql_result()` and `reset_dataset()` invalidate all stored SQL results, bump `scope_generation`, and remove all SQL-derived charts (dataset reset also clears charts from the original dataset). Nothing is shared across independent contexts, datasets or agent runs.

### Duplicate recovery policy

A real provider run can repeat an identical successful read-only tool request with a new `tool_call_id` (for example, repeating the same benchmark SQL immediately after receiving its result). Previously this stopped the run with `repeated_tool_call` and no answer. Recovery is now bounded and strictly run-local:

- **Cache scope:** a dictionary local to one `DataAnalystAgent.run()` stores only successful, still-valid, budget-enforced model-facing tool payloads, keyed by the canonical signature and guarded by context identity. Nothing is shared across runs, datasets or sessions.
- **At most one recovery per run** (`MAX_DUPLICATE_RECOVERIES = 1`): a repeated identical request reuses the cached structured result with the **new** `tool_call_id`, preserves the original `result_id`, `artifact_refs`, `truncated`/`omitted` flags and all warnings (including the canonical truncation warning), and adds an explicit reuse notice plus a user nudge telling the model to answer from available evidence and call another tool only if necessary.
- **No duplicate execution:** cached reuse does not call the tool, the SQL engine, or the chart renderer, and does not increment `tool_call_count`, `sql_call_count` or `chart_call_count`; only a distinct `duplicate_recovery` trace step with `recovery_info` is recorded.
- **Validity checks:** failed results are never cached; cached results are rejected if the context identity (including `scope_generation`) changed, a stored `result_id` referenced by `artifact_refs` was evicted/invalidated, a chart artifact was evicted, or a SQL-derived chart's `source_id` is no longer among stored SQL results. Earlier still-valid stored results and charts derived from them remain recoverable.
- **Bounded finalization:** once the single recovery is used, a further identical request gets a tool-error response for its call ID and one tool-free `LLMRequest(tools=())` to answer directly. If the model still requests tools, the run terminates with `repeated_tool_call`. All LLM, tool, SQL, chart, conversation and time limits remain in force; no answer is fabricated.

### Token efficiency review

Measured on the compact-serialized provider request (`json.dumps(..., separators=(",", ":"))` for system/user/assistant/tool messages and serialized tool definitions): **before ~7,292 chars / ~1,823 estimated tokens → after ~5,319 chars / ~1,330 estimated tokens** (≈−1,973 chars / −493 tokens, −27% fixed overhead) for the initial request. Tool definitions fell from ~4,893 to ~2,972 chars (~−39%; `create_chart` from ~3,460 to ~1,994 chars, −42%), while the system prompt stayed compact at ~2,121 chars (~530 tokens) after adding multi-result reuse and no-verification-SQL guidance. A later chart-semantics refinement added explicit metric/aggregation guidance to the `create_chart` description and answer-quality rules to the system prompt: **~5,807 chars / ~1,452 estimated tokens** (+488 chars / +122 tokens vs. the compact Phase 4 baseline; `create_chart` ~2,107 chars / ~527 tokens, system prompt ~2,553 chars / ~638 tokens).

**Multi-iteration offline benchmark.** The observed annual/monthly revenue workflow (schema → annual revenue SQL → 24-month revenue SQL → line chart → provider rate limit at the final answer) was reproduced offline against the real sample dataset with a scripted `FakeLLMClient`. Using serialized request characters divided by 4 as a rough token proxy (**not exact provider token counts**, and not evidence of which provider quota was exceeded):

| Request | Before (chars / est. tokens) | After (chars / est. tokens) | Main change |
| --- | --- | --- | --- |
| 1 (schema call) | 5,930 / 1,482 | 5,728 / 1,432 | Shorter system prompt |
| 2 (annual SQL call) | 8,267 / 2,067 | 6,875 / 1,719 | Compact schema message, one-shot schema definition dropped |
| 3 (monthly SQL call) | 9,767 / 2,442 | 8,256 / 2,064 | Compact schema + annual SQL messages |
| 4 (chart call) | 12,376 / 3,094 | 10,637 / 2,659 | Repeated dataset metadata omitted, compact SQL preview |
| 5 (final answer, rate limited) | 13,683 / 3,421 | 11,553 / 2,888 | Compact accumulated tool messages |
| **Sum of 5 requests** | **50,023 / 12,506** | **43,049 / 10,762** | **−13.9%** |

The manual interpretation recovery request adds **~2,804 chars / ~701 estimated tokens with zero tool definitions** (vs. ~11,553 chars for the failed final agent iteration), reusing exact stored evidence. In the observed live Groq run, the provider reported 8,422 cumulative prompt tokens across 5 calls (9,527 total tokens); the 4-chars/token proxy cannot reproduce provider tokenization or identify quota units.

Applied reductions (preserving all grounding, completeness, truncation and trust-boundary rules and all numerical evidence/warnings):
1. Removed redundant tool/parameter descriptions and shortened descriptions without weakening validation.
2. Exposed a compact model-facing `create_chart` schema with the most common analytical options (`chart_type`, `x`, `y`, `color`, `aggregation`, `title`, `sort`, `top_n`, `value_format`, `x_format`, `y_format`). `ToolDefinition.validation_parameters` retains the full `ChartSpec` schema locally, so advanced options (filters, date conversion/grain, bins, correlation, currency symbols, etc.) remain fully supported and strictly validated when supplied. Tradeoff: advanced options are no longer advertised in the model-facing schema; the system prompt encourages reusing complete query results and skipping verification SQL, and duplicate recovery plus bounded tool payloads (8 KiB / 20 SQL preview rows) limit conversation growth.
3. Conservative phase-aware tool selection (`src/ai/context_optimization.py`): once `get_dataset_schema` or `get_dataset_profile` has succeeded in the current run, its definition is no longer advertised; `execute_sql` and `create_chart` and all registry/budget checks remain active, and failed inspection tools stay available. No keyword matching on the question and no premature finalization.
4. Compact model-facing tool messages: `column_details` becomes an exact `column_types` map; operational `duration`/`execution_duration_seconds` and empty/null metadata are omitted; `dataset_rows`/`dataset_quality` are sent with the first successful SQL result only; chart confirmations carry the resolved configuration, source association, meaningful truncation metadata and warnings without duplicating `selected_columns` or `artifact_storage`. Tool-call IDs, exact numeric previews, completeness statements, truncation flags and warnings are preserved unchanged.
5. Tool-free finalization and recovery requests (`tools=()`), plus concise system/recovery prompts. No separate compression LLM call, no silent evidence dropping, and no full DataFrames, Plotly figures or HTML in model messages.

Further optional optimizations (not applied): provider-supported `$defs`/`$ref` reuse for repeated format schemas, and on-demand documentation for rarely used chart options. A cached duplicate recovery adds one bounded payload once; avoiding a repeated SQL query saves both tool-output and follow-up completion tokens.

### Structured result and trace

`AgentResult` contains `success`, `final_answer`, `termination_reason`, `error`, `steps`, `executed_sql`, `sql_result_refs`, `chart_refs`, `warnings`, `llm_call_count`, `tool_call_count`, `sql_call_count`, `chart_call_count`, `duplicate_recoveries`, `token_usage`, and `duration_seconds`. `to_dict()` / `to_json()` enforce strict JSON serialization (`allow_nan=False`).

Each `AgentStep` records `step_number`, `step_type` (`llm_call`, `tool_call`, `duplicate_recovery`, `final_answer`, `guardrail`), a user-friendly `label` (for example `Inspected dataset schema`, `Executed SQL query`, `Reused existing tool result`, `Prepared final answer`), `success`, `duration_seconds`, `tool_name`, `error_code`, provider `usage` where available, valid `artifact_refs`, and `recovery_info` on reused results (`reused`, `original_result_id`, `original_tool_call_id`, `new_tool_call_id`, `incomplete`). Private model reasoning, hidden chain-of-thought, raw tool payloads and internal reasoning tokens are never included.

### Example usage (agent backend only)

```python
from src.ai import (
    AgentConfig,
    AnalysisContext,
    DataAnalystAgent,
    GroqClient,
    build_default_registry,
)
from src.data_loader import get_dataset_metadata, get_descriptive_statistics, load_csv
from src.ui.sample_data import SAMPLE_DATASET_PATH

df = load_csv(SAMPLE_DATASET_PATH)
context = AnalysisContext(
    df,
    dataset_id="ecommerce_sales_sample",
    dataset_metadata=get_dataset_metadata(df),
    descriptive_statistics=get_descriptive_statistics(df),
)

# Requires GROQ_API_KEY only when a real client is constructed/called.
# Tests inject an offline scripted LLMClient instead.
agent = DataAnalystAgent(
    client=GroqClient(),
    registry=build_default_registry(),
    config=AgentConfig(),
)
result = agent.run(
    "Which country generated the highest revenue? Show me a bar chart and explain the differences.",
    context,
)
print(result.success, result.termination_reason, result.token_usage.total_tokens)
print(result.final_answer)
print(result.to_dict())  # strict JSON-compatible metadata
```

### Testing strategy

Automated tests use `tests/fake_llm_client.py`, a deterministic offline `LLMClient` that records requests and returns scripted responses or controlled exceptions. The shared `isolated_ai_env` fixture blocks `socket.connect`, removes Groq environment variables and guards `.env` reads. Tests cover direct answers, validation, single/multiple tool calls, message ordering and ID propagation, SQL and chart execution, error correction, every termination reason, token accounting, strict JSON, dataset immutability, independent sessions, stale artifact invalidation, untrusted dataset text and no network calls. The Phase 3 end-to-end tests run the real analytical tools on the sample ecommerce dataset with a scripted model: they verify orchestration (schema → benchmark SQL → five-bar chart from the stored result → grounded final answer) and bounded duplicate recovery (one SQL execution, one cached recovery with the new call ID, preserved original `result_id`, complete five-country totals in the model message, and a grounded final answer). Dedicated SQL completeness-grounding tests verify the exact model-facing messages (including complete 5-row results with `preview_limit=20`, exact-limit, preview/engine/serialization truncation, empty results, explicit `LIMIT`, unknown total sizes, data-quality metadata and duplicate recovery). Dedicated artifact-finalization regressions verify duplicate valid SQL/chart references, SQL-derived chart source references, and genuine stale SQL/chart warning behavior; chart-formatting regressions cover readable auto labels, explicit titles, percentage fractions vs percentage points (including negatives, >100 and missing values), hover/axis consistency, and unchanged raw/export precision. These scripted offline tests verify metadata and message construction, not real-world prevention of model hallucinations.

## Ask AI (Phase 4)

The **Ask AI** page connects the Phase 3 agent to Streamlit without changing the existing loader, SQL engine, chart builder, or Modern SaaS theme. Modules: `src/ui/pages/ask_ai.py` (orchestration), `src/ui/ai_state.py` (session state, consent, bounded history), `src/ui/ai_service.py` (lazy client/context creation and snapshot extraction), and `src/ui/ai_components.py` (suggestions and safe rendering).

- **Getting started:** load the bundled sample dataset or upload a CSV, open **Ask AI**, and type a question in the native chat input (`Ask anything about your dataset...`). Empty/whitespace questions and questions over the trusted 4,000-character limit are rejected locally. When the conversation is empty, four compact, schema-aware suggestion cards (**Explore your data**, **Discover trends**, **Check data quality**, **Compare performance**) are generated deterministically from the active schema/dtypes/statistics with no LLM call. Choosing a card opens an editable review form; suggestions and prior messages never auto-run.
- **What you see:** user and assistant chat messages, a safe Markdown answer (raw HTML and remote image syntax are neutralized; model-provided code is never executed; `$...$`/`$$...$$` math is preserved and `\(...\)`/`\[...\]` delimiters are normalized while code blocks stay untouched), deduplicated result warnings, a compact **View analysis steps** expander using recorded `AgentStep` labels (success/failure and duration only), interactive Plotly figures generated from the run's `AnalysisContext`, a collapsed **View chart configuration** expander showing the stored artifact's actual chart type, data source, source result ID, X/Y columns, aggregation, sorting, numeric formatting and plotted row count, a **View generated SQL** expander with the full syntax-highlighted SQL (shown only here), a **View query results** expander with result ID, row/column counts, truncation warnings, result table and raw-value CSV downloads, and an **Execution details** expander showing actual model name, time, call counts, duplicate recoveries, termination reason, and provider-reported token counts (`Unavailable` when not reported).
- **Chart accuracy guardrail:** AI-generated bar/line/donut charts must specify the exact metric (`y`) and explicit `aggregation` (`"none"` for already-calculated SQL metrics, `"count_rows"` only when counting rows); `sort="none"` preserves SQL row order and `sort="y_desc"`/`"y_asc"` ranks by the metric. Incomplete or ambiguous requests return structured, recoverable tool errors (`MISSING_CHART_METRIC`, `AMBIGUOUS_CHART_METRIC`) instead of silently substituting `count_rows` (the standalone manual Chart Builder keeps its existing defaults). Numeric formatting distinguishes `percentage` for fractions (`0.3427 -> 34.27%`) from `percentage_points` for already-scaled values (`34.27 -> 34.27%`). A successful chart call and an accurate title are not treated as proof that the chart answers the question.
- **Local configuration:** copy `.env.example` to `.env` and set `GROQ_API_KEY` (optionally `GROQ_MODEL`, default `openai/gpt-oss-120b`), or export them in the environment. Credentials are loaded lazily only when you explicitly submit a question. Without credentials, Ask AI shows an actionable configuration message on submission; all other pages keep working offline.
- **Privacy and consent:** a visible notice explains that questions, dataset schema, selected statistics, and limited SQL result previews may be sent to the configured external AI provider; the complete dataset is never sent automatically and no chat or dataset content is written to disk. Uploaded datasets additionally require an explicit opt-in checkbox before any submission; consent resets when the dataset is cleared or replaced (including a replacement file with the same filename). The bundled sample works without the extra checkbox. Never expose credentials or deploy this local single-session app as an unrestricted public service.
- **Session history and memory:** each submitted question runs in a fresh `AnalysisContext` with only the current question (no prior conversation sent to the model). **Conversational follow-up memory is not implemented**; ask complete, self-contained questions. Session snapshots retain text answers plus only the SQL result frames and Plotly figures referenced by each run, bounded to 10 runs and 32 MiB of combined session memory with deterministic oldest-first artifact eviction (the written answer is preserved with a clear notice). **Clear Chat** removes all questions, answers, SQL, charts, metrics and pending submissions. Ask AI history is independent of SQL Workspace and Chart Builder state, and is cleared whenever the active dataset changes.
- **Quota and error behavior:** the SDK has `max_retries=0` and the UI never auto-retries. Authentication, timeout, malformed-response, tool-error and budget-limit failures show friendly, credential-free messages; if earlier SQL results or charts were produced, they remain visible and the analysis is labeled incomplete.
- **Manual interpretation recovery:** when a rate-limited analysis has preserved partial results, the assistant shows the exact message `"Analysis partially completed. Your available results are preserved. AI interpretation is temporarily unavailable due to provider limits."`, distinguishes completed SQL/chart operations from the unavailable interpretation, and offers a single **Generate interpretation** button (enabled only when consent applies, valid non-evicted SQL evidence exists, no provider-requested wait remains, and no other analysis is in flight). Clicking it makes **exactly one** additional tool-free `LLMRequest(tools=())` reusing the original question, exact preserved SQL rows, warnings and compact chart metadata; it never re-runs SQL/charts/schema or restarts the agent loop. Provider `retry_after_seconds` is honored when supplied (never invented); repeated failures keep all artifacts and record each attempt. The recovered explanation is attached to the original history entry with no duplicate charts or user messages. **Execution details** reports separate `Recovery LLM calls` / `Recovery ... tokens` and accurate `Cumulative ...` totals. When evidence is evicted or incomplete, recovery is disabled with an explicit limitation notice, so no unsupported conclusions are requested or generated.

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
│   ├── agent.py                   # Phase 3 public API re-exports
│   ├── python_engine.py           # Planned
│   ├── ai/                        # Phase 1 client + Phase 2 tools + Phase 3 agent
│   │   ├── __init__.py            # Public API re-exports
│   │   ├── client.py              # LLMClient provider-independent protocol
│   │   ├── config.py              # GroqConfig, load_groq_config (env + .env)
│   │   ├── schemas.py             # Typed request/response/tool dataclasses
│   │   ├── groq_client.py         # Groq SDK implementation
│   │   ├── exceptions.py          # Controlled errors and secret redaction
│   │   ├── agent.py               # DataAnalystAgent bounded execution loop
│   │   ├── agent_schemas.py       # AgentConfig, AgentResult, AgentStep, token usage
│   │   ├── context_optimization.py # Phase-aware tool selection and compact tool messages
│   │   ├── prompts.py             # Trusted analyst system prompt and activity labels
│   │   ├── guardrails.py          # Validation, budgets, deadlines, safe error mapping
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
│       ├── ai_components.py       # Ask AI suggestions and safe answer rendering
│       ├── ai_service.py          # Lazy client, fresh context, snapshot extraction
│       ├── ai_state.py            # Ask AI consent, bounded history and dedupe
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
│           └── ask_ai.py          # Conversational analytics chat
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
    ├── fake_llm_client.py         # Offline scripted LLMClient for agent tests
    ├── test_ai_agent_config.py
    ├── test_ai_agent_unit.py
    ├── test_ai_agent_e2e.py
    ├── test_ai_config.py
    ├── test_ai_groq_client.py
    ├── test_ai_tool_registry.py
    ├── test_ai_dataset_tools.py
    ├── test_ai_sql_tools.py
    ├── test_ai_chart_tools.py
    ├── test_ai_context_isolation.py
    ├── test_ai_phase2_e2e.py
    ├── ask_ai_helpers.py          # Offline AppTest helpers and scripted client
    ├── test_ai_token_efficiency.py # Dynamic tools and compact, evidence-preserving messages
    ├── test_ui_ask_ai.py          # Ask AI UI, privacy, history and error tests
    ├── test_ui_ask_ai_e2e.py      # Offline end-to-end Ask AI workflow
    ├── test_ui_ask_ai_chart_refinement.py # Chart semantics and safe Markdown rendering
    ├── test_ui_ask_ai_recovery.py # Manual, one-call rate-limit interpretation recovery
    └── test_ui_ask_ai_revenue_benchmark.py # Annual/monthly revenue benchmark with recovery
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
- [x] Phase 3: bounded, observable agent orchestration backend (offline tests only; no UI)
- [x] Phase 4: Streamlit Ask AI conversational interface (offline-tested; live provider requires your own API key)
- [ ] Python analysis execution
- [ ] Additional formats/sources and deployment polish

## Current limitations

- CSV row validation scans rows incrementally but still reads the source into memory as text; it is not a fully streaming loader.
- Ask AI is verified offline with scripted clients; no live Groq call is made by the app until you submit a question with your own configured `GROQ_API_KEY`. Free-tier Groq quotas and rate limits apply, and no automatic retry is attempted. Conversational follow-up memory is not implemented; each question is analyzed independently. Tool outputs are data, not instructions, and the agent keeps that boundary through the allowlist registry and trusted config rather than prompt text alone.
- The SQL engine is read-only (`SELECT` / `WITH ... SELECT` against `dataset`), runs in a local worker process for controlled development, and is not a full OS-level sandbox for untrusted or multi-tenant use. The Phase 2 tool layer reuses these controls with conservative defaults (100 returned rows, 5s timeout, 20 preview rows) and does not add a separate OS sandbox.
- Visualizing SQL results reuses the last successful query result in session memory; truncated results are not automatically re-run with a higher limit. Plotly payloads convert `Decimal`/high-precision values to 64-bit floats (with a warning), while the underlying data view and CSV export keep raw values.
- Query history is kept in session memory only (last 20 executions) and is not written to disk.
- No Python execution engine is implemented.
- The dashboard is designed for local, single-session use; dataset state is not persisted after the browser session ends.
