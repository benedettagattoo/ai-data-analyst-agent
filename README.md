# AI Data Analyst Agent

An AI-powered data analyst assistant designed to help users explore datasets, ask questions in natural language, and receive grounded analysis through SQL/Python execution and visual outputs. This repository is being developed as a professional, portfolio-ready project.

## Project Description

The goal of this project is to build an agentic data analysis application that can load structured datasets, reason about user questions, execute analysis steps using tools (SQL/Python/visualization), and present clear, reproducible insights.

The project has moved beyond pure scaffolding: the first functional module, a validated CSV data loader with profiling helpers, is now implemented and tested. The rest of the analysis and agent layers are still planned.

## Planned Features

> **Status legend:** ✅ Implemented | 🚧 In progress | 📝 Planned

### Core capabilities
- ✅ Load CSV files from local paths and file-like objects (Streamlit-ready)
- ✅ Validate CSV files (empty files, header-only files, invalid UTF-8, malformed/inconsistent rows)
- ✅ Return a pandas DataFrame
- ✅ Extract dataset metadata (shape, columns, dtypes, missing values, duplicates, memory usage)
- ✅ Generate JSON-compatible descriptive statistics
- ✅ Unit tests with pytest for the CSV loader
- 📝 Load additional formats (e.g., Excel) and database sources
- 📝 Natural-language question answering over tabular data
- 📝 SQL-based querying for structured analysis
- 📝 Python-based analysis for transformations and computations
- 📝 Automatic chart/table generation for results
- 📝 Agent orchestration with tool selection and step-by-step reasoning
- 📝 Streamlit-based interactive UI
- 📝 Configuration via environment variables (`.env`)

### Safety and quality
- ✅ Reject inconsistent CSV row lengths before pandas can silently infer an index or fill missing fields with NaN
- ✅ Return strict JSON-compatible profiling output (`json.dumps(result, allow_nan=False)`)
- ✅ Profiling functions do not modify the original DataFrame
- 📝 Input validation and guardrails for query/code execution
- 📝 Clearer user-facing error messages in the future UI
- 📝 Reproducible deployment/demo instructions

### Implemented so far
- ✅ Initial repository and Git setup
- ✅ Isolated Conda environment (`ai-analyst`, Python 3.12) created locally
- ✅ Professional project folder structure and module stubs
- ✅ Base `.gitignore` and `.env.example`
- ✅ Dependencies declared in `requirements.txt` and `requirements-dev.txt`
- ✅ CSV Data Loader (`src/data_loader.py`) with validation and profiling helpers
- ✅ Pytest suite for the CSV Data Loader (`tests/test_data_loader.py`)

## Planned Technology Stack

> Technologies listed below are planned unless marked as currently used.

- **Language:** Python 3.12 (environment configured)
- **Data processing:** pandas 2.x and NumPy 2.x ✅
- **Testing:** pytest ✅
- **App/UI (planned):** Streamlit
- **SQL execution (planned):** SQLite / DuckDB / SQLAlchemy (to be decided)
- **AI/LLM integration (planned):** OpenAI API (via `OPENAI_API_KEY`)
- **Visualization (planned):** matplotlib / plotly / Streamlit charts (to be decided)
- **Environment/config:** Conda, `.env` / `.env.example`
- **Version control:** Git + GitHub

## Project Structure

```text
ai-data-analyst-agent/
├── app.py                    # Application entry point (UI/bootstrap) - stub
├── README.md                 # Project documentation
├── requirements.txt          # Runtime dependencies (pandas, NumPy)
├── requirements-dev.txt      # Runtime + test dependencies (pytest)
├── .env.example              # Environment variable template
├── .gitignore                # Git ignore rules
├── data/
│   └── sample/               # Trackable sample datasets (placeholder .gitkeep)
├── src/
│   ├── __init__.py           # Core package marker / package doc
│   ├── agent.py              # Agent orchestration (planned)
│   ├── data_loader.py        # CSV loading, validation, and profiling ✅
│   ├── python_engine.py      # Python analysis execution (planned)
│   ├── sql_engine.py         # SQL execution engine (planned)
│   ├── tools.py              # Agent tool definitions (planned)
│   └── visualization.py      # Charts/tables output (planned)
└── tests/
    ├── __init__.py
    └── test_data_loader.py   # CSV loader unit tests ✅
```

## CSV Data Loader Behavior

`src/data_loader.py` currently supports:

- Local paths (`str` or `pathlib.Path`)
- `io.StringIO` and `io.BytesIO`
- Streamlit-style uploaded file objects with `read()`/`seek()`
- Optional single-character `sep` parameter (default `","`; use `";"` for semicolon-separated files)

Validation rules:

- Empty files and header-only files are rejected.
- Invalid UTF-8 input, embedded null characters, and closed file-like objects are rejected.
- Empty and duplicate column names are rejected with clear errors.
- `sep` must be a single character; newline and null separators are rejected.
- CSV rows are scanned incrementally with strict parsing, so malformed quotation marks are rejected. Quoted delimiters, multiline quoted fields, and explicitly empty fields (for example `a,,b`) are preserved. Unquoted whitespace-only lines are skipped, matching pandas.
- Every data row must have the same number of fields as the header. This catches both missing fields (which pandas would otherwise fill with `NaN`) and extra fields (which pandas may otherwise treat as an index).

Row validation is incremental, but the source is still read into memory as text first; this is not a fully streaming loader.

Profiling output is JSON-compatible: NumPy scalars, `NaN`, and infinite values are converted to native Python values or `None`, so results can be serialized with `json.dumps(result, allow_nan=False)`. Descriptive statistics are built directly from `DataFrame.to_dict()` (without a JSON round trip), preserving small non-zero values such as `1.23e-11`. Descriptive statistics are returned separately from metadata. No data is sent to external APIs or LLMs.

## Installation

Use the existing Conda environment (do not install into `base`):

```bash
conda activate ai-analyst
python -m pip install -r requirements-dev.txt
```

If `conda activate` is unavailable in your terminal, use:

```bash
source /opt/anaconda3/bin/activate ai-analyst
python -m pip install -r requirements-dev.txt
```

Run the tests:

```bash
python -m pytest -v
```

Or without activating the environment:

```bash
/opt/anaconda3/bin/conda run -n ai-analyst python -m pytest -v
```

## Usage Example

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
# Local path example: df = load_csv("data/sample/people.csv")
# Semicolon example: df = load_csv(io.StringIO("name;age\nAna;30\n"), sep=";")

metadata = get_dataset_metadata(df, source_name="people.csv")
statistics = get_descriptive_statistics(df)

print(metadata["rows"])              # 4
print(metadata["duplicate_rows"])    # 1
print(statistics["age"]["count"])    # 3.0
```

## Development Roadmap

### Phase 1 — Project foundation
- [x] Initialize Git repository and remote
- [x] Create isolated Conda environment
- [x] Create project structure and module stubs
- [x] Add baseline documentation and configuration templates
- [x] Define dependencies in `requirements.txt` and `requirements-dev.txt`
- [ ] Add initial sample dataset(s)

### Phase 2 — Data and execution layer
- [x] Implement CSV loading and validation (`src/data_loader.py`)
- [x] Add dataset metadata and descriptive statistics helpers
- [x] Write unit tests for the CSV loader
- [ ] Implement SQL query execution (`src/sql_engine.py`)
- [ ] Implement Python analysis execution (`src/python_engine.py`)
- [ ] Add visualization helpers (`src/visualization.py`)

### Phase 3 — Agent and UI
- [ ] Define agent tools and orchestration (`src/tools.py`, `src/agent.py`)
- [ ] Build the app interface (`app.py`)
- [ ] Connect LLM-driven reasoning to analysis tools
- [ ] Add an end-to-end demo flow

### Phase 4 — Polish for portfolio
- [ ] Improve README with screenshots/demo
- [ ] Add robust error handling and safeguards to remaining modules
- [ ] Add CI/testing workflow
- [ ] Prepare deployment/demo instructions

## Current Development Status

**Current stage:** CSV data loader implemented and tested; remaining modules are still planned.

- CSV loading, validation, metadata, and descriptive statistics are implemented in `src/data_loader.py`.
- The pytest suite covers local paths, `StringIO`, `BytesIO`, semicolon separators, validation failures, JSON serialization, and DataFrame preservation.
- Streamlit, SQL, Python execution, visualization, and AI/LLM functionality are **not implemented yet**.
- No data is sent to external APIs or LLMs.
- Next step: add a small sample dataset under `data/sample/`, then implement the SQL engine.
