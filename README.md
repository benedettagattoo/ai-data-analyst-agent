# AI Data Analyst Agent

An AI-powered data analyst assistant designed to help users explore datasets, ask questions in natural language, and receive grounded analysis through SQL/Python execution and visual outputs. This repository is being developed as a professional, portfolio-ready project.

## Project Description

The goal of this project is to build an agentic data analysis application that can:
- load structured datasets,
- reason about user questions,
- execute analysis steps using tools (SQL/Python/visualization),
- and present clear, reproducible insights.

The project is currently in the **initial scaffolding stage**: the repository structure and module boundaries are defined, but application logic is not implemented yet.

## Planned Features

> **Status legend:** ✅ Implemented | 🚧 In progress | 📝 Planned

### Core capabilities
- 📝 Load datasets from common formats (e.g., CSV/Excel) and sample data sources
- 📝 Natural-language question answering over tabular data
- 📝 SQL-based querying for structured analysis
- 📝 Python-based analysis for transformations and computations
- 📝 Automatic chart/table generation for results
- 📝 Agent orchestration with tool selection and step-by-step reasoning
- 📝 Streamlit-based interactive UI (or equivalent app interface)
- 📝 Basic test coverage for data loading and core components
- 📝 Configuration via environment variables (`.env`)

### Safety and quality (planned)
- 📝 Input validation and guardrails for query/code execution
- 📝 Clear error handling and user-friendly messages
- 📝 Reproducible local setup and documentation

### Implemented so far
- ✅ Initial repository and Git setup
- ✅ Isolated Conda environment (`ai-analyst`, Python 3.12) created locally
- ✅ Professional project folder structure and module stubs
- ✅ Initial documentation scaffold (this README)
- ✅ Base `.gitignore` and `.env.example`

## Planned Technology Stack

> Technologies listed below are **planned** unless marked as currently used in the scaffold.

- **Language:** Python 3.12 (environment configured)
- **App/UI (planned):** Streamlit
- **Data processing (planned):** pandas (and related Python data libraries)
- **SQL execution (planned):** SQLite / DuckDB / SQLAlchemy (to be decided)
- **AI/LLM integration (planned):** OpenAI API (via `OPENAI_API_KEY`)
- **Visualization (planned):** matplotlib / plotly / Streamlit charts (to be decided)
- **Testing (planned):** pytest
- **Environment/config:** Conda, `.env` / `.env.example`
- **Version control:** Git + GitHub

## Project Structure

```text
ai-data-analyst-agent/
├── app.py                  # Application entry point (UI/bootstrap) - stub
├── README.md               # Project documentation
├── requirements.txt        # Python dependencies (empty for now)
├── .env.example            # Environment variable template
├── .gitignore              # Git ignore rules
├── data/
│   └── sample/             # Trackable sample datasets (placeholder .gitkeep)
├── src/
│   ├── __init__.py         # Core package marker / package doc
│   ├── agent.py            # Agent orchestration (planned)
│   ├── data_loader.py      # Data ingestion/loading (planned)
│   ├── python_engine.py    # Python analysis execution (planned)
│   ├── sql_engine.py       # SQL execution engine (planned)
│   ├── tools.py            # Agent tool definitions (planned)
│   └── visualization.py    # Charts/tables output (planned)
└── tests/
    ├── __init__.py
    └── test_data_loader.py # Data loader tests (planned)
```

## Development Roadmap

### Phase 1 — Project foundation (current)
- [x] Initialize Git repository and remote
- [x] Create isolated Conda environment
- [x] Create project structure and module stubs
- [x] Add baseline documentation and configuration templates
- [ ] Define dependencies in `requirements.txt`
- [ ] Add initial sample dataset(s)

### Phase 2 — Data and execution layer
- [ ] Implement data loading and validation (`src/data_loader.py`)
- [ ] Implement SQL query execution (`src/sql_engine.py`)
- [ ] Implement Python analysis execution (`src/python_engine.py`)
- [ ] Add visualization helpers (`src/visualization.py`)
- [ ] Write unit tests for core modules

### Phase 3 — Agent and UI
- [ ] Define agent tools and orchestration (`src/tools.py`, `src/agent.py`)
- [ ] Build the app interface (`app.py`)
- [ ] Connect LLM-driven reasoning to analysis tools
- [ ] Add end-to-end demo flow

### Phase 4 — Polish for portfolio
- [ ] Improve README with screenshots/demo
- [ ] Add robust error handling and safeguards
- [ ] Add CI/testing workflow
- [ ] Prepare deployment/demo instructions

## Current Development Status

**Current stage:** Project scaffolding / architecture setup.

- No application logic has been implemented yet.
- Python modules currently contain docstrings describing their future responsibilities.
- Dependencies have not been added to `requirements.txt` yet.
- The local Conda environment `ai-analyst` (Python 3.12) is prepared for development.
- Next step: define dependencies and begin implementing the data loading layer.

## Local Setup (placeholder)

Setup instructions will be expanded as the project evolves. For now:
1. Use the local Conda environment: `ai-analyst`
2. Copy `.env.example` to `.env` and set `OPENAI_API_KEY` when AI features are implemented
3. Install dependencies from `requirements.txt` once they are defined
