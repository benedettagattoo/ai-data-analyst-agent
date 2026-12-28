"""Tests for session-independent contexts and provider/UI-free tool imports."""

from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd

from src.ai import AnalysisContext, ToolCall, build_default_registry


def test_contexts_are_independent_and_dataset_is_defensively_copied() -> None:
    original = pd.DataFrame({"country": ["ES", "DE", "ES"], "revenue": [10.0, 20.0, 30.0]})
    first = AnalysisContext(original, dataset_id="first")
    second = AnalysisContext(original, dataset_id="second")

    original.loc[0, "revenue"] = 999.0
    assert first.dataset["revenue"].iloc[0] == 10.0
    assert second.dataset["revenue"].iloc[0] == 10.0

    registry = build_default_registry()
    first_result = registry.execute(
        ToolCall(id="c1", name="execute_sql", arguments='{"sql": "SELECT country, SUM(revenue) AS total FROM dataset GROUP BY country ORDER BY country"}'),
        first,
    )
    assert first_result.success is True
    assert first.sql_result_id == "sql-1"
    assert second.sql_result is None
    assert second.sql_result_id is None

    first_chart = registry.execute(
        ToolCall(
            id="c2",
            name="create_chart",
            arguments=json.dumps({
                "source": "sql_result",
                "sql_result_id": "sql-1",
                "chart_spec": {"chart_type": "bar", "x": "country", "y": "total", "aggregation": "none"},
            }),
        ),
        first,
    )
    assert first_chart.success is True
    assert first.chart_count == 1
    assert second.chart_count == 0

    second_result = registry.execute(
        ToolCall(id="c3", name="execute_sql", arguments='{"sql": "SELECT COUNT(*) AS n FROM dataset"}'),
        second,
    )
    assert second_result.success is True
    assert second.sql_result_id == "sql-1"
    assert first.chart_count == 1
    assert second.chart_count == 0
    assert first.sql_result.dataframe.shape == (2, 2)
    assert second.sql_result.dataframe.shape == (1, 1)

    first.clear_sql_result()
    assert first.sql_result is None
    assert first.chart_count == 0
    assert second.sql_result is not None
    assert second.chart_count == 0


def test_tool_layer_imports_without_streamlit_or_groq() -> None:
    # Bypass the Phase 1 ``src.ai.__init__`` re-exports to verify the tool layer
    # itself has no UI, provider, HTTP or .env dependencies.
    script = (
        "import sys, types, pathlib; "
        "import src; "
        "pkg = types.ModuleType('src.ai'); "
        "pkg.__path__ = [str(pathlib.Path('src/ai').resolve())]; "
        "sys.modules['src.ai'] = pkg; "
        "src.ai = pkg; "
        "import src.ai.context, src.ai.tool_schemas, src.ai.tools; "
        "blocked = {'streamlit', 'groq', 'httpx', 'requests', 'dotenv'}; "
        "loaded = blocked & set(sys.modules); "
        "assert not loaded, f'Unexpected provider/UI imports: {loaded}'; "
        "assert len(src.ai.tools.build_default_registry().definitions()) == 4; "
        "print('clean')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.strip() == "clean"


def test_no_automatic_tool_execution_on_import() -> None:
    registry = build_default_registry()
    context = AnalysisContext(pd.DataFrame({"a": [1, 2]}))
    assert context.dataset.shape == (2, 1)
    assert context.chart_count == 0
    assert context.sql_result is None
    assert len(registry.definitions()) == 4
