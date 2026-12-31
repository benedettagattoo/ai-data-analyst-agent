"""Offline end-to-end verification through the Ask AI UI.

Drives the complete dashboard entrypoint with the bundled ecommerce sample and
an explicitly injected scripted offline client. No real credentials, ``.env``
reads, network calls or browser automation are involved.
"""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from tests.ask_ai_helpers import (
    EXPECTED_COUNTRIES,
    EXPECTED_LABELS,
    EXPECTED_MARGINS,
    MARGIN_ANSWER,
    MARGIN_QUESTION,
    MARGIN_SQL,
    ScriptedClientFactory,
    expander_labels,
    history_entries,
    make_app,
    markdown_texts,
    plotly_specs,
    submit_question,
)

pytestmark = pytest.mark.usefixtures("isolated_ai_env")


def test_ask_ai_offline_e2e_profit_margin_bar_chart() -> None:
    factory = ScriptedClientFactory()
    app = make_app(client_factory=factory)

    # Page open, dataset identity and suggestion rendering trigger zero runs.
    assert factory.clients == []
    assert factory.call_count == 0

    submit_question(app, MARGIN_QUESTION)

    assert len(factory.clients) == 1
    assert factory.call_count == 4
    assert sum(client.call_count for client in factory.clients) == 4

    texts = markdown_texts(app)
    assert MARGIN_QUESTION in texts
    assert MARGIN_ANSWER in texts
    assert "Italy has the highest profit margin at **34.27%**" in MARGIN_ANSWER

    steps_text = " ".join(texts)
    assert "Inspected dataset schema" in steps_text
    assert "Executed SQL query" in steps_text
    assert "Generated bar chart" in steps_text
    assert "Prepared final answer" in steps_text
    assert app.warning == []

    entry = history_entries(app)[-1]
    assert entry["success"] is True
    assert entry["warnings"] == []
    assert entry["executed_sql"] == [MARGIN_SQL]
    assert entry["sql_result_refs"] == ["sql-1"]
    assert entry["chart_refs"] == ["chart-1"]
    assert entry["metrics"]["model"] == "scripted-test-model"
    assert entry["metrics"]["llm_calls"] == 4
    assert entry["metrics"]["tool_calls"] == 3
    assert entry["metrics"]["sql_executions"] == 1
    assert entry["metrics"]["charts_generated"] == 1
    assert entry["metrics"]["prompt_tokens"] == 48
    assert entry["metrics"]["completion_tokens"] == 24
    assert entry["metrics"]["total_tokens"] == 72

    result_frame = entry["sql_results"][0]["dataframe"]
    assert result_frame["country"].tolist() == EXPECTED_COUNTRIES
    assert list(result_frame["profit_margin_pct"]) == pytest.approx(EXPECTED_MARGINS, abs=1e-5)
    assert "**sql-1**" in texts
    assert "View generated SQL" in expander_labels(app)
    assert "View query results" in expander_labels(app)
    assert "View analysis steps" in expander_labels(app)
    assert "Execution details" in expander_labels(app)
    assert any(code.language == "sql" and "profit_margin_pct" in code.value for code in app.code)
    assert len(app.download_button) == 1
    assert app.download_button[0].label == "Download CSV"

    specs = plotly_specs(app)
    assert len(specs) == 1
    chart = specs[0]
    assert chart["data"][0]["type"] == "bar"
    assert list(chart["data"][0]["x"]) == EXPECTED_COUNTRIES
    assert list(chart["data"][0]["y"]) == pytest.approx(EXPECTED_MARGINS, abs=1e-5)
    assert list(chart["data"][0]["text"]) == EXPECTED_LABELS
    assert "hovertemplate" in chart["data"][0]
    assert "34.27%" in " ".join(str(item) for item in chart["data"][0]["customdata"])

    details_frame = next(item for item in app.dataframe if "Total tokens" in str(item.value))
    assert "72" in str(details_frame.value)
    assert "scripted-test-model" in str(details_frame.value)

    # Reruns and navigation never re-execute the agent or duplicate history.
    app.run()
    for page in ("Overview", "SQL Workspace", "Visualizations", "Ask AI"):
        app.session_state["current_page"] = page
        app.run()
        assert factory.call_count == 4
    assert len(history_entries(app)) == 1
    assert len(plotly_specs(app)) == 1
    assert MARGIN_ANSWER in markdown_texts(app)
