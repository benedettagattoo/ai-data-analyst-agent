"""Offline Ask AI UI regressions for chart semantics, metadata and safe rendering."""

from __future__ import annotations

import pytest
from dataclasses import replace

from src.ai.schemas import LLMResponse
from tests.ask_ai_helpers import (
    ScriptedClientFactory,
    expander_labels,
    history_entries,
    make_app,
    markdown_texts,
    plotly_specs,
    submit_question,
)
from tests.fake_llm_client import text_response, tool_call, tool_response
from tests.test_ai_chart_semantics import (
    BENCHMARK_CHART_ARGS,
    BENCHMARK_MARGIN_SQL,
    EXPECTED_COUNTRIES,
    EXPECTED_FRACTIONS,
    EXPECTED_LABELS,
)

pytestmark = pytest.mark.usefixtures("isolated_ai_env")

BENCHMARK_ANSWER = (
    "Italy has the highest profit margin at **34.27%**, followed by France at 34.07%, "
    "Netherlands at 33.81%, Germany at 33.77% and Spain at 33.74%."
)


def benchmark_steps(*, answer: str = BENCHMARK_ANSWER) -> list[LLMResponse]:
    return [
        tool_response(tool_call("c1", "get_dataset_schema", {})),
        tool_response(tool_call("c2", "execute_sql", {"sql": BENCHMARK_MARGIN_SQL})),
        tool_response(tool_call("c3", "create_chart", BENCHMARK_CHART_ARGS)),
        text_response(answer),
    ]


def test_full_ask_ai_integration_plots_actual_profit_margins() -> None:
    factory = ScriptedClientFactory(benchmark_steps())
    app = make_app(client_factory=factory)
    submit_question(app, "Rank all countries by profit margin and show a bar chart.")

    entry = history_entries(app)[-1]
    assert entry["success"] is True
    assert entry["warnings"] == []
    assert entry["chart_refs"] == ["chart-1"]
    assert BENCHMARK_ANSWER in markdown_texts(app)

    specs = plotly_specs(app)
    assert len(specs) == 1
    trace = specs[0]["data"][0]
    assert trace["type"] == "bar"
    assert list(trace["x"]) == EXPECTED_COUNTRIES
    assert list(trace["y"]) == pytest.approx(EXPECTED_FRACTIONS, abs=1e-9)
    assert list(trace["text"]) == EXPECTED_LABELS
    assert specs[0]["layout"]["yaxis"]["title"]["text"] == "Profit Margin"
    assert not all(value == 1 for value in trace["y"])

    # The stored Plotly artifact in the snapshot matches the rendered trace.
    chart = entry["charts"][0]
    assert list(chart["figure"].data[0].x) == EXPECTED_COUNTRIES
    assert list(chart["figure"].data[0].y) == pytest.approx(EXPECTED_FRACTIONS, abs=1e-9)
    assert list(chart["figure"].data[0].text) == EXPECTED_LABELS


def test_chart_configuration_viewer_uses_resolved_artifact_metadata() -> None:
    factory = ScriptedClientFactory(benchmark_steps())
    app = make_app(client_factory=factory)
    submit_question(app, "Rank all countries by profit margin and show a bar chart.")

    assert "View chart configuration" in expander_labels(app)
    config_frame = next(
        item for item in app.dataframe
        if "Numeric formatting" in str(item.value) and "Chart type" in str(item.value)
    )
    rendered = str(config_frame.value)
    for expected in (
        "Chart type", "bar",
        "Data source", "sql_result",
        "Source result ID", "sql-1",
        "X column", "country",
        "Y column", "profit_margin",
        "Aggregation", "none",
        "Sorting", "y_desc",
        "Numeric formatting", "percentage (precision 2)",
        "Plotted rows", "5",
    ):
        assert expected in rendered
    assert "count_rows" not in rendered
    assert "gsk_" not in rendered
    assert "Traceback" not in rendered
    assert "SELECT" not in rendered


def test_full_sql_only_in_sql_expander_and_not_duplicated_in_results() -> None:
    factory = ScriptedClientFactory(benchmark_steps())
    app = make_app(client_factory=factory)
    submit_question(app, "Rank all countries by profit margin and show a bar chart.")

    sql_blocks = [code for code in app.code if code.language == "sql"]
    assert len(sql_blocks) == 1
    assert BENCHMARK_MARGIN_SQL in sql_blocks[0].value
    assert "View generated SQL" in expander_labels(app)
    assert "View query results" in expander_labels(app)

    texts = markdown_texts(app)
    captions = " ".join(caption.value for caption in app.caption)
    assert "**sql-1**" in texts
    assert "5 rows • 4 columns" in captions
    assert len(app.download_button) == 1
    assert app.download_button[0].label == "Download CSV"
    result_frames = [
        item for item in app.dataframe
        if "country" in str(item.value) and "profit_margin" in str(item.value)
    ]
    assert result_frames
    assert "SELECT" not in " ".join(str(item.value) for item in result_frames)


def test_safe_markdown_preserves_math_and_code_without_unsafe_html() -> None:
    answer = (
        "Margin is $\\frac{profit}{revenue}$ with $x < y$ and $a > b$.\n\n"
        "$$\\frac{34.27}{100} = 0.3427$$\n\n"
        "\\(r = 0.42\\) and \\[\\sum_{i=1}^{5} x_i\\].\n\n"
        "```python\n# keep $x < y$ here\nprint(1 < 2)\n```\n\n"
        "Inline `$x < y$` stays as code.\n\n"
        "| Country | Margin |\n| --- | --- |\n| Italy | 34.27% |\n\n"
        "- first\n- second\n\n"
        "<script>alert('xss')</script> ![remote](https://evil.example/a.png) "
        "[bad](javascript:alert(1))"
    )
    factory = ScriptedClientFactory(benchmark_steps(answer=answer))
    app = make_app(client_factory=factory)
    submit_question(app, "Rank all countries by profit margin and show a bar chart.")

    rendered = " ".join(markdown_texts(app))
    assert "$\\frac{profit}{revenue}$" in rendered
    assert "$x \\lt  y$" in rendered
    assert "$a \\gt  b$" in rendered
    assert "$$\\frac{34.27}{100} = 0.3427$$" in rendered
    assert "$r = 0.42$" in rendered
    assert "$$\n\\sum_{i=1}^{5} x_i\n$$" in rendered
    assert "# keep $x &lt; y$ here" in rendered
    assert "`$x &lt; y$`" in rendered
    assert "| Italy | 34.27% |" in rendered
    assert "- first" in rendered and "- second" in rendered
    assert "&lt;script&gt;" in rendered and "<script>" not in rendered
    assert "evil.example/a.png" not in rendered
    assert "javascript:" not in rendered
    assert "```python" not in rendered


def test_ask_ai_recovers_from_invalid_chart_request() -> None:
    invalid = {
        "source": "sql_result",
        "sql_result_id": "sql-1",
        "chart_spec": {
            "chart_type": "bar",
            "x": "country",
            "title": "Profit Margin by Country (Total Profit / Total Revenue)",
        },
    }
    steps = [
        tool_response(tool_call("c1", "get_dataset_schema", {})),
        tool_response(tool_call("c2", "execute_sql", {"sql": BENCHMARK_MARGIN_SQL})),
        tool_response(tool_call("c3", "create_chart", invalid)),
        tool_response(tool_call("c4", "create_chart", BENCHMARK_CHART_ARGS)),
        text_response(BENCHMARK_ANSWER),
    ]
    factory = ScriptedClientFactory(replace(step, model="scripted-test-model") for step in steps)
    app = make_app(client_factory=factory)
    submit_question(app, "Rank all countries by profit margin and show a bar chart.")

    entry = history_entries(app)[-1]
    assert entry["success"] is True
    assert entry["chart_refs"] == ["chart-1"]
    assert [step["tool_name"] for step in entry["steps"] if step.get("step_type") == "tool_call"] == [
        "get_dataset_schema", "execute_sql", "create_chart", "create_chart"
    ]
    assert [step["success"] for step in entry["steps"] if step.get("tool_name") == "create_chart"] == [
        False, True
    ]
    trace = plotly_specs(app)[0]["data"][0]
    assert list(trace["x"]) == EXPECTED_COUNTRIES
    assert list(trace["y"]) == pytest.approx(EXPECTED_FRACTIONS, abs=1e-9)
    assert list(trace["text"]) == EXPECTED_LABELS
