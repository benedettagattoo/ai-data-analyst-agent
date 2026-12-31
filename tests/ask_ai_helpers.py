"""Offline AppTest helpers for the Ask AI Phase 4 UI tests.

Nothing in this module reads ``.env`` or touches the network. Every provider
interaction is driven by a scripted ``FakeLLMClient`` injected into session
state under a test-only key.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from streamlit.testing.v1 import AppTest

from src.ai.schemas import LLMResponse
from src.data_loader import get_dataset_metadata, get_descriptive_statistics, load_csv
from src.ui.ai_service import DEFAULT_AGENT_CONFIG
from src.ui.sample_data import SAMPLE_DATASET_NAME, SAMPLE_DATASET_PATH
from tests.fake_llm_client import (
    FakeLLMClient,
    text_response,
    tool_call,
    tool_response,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "app.py"

MARGIN_SQL = (
    "SELECT country, SUM(profit) AS total_profit, SUM(revenue) AS total_revenue, "
    "CASE WHEN SUM(revenue) = 0 THEN NULL ELSE (SUM(profit) / SUM(revenue)) * 100 END "
    "AS profit_margin_pct FROM dataset GROUP BY country ORDER BY profit_margin_pct DESC"
)

MARGIN_CHART_ARGS: dict[str, Any] = {
    "source": "sql_result",
    "sql_result_id": "sql-1",
    "chart_spec": {
        "chart_type": "bar",
        "x": "country",
        "y": "profit_margin_pct",
        "aggregation": "none",
        "value_format": {"kind": "percentage_points", "precision": 2},
    },
}

MARGIN_QUESTION = (
    "Which country has the highest overall profit margin? Create a bar chart comparing all countries."
)

MARGIN_ANSWER = (
    "Italy has the highest profit margin at **34.27%**, followed by France at 34.07%, "
    "Netherlands at 33.81%, Germany at 33.77% and Spain at 33.74%."
)

EXPECTED_COUNTRIES = ["Italy", "France", "Netherlands", "Germany", "Spain"]
EXPECTED_MARGINS = [34.272407, 34.072635, 33.814726, 33.771862, 33.739280]
EXPECTED_LABELS = ["34.27%", "34.07%", "33.81%", "33.77%", "33.74%"]


def margin_steps(*, model: str | None = "scripted-test-model", answer: str = MARGIN_ANSWER) -> list[Any]:
    """Return the scripted schema -> SQL -> chart -> answer workflow."""
    responses: list[LLMResponse] = [
        tool_response(tool_call("c1", "get_dataset_schema", {})),
        tool_response(tool_call("c2", "execute_sql", {"sql": MARGIN_SQL})),
        tool_response(tool_call("c3", "create_chart", MARGIN_CHART_ARGS)),
        text_response(answer),
    ]
    return [replace(response, model=model) for response in responses]


class ScriptedClientFactory:
    """Create one offline FakeLLMClient per explicit analysis submission."""

    def __init__(
        self, steps: list[Any] | None = None, *, model: str | None = "scripted-test-model"
    ) -> None:
        self.steps = margin_steps(model=model) if steps is None else list(steps)
        self.model_name = model
        self.clients: list[FakeLLMClient] = []

    def __call__(self) -> FakeLLMClient:
        client = FakeLLMClient(self.steps)
        if self.model_name:
            client.model = self.model_name
        self.clients.append(client)
        return client

    @property
    def call_count(self) -> int:
        return sum(client.call_count for client in self.clients)


def make_app(
    *,
    with_dataset: bool = True,
    source: str = "Sample dataset",
    name: str = SAMPLE_DATASET_NAME,
    client_factory: Any = None,
    dataframe: Any = None,
) -> AppTest:
    """Create an AppTest on the dashboard and optionally load the sample dataset."""
    app = AppTest.from_file(str(APP_PATH), default_timeout=45)
    app.run()
    assert not app.exception, app.exception
    if not with_dataset:
        app.session_state["current_page"] = "Ask AI"
        if client_factory is not None:
            app.session_state["ask_ai_client_factory"] = client_factory
        app.run()
        assert not app.exception, app.exception
    else:
        df = load_csv(SAMPLE_DATASET_PATH) if dataframe is None else dataframe
        app.session_state["dataset_df"] = df
        app.session_state["dataset_name"] = name
        app.session_state["dataset_source"] = source
        app.session_state["metadata"] = get_dataset_metadata(df, source_name=name)
        app.session_state["statistics"] = get_descriptive_statistics(df)
        app.session_state["dataset_generation"] = 1
        app.session_state["current_page"] = "Ask AI"
        if client_factory is not None:
            app.session_state["ask_ai_client_factory"] = client_factory
        app.run()
        assert not app.exception, app.exception
    return app


def submit_question(app: AppTest, question: str) -> AppTest:
    """Submit one question via the native chat input."""
    assert len(app.chat_input) == 1
    app.chat_input[0].set_value(question).run()
    return app


def markdown_texts(app: AppTest) -> list[str]:
    """Return markdown contents (excluding global CSS injection)."""
    return [item.value for item in app.markdown if not item.value.lstrip().startswith("<style>")]


def expander_labels(app: AppTest) -> list[str]:
    return [item.label for item in app.expander]


def plotly_specs(app: AppTest) -> list[dict[str, Any]]:
    """Return parsed Plotly figure specs from rendered plots."""
    return [json.loads(item.proto.spec) for item in app.get("plotly_chart")]


def history_entries(app: AppTest) -> list[dict[str, Any]]:
    return list(app.session_state.get("ask_ai_history") or [])


def review_suggestion(app: AppTest, card_id: str) -> AppTest:
    """Click a suggestion card's 'Review question' button."""
    key = f"ask_ai_suggest_{app.session_state['ask_ai_widget_nonce']}_{card_id}"
    button = next(button for button in app.button if button.key == key)
    button.click().run()
    return app


def send_reviewed_question(app: AppTest, edited: str | None = None) -> AppTest:
    """Submit the reviewed/edited draft question."""
    nonce = app.session_state["ask_ai_widget_nonce"]
    if edited is not None:
        app.session_state[f"ask_ai_draft_input_{nonce}"] = edited
    button = next(button for button in app.button if button.label == "Send question")
    button.click().run()
    return app


def click_button(app: AppTest, label: str) -> AppTest:
    button = next(button for button in app.button if button.label == label)
    button.click().run()
    return app


def click_clear_chat(app: AppTest) -> AppTest:
    return click_button(app, "Clear Chat")


def capture_downloads(monkeypatch: Any) -> list[dict[str, Any]]:
    """Record ``st.download_button`` calls without changing Streamlit behavior."""
    import streamlit as st

    captured: list[dict[str, Any]] = []
    original = st.download_button

    def _spy(*args: Any, **kwargs: Any) -> Any:
        captured.append({"args": args, "kwargs": kwargs})
        return original(*args, **kwargs)

    monkeypatch.setattr(st, "download_button", _spy)
    return captured
