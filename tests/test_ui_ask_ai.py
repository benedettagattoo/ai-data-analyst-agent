"""Phase 4 Ask AI UI tests driven entirely offline via scripted fake clients."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from decimal import Decimal
from typing import Any

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.ai import AgentConfig, AIAuthenticationError, AIRateLimitError, AITimeoutError
from src.ai.schemas import TokenUsage
from src.ui.ai_components import build_suggestions, sanitize_model_markdown
from src.ui.ai_service import build_error_entry, friendly_error_message
from src.ui.ai_state import (
    MAX_ARTIFACT_MEMORY_BYTES,
    MAX_HISTORY_RUNS,
    enforce_history_bounds,
    estimate_entry_bytes,
    total_history_bytes,
)
from src.ui.sample_data import SAMPLE_DATASET_NAME, SAMPLE_DATASET_PATH
from src.ui.theme import GLOBAL_CSS
from tests.ask_ai_helpers import (
    APP_PATH,
    EXPECTED_COUNTRIES,
    EXPECTED_LABELS,
    EXPECTED_MARGINS,
    MARGIN_ANSWER,
    MARGIN_CHART_ARGS,
    MARGIN_QUESTION,
    MARGIN_SQL,
    ScriptedClientFactory,
    click_button,
    capture_downloads,
    click_clear_chat,
    expander_labels,
    history_entries,
    make_app,
    margin_steps,
    markdown_texts,
    plotly_specs,
    review_suggestion,
    send_reviewed_question,
    submit_question,
)
from tests.fake_llm_client import text_response, tool_call, tool_response, usage

pytestmark = pytest.mark.usefixtures("isolated_ai_env")


def _assert_no_raw_leaks(text: str) -> None:
    lowered = text.lower()
    assert "traceback" not in lowered
    assert "/users/" not in lowered
    assert "gsk_test_fake_key" not in lowered


# ---------------------------------------------------------------------------
# Navigation, initial state, suggestions
# ---------------------------------------------------------------------------


def test_coming_soon_badge_removed_and_ask_ai_navigable() -> None:
    assert 'content: "Coming soon"' not in GLOBAL_CSS
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()
    assert not app.exception
    labels = list(app.radio[0].options)
    assert "Ask AI" in labels
    app.session_state["current_page"] = "Ask AI"
    app.run()
    assert app.title[0].value == "Ask AI"
    assert not app.exception


def test_no_dataset_empty_state_and_no_provider_instantiation() -> None:
    factory = ScriptedClientFactory()
    app = make_app(with_dataset=False, client_factory=factory)
    texts = markdown_texts(app)
    assert any("No dataset loaded" in text for text in texts)
    assert any("Load a dataset from the Overview page" in text for text in texts)
    assert len(app.chat_input) == 0
    assert any(button.label == "Go to Overview" for button in app.button)
    assert factory.clients == []
    assert app.session_state["ask_ai_history"] == []


def test_sample_initial_state_identity_suggestions_and_no_execution() -> None:
    factory = ScriptedClientFactory()
    app = make_app(client_factory=factory)
    texts = markdown_texts(app)
    assert app.title[0].value == "Ask AI"
    assert "Turn your questions into insights, queries and interactive charts." in [
        caption.value for caption in app.caption
    ]
    assert any(
        "ada-identity" in text
        and SAMPLE_DATASET_NAME in text
        and "Sample dataset" in text
        and "5,000 rows" in text
        and "16 columns" in text
        for text in texts
    )
    assert any("external AI provider" in info.value for info in app.info)
    assert any("follow-up memory is not yet implemented" in caption.value for caption in app.caption)
    combined_texts = " ".join(texts)
    for category in (
        "Explore your data",
        "Discover trends",
        "Check data quality",
        "Compare performance",
    ):
        assert category in combined_texts
    for question in (
        "Give me an overview of this dataset.",
        "Which country generated the highest revenue? Create a bar chart.",
        "How has monthly revenue changed over time?",
        "Identify missing values and duplicate records.",
    ):
        assert f"**{question}**" in texts
    assert sum(button.label == "Review question" for button in app.button) == 4
    assert app.chat_input[0].placeholder == "Ask anything about your dataset..."
    assert len(app.chat_message) == 0
    assert factory.clients == []
    assert app.session_state["ask_ai_history"] == []


def test_suggestions_are_deterministic_and_schema_aware() -> None:
    df = pd.DataFrame(
        {
            "region": ["North", "South", "East", "West"] * 3,
            "sales_amount": [10.0, 20.0, 30.0, 40.0] * 3,
            "signup_date": ["2024-01-01"] * 12,
        }
    )
    first = build_suggestions(df)
    second = build_suggestions(df)
    assert first == second
    assert len(first) == 4
    assert "Which region generated the highest sales_amount? Create a bar chart." in [
        card["question"] for card in first
    ]
    assert "How has monthly sales_amount changed over time?" in [
        card["question"] for card in first
    ]
    assert not any("revenue" in card["question"] for card in first)


def test_suggestions_always_four_for_minimal_schema_and_respect_char_limit() -> None:
    df = pd.DataFrame({"only_col": [1, 2, 3, 4]})
    cards = build_suggestions(df)
    assert len(cards) == 4
    assert [card["category"] for card in cards] == [
        "Explore your data",
        "Discover trends",
        "Check data quality",
        "Compare performance",
    ]
    short = build_suggestions(df, config=AgentConfig(max_question_characters=24))
    assert len(short) == 4
    assert all(len(card["question"]) <= 24 for card in short)


# ---------------------------------------------------------------------------
# Submission lifecycle and core E2E rendering
# ---------------------------------------------------------------------------


def test_empty_and_whitespace_submissions_do_not_execute() -> None:
    factory = ScriptedClientFactory()
    app = make_app(client_factory=factory)
    submit_question(app, "   ")
    assert any("Enter a question" in warning.value for warning in app.warning)
    assert factory.clients == []
    assert history_entries(app) == []
    assert len(app.chat_message) == 0


def test_question_longer_than_limit_is_rejected_locally() -> None:
    factory = ScriptedClientFactory()
    app = make_app(client_factory=factory)
    submit_question(app, "x" * 4001)
    assert any("4000-character limit" in warning.value for warning in app.warning)
    assert factory.clients == []
    assert history_entries(app) == []


def test_valid_submission_executes_once_and_renders_complete_answer() -> None:
    factory = ScriptedClientFactory()
    app = make_app(client_factory=factory)
    submit_question(app, MARGIN_QUESTION)

    assert len(factory.clients) == 1
    assert factory.call_count == 4
    entries = history_entries(app)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["success"] is True
    assert entry["warnings"] == []
    assert entry["chart_refs"] == ["chart-1"]
    assert entry["sql_result_refs"] == ["sql-1"]
    assert entry["final_answer"] == MARGIN_ANSWER

    texts = markdown_texts(app)
    assert MARGIN_QUESTION in texts
    assert MARGIN_ANSWER in texts
    assert len(app.chat_message) == 2
    assert "View generated SQL" in expander_labels(app)
    assert "View query results" in expander_labels(app)
    assert "View analysis steps" in expander_labels(app)
    assert "Execution details" in expander_labels(app)
    assert any("Inspected dataset schema" in text for text in texts)
    assert any("Executed SQL query" in text for text in texts)
    assert any("Generated bar chart" in text for text in texts)
    assert any("Prepared final answer" in text for text in texts)
    assert not any("stale artifact" in text.lower() for text in texts)
    assert not any("incomplete" in text.lower() for text in app.warning)

    specs = plotly_specs(app)
    assert len(specs) == 1
    trace = specs[0]["data"][0]
    assert list(trace["x"]) == EXPECTED_COUNTRIES
    assert list(trace["y"]) == pytest.approx(EXPECTED_MARGINS, abs=1e-5)
    assert list(trace["text"]) == EXPECTED_LABELS
    assert len(app.download_button) == 1

    for code_block in app.code:
        if code_block.language == "sql":
            assert "profit_margin_pct" in code_block.value
    _assert_no_raw_leaks(" ".join(texts))


def test_no_reexecution_on_rerun_and_navigation() -> None:
    factory = ScriptedClientFactory()
    app = make_app(client_factory=factory)
    submit_question(app, MARGIN_QUESTION)
    assert factory.call_count == 4

    app.run()
    assert factory.call_count == 4
    for page in ("Overview", "Visualizations", "SQL Workspace", "Data Quality", "Ask AI"):
        app.session_state["current_page"] = page
        app.run()
        assert factory.call_count == 4
    assert len(history_entries(app)) == 1
    assert len(plotly_specs(app)) == 1
    assert MARGIN_ANSWER in markdown_texts(app)


def test_suggestion_review_is_editable_and_does_not_auto_run() -> None:
    factory = ScriptedClientFactory(
        margin_steps(answer="Custom edited question answer."),
    )
    app = make_app(client_factory=factory)
    review_suggestion(app, "compare")
    assert factory.clients == []
    assert len(app.text_area) == 1
    assert "Which country generated the highest revenue? Create a bar chart." in app.text_area[0].value
    assert any(button.label == "Send question" for button in app.button)
    assert any(button.label == "Cancel" for button in app.button)
    assert history_entries(app) == []

    edited = "Which country generated the highest profit? Create a bar chart."
    send_reviewed_question(app, edited)
    assert len(factory.clients) == 1
    assert edited in markdown_texts(app)
    assert "Custom edited question answer." in markdown_texts(app)
    requests = factory.clients[0].requests
    assert any(edited in str(message.content or "") for message in requests[0].messages)


def test_suggestion_review_cancel_does_not_execute() -> None:
    factory = ScriptedClientFactory()
    app = make_app(client_factory=factory)
    review_suggestion(app, "trends")
    click_button(app, "Cancel")
    assert factory.clients == []
    assert app.session_state["ask_ai_draft"] is None
    assert history_entries(app) == []


def test_multiple_independent_runs_do_not_send_prior_conversation() -> None:
    factory = ScriptedClientFactory()
    app = make_app(client_factory=factory)
    submit_question(app, MARGIN_QUESTION)
    second_answer = "France leads on revenue in this independent answer."
    factory.steps = margin_steps(answer=second_answer)
    submit_question(app, "Which country generated the highest revenue?")

    assert len(factory.clients) == 2
    assert len(history_entries(app)) == 2
    assert len(app.chat_message) == 4
    assert MARGIN_ANSWER in markdown_texts(app)
    assert second_answer in markdown_texts(app)
    assert len(plotly_specs(app)) == 2

    for client, expected_question in zip(factory.clients, (MARGIN_QUESTION, "Which country generated the highest revenue?")):
        first_user_messages = [
            message.content
            for message in client.requests[0].messages
            if message.role == "user"
        ]
        assert first_user_messages == [expected_question]
        assert all(message.role != "assistant" for message in client.requests[0].messages)


def test_multiple_sql_results_associated_with_correct_sql_and_result_ids() -> None:
    steps = [
        tool_response(tool_call("c1", "get_dataset_schema", {})),
        tool_response(tool_call("c2", "execute_sql", {"sql": MARGIN_SQL})),
        tool_response(tool_call("c3", "execute_sql", {"sql": "SELECT country, COUNT(*) AS orders FROM dataset GROUP BY country"})),
        tool_response(
            tool_call(
                "c4",
                "create_chart",
                {
                    **MARGIN_CHART_ARGS,
                    "sql_result_id": "sql-2",
                    "chart_spec": {
                        "chart_type": "bar",
                        "x": "country",
                        "y": "orders",
                        "aggregation": "none",
                    },
                },
            )
        ),
        text_response("Two queries and a chart based on sql-2."),
    ]
    factory = ScriptedClientFactory(steps)
    app = make_app(client_factory=factory)
    submit_question(app, "Compare margins and order counts by country.")

    entry = history_entries(app)[0]
    assert entry["sql_result_refs"] == ["sql-1", "sql-2"]
    assert entry["chart_refs"] == ["chart-1"]
    assert entry["charts"][0]["source_id"] == "sql-2"
    assert entry["sql_results"][0]["sql"] == MARGIN_SQL
    assert "COUNT(*) AS orders" in entry["sql_results"][1]["sql"]
    assert len(app.download_button) == 2
    sql_codes = [block.value for block in app.code if block.language == "sql"]
    assert any("profit_margin_pct" in code for code in sql_codes)
    assert any("COUNT(*) AS orders" in code for code in sql_codes)
    assert any("**sql-1**" in text for text in markdown_texts(app))
    assert any("**sql-2**" in text for text in markdown_texts(app))


def test_csv_download_preserves_raw_decimal_dates_and_large_ints(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = capture_downloads(monkeypatch)
    frame = pd.DataFrame(
        {
            "label": ["A", "B"],
            "exact_amount": [Decimal("12345678901234567890.12345"), None],
            "order_day": [date(2024, 3, 1), None],
            "big_int": [9_223_372_036_854_775_807, 1],
            "nullable_int": pd.Series([10, None], dtype="Int64"),
        }
    )
    steps = [
        tool_response(tool_call("c1", "execute_sql", {"sql": "SELECT * FROM dataset"})),
        text_response("Exact values are preserved."),
    ]
    factory = ScriptedClientFactory(steps)
    app = make_app(client_factory=factory, dataframe=frame)
    submit_question(app, "Show exact values.")

    entry = history_entries(app)[0]
    assert len(entry["sql_results"]) == 1
    stored = entry["sql_results"][0]["dataframe"]
    expected_csv = stored.to_csv(index=False).encode("utf-8")
    assert len(app.download_button) == 1
    assert len(captured) == 1
    assert captured[0]["kwargs"]["data"] == expected_csv
    assert b"12345678901234567890.12345" in expected_csv
    assert b"2024-03-01" in expected_csv
    assert b"9223372036854775807" in expected_csv


def test_execution_details_use_actual_metrics_and_unavailable_for_missing_tokens() -> None:
    steps = [
        replace(
            tool_response(tool_call("c1", "get_dataset_schema", {}), usage_value=None),
            model="scripted-model-name",
        ),
        replace(text_response("No token counts reported.", usage_value=None), model="scripted-model-name"),
    ]
    factory = ScriptedClientFactory(steps)
    app = make_app(client_factory=factory)
    submit_question(app, "Give me an overview of this dataset.")
    metrics = history_entries(app)[0]["metrics"]
    assert metrics["model"] == "scripted-model-name"
    assert metrics["llm_calls"] == 2
    assert metrics["tool_calls"] == 1
    assert metrics["prompt_tokens"] is None
    assert metrics["completion_tokens"] is None
    assert metrics["total_tokens"] is None
    details = next(item for item in app.dataframe if "Unavailable" in str(item.value))
    assert "Unavailable" in str(details.value)
    assert "scripted-model-name" in str(details.value)
    assert "2" in str(details.value)


def test_execution_details_show_reported_tokens_and_recoveries() -> None:
    steps = [
        tool_response(
            tool_call("c1", "get_dataset_schema", {}),
            usage_value=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
        ),
        text_response(
            "Reported tokens.",
            usage_value=TokenUsage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
        ),
    ]
    factory = ScriptedClientFactory(steps)
    app = make_app(client_factory=factory)
    submit_question(app, "Give me an overview of this dataset.")
    metrics = history_entries(app)[0]["metrics"]
    assert metrics["prompt_tokens"] == 150
    assert metrics["completion_tokens"] == 30
    assert metrics["total_tokens"] == 180
    assert metrics["duplicate_recoveries"] == 0
    assert "180" in str(next(item for item in app.dataframe if "Total tokens" in str(item.value)).value)


# ---------------------------------------------------------------------------
# Clear chat, dataset changes, consent
# ---------------------------------------------------------------------------


def test_clear_chat_removes_questions_answers_sql_charts_and_pending_state() -> None:
    factory = ScriptedClientFactory()
    app = make_app(client_factory=factory)
    submit_question(app, MARGIN_QUESTION)
    assert len(history_entries(app)) == 1
    nonce = app.session_state["ask_ai_widget_nonce"]

    click_clear_chat(app)
    assert history_entries(app) == []
    assert app.session_state["ask_ai_pending_submission"] is None
    assert app.session_state["ask_ai_last_executed_token"] is None
    assert app.session_state["ask_ai_in_flight"] is False
    assert app.session_state["ask_ai_draft"] is None
    assert len(app.chat_message) == 0
    assert len(plotly_specs(app)) == 0
    assert len(app.download_button) == 0
    assert app.session_state["ask_ai_widget_nonce"] > nonce
    assert "Clear Chat" not in [button.label for button in app.button]
    assert factory.call_count == 4
    app.run()
    assert factory.call_count == 4


def test_dataset_change_and_same_filename_replacement_clear_ask_ai_state() -> None:
    factory = ScriptedClientFactory()
    app = make_app(client_factory=factory)
    app.session_state["ask_ai_consent"] = True
    app.session_state["ask_ai_consent_generation"] = 1
    submit_question(app, MARGIN_QUESTION)
    nonce = app.session_state["ask_ai_widget_nonce"]

    replacement = pd.DataFrame({"new_column": [1, 2, 3]})
    app.session_state["dataset_df"] = replacement
    app.session_state["dataset_generation"] = 2
    app.session_state["dataset_name"] = SAMPLE_DATASET_NAME
    app.session_state["dataset_source"] = "Sample dataset"
    app.session_state["metadata"] = {"rows": 3, "columns": 1, "dtypes": {"new_column": "int64"}}
    app.run()

    assert history_entries(app) == []
    assert app.session_state["ask_ai_consent"] is False
    assert app.session_state["ask_ai_consent_generation"] is None
    assert app.session_state["ask_ai_pending_submission"] is None
    assert app.session_state["ask_ai_widget_nonce"] > nonce
    assert "new_column" in str(app.session_state["metadata"]["dtypes"])
    assert len(app.chat_message) == 0
    assert factory.call_count == 4


def test_uploaded_dataset_requires_explicit_consent_and_resets_on_replacement() -> None:
    factory = ScriptedClientFactory()
    app = make_app(client_factory=factory, source="Uploaded file", name="sales_upload.csv")
    assert any("I consent to sending this uploaded dataset" in checkbox.label for checkbox in app.checkbox)
    assert len(app.checkbox) == 1
    assert app.chat_input[0].disabled is True
    assert "Send question" not in [button.label for button in app.button]
    assert factory.clients == []

    # Even a programmatically queued submission must not execute without consent.
    app.session_state["ask_ai_pending_submission"] = {"question": MARGIN_QUESTION, "token": "no-consent"}
    app.run()
    assert factory.clients == []
    assert history_entries(app) == []

    app.checkbox[0].check().run()
    assert app.chat_input[0].disabled is False
    assert app.session_state["ask_ai_consent"] is True
    submit_question(app, MARGIN_QUESTION)
    assert factory.call_count == 4
    assert len(history_entries(app)) == 1

    # A new upload resets consent and history.
    app.session_state["dataset_df"] = pd.DataFrame({"a": [1, 2]})
    app.session_state["dataset_generation"] = 2
    app.session_state["dataset_source"] = "Uploaded file"
    app.session_state["dataset_name"] = "second_upload.csv"
    app.run()
    assert app.session_state["ask_ai_consent"] is False
    assert app.checkbox[0].value is False
    assert app.chat_input[0].disabled is True
    assert history_entries(app) == []


def test_uploaded_file_with_sample_filename_still_requires_consent() -> None:
    factory = ScriptedClientFactory()
    app = make_app(client_factory=factory, source="Uploaded file", name=SAMPLE_DATASET_NAME)
    assert len(app.checkbox) == 1
    assert app.chat_input[0].disabled is True


# ---------------------------------------------------------------------------
# Errors, untrusted text, memory bounds, isolation
# ---------------------------------------------------------------------------


def test_missing_credentials_shows_actionable_configuration_error() -> None:
    app = make_app()
    submit_question(app, MARGIN_QUESTION)
    entries = history_entries(app)
    assert len(entries) == 1
    assert entries[0]["success"] is False
    assert entries[0]["error"]["code"] == "CONFIGURATION"
    assert any("GROQ_API_KEY" in warning.value for warning in app.error)
    _assert_no_raw_leaks(" ".join(error.value for error in app.error))


@pytest.mark.parametrize(
    ("error", "expected_fragment", "unexpected_fragment"),
    [
        (AIRateLimitError("Rate limit hit", retry_after_seconds=12.5), "Retry after 12.5 seconds.", None),
        (AIRateLimitError("Rate limit hit"), "No automatic retry is attempted.", "Retry after"),
        (AIAuthenticationError("invalid api key gsk_test_fake_key"), "Check the configured API key", "gsk_test_fake_key"),
        (AITimeoutError("Timed out reading /Users/secret/path"), "timed out", "/Users/secret/path"),
    ],
)
def test_provider_errors_are_friendly_and_redacted(
    error: Exception, expected_fragment: str, unexpected_fragment: str | None
) -> None:
    factory = ScriptedClientFactory([error])
    app = make_app(client_factory=factory)
    submit_question(app, MARGIN_QUESTION)
    assert len(history_entries(app)) == 1
    assert len(factory.clients) == 1
    text = " ".join(item.value for item in app.error)
    assert expected_fragment in text
    if unexpected_fragment is not None:
        assert unexpected_fragment not in text
    _assert_no_raw_leaks(text)


def test_partial_sql_and_charts_preserved_on_failure_with_incomplete_label() -> None:
    steps = [
        tool_response(tool_call("c1", "get_dataset_schema", {})),
        tool_response(tool_call("c2", "execute_sql", {"sql": MARGIN_SQL})),
        AIRateLimitError("Provider quota exceeded", retry_after_seconds=3),
    ]
    factory = ScriptedClientFactory(steps)
    app = make_app(client_factory=factory)
    submit_question(app, MARGIN_QUESTION)
    entry = history_entries(app)[0]
    assert entry["success"] is False
    assert entry["final_answer"] is None
    assert entry["sql_result_refs"] == ["sql-1"]
    assert len(entry["sql_results"]) == 1
    assert any("incomplete" in warning.value.lower() for warning in app.warning)
    assert len(app.download_button) == 1
    assert factory.call_count == 3


def test_untrusted_model_text_is_sanitized_without_auto_loading_content() -> None:
    hostile = (
        "Safe insight with <script>alert(1)</script>, <img src='https://evil.example/x.png'>, "
        "![remote](https://evil.example/track.png), [bad](javascript:alert(2)),\n"
        "```python\nimport os; os.system('rm -rf /')\n```\n"
        "| Country | Margin |\n| --- | --- |\n| Italy | 34.27% |"
    )
    assert sanitize_model_markdown(hostile).count("&lt;script&gt;") == 1
    factory = ScriptedClientFactory(margin_steps(answer=hostile))
    app = make_app(client_factory=factory)
    submit_question(app, MARGIN_QUESTION)
    texts = markdown_texts(app)
    rendered = " ".join(texts)
    assert "&lt;script&gt;" in rendered
    assert "<script>" not in rendered
    assert "<img" not in rendered
    assert "evil.example/track.png" not in rendered
    assert "javascript:" not in rendered
    assert "```python" not in rendered
    assert "| Italy | 34.27% |" in rendered
    assert not any("import os" in block.value for block in app.code if block.language == "python")


def test_friendly_error_message_never_invents_retry_after() -> None:
    assert "Retry after" not in friendly_error_message({"code": "RATE_LIMIT", "message": "Limited"}, "rate_limit")
    assert "Retry after 5 seconds." in friendly_error_message(
        {"code": "RATE_LIMIT", "message": "Limited", "details": {"retry_after_seconds": 5}},
        "rate_limit",
    )
    assert friendly_error_message({"code": "PROVIDER_TIMEOUT", "message": "raw traceback"}, "timeout") == (
        friendly_error_message({"code": "PROVIDER_TIMEOUT", "message": "other raw details"}, "timeout")
    )


def _synthetic_entry(index: int, *, chart_bytes: int = 1024, frame: Any = None) -> dict[str, Any]:
    entry = build_error_entry(
        question=f"Question {index}",
        dataset_name="sample.csv",
        dataset_generation=1,
        message=f"Answer {index}",
    )
    entry["final_answer"] = f"Answer {index}"
    entry["sql_results"] = [
        {
            "result_id": "sql-1",
            "sql": "SELECT value FROM dataset",
            "dataframe": frame,
            "row_count": 4000 if frame is not None else 0,
            "column_count": 1,
            "truncated": False,
            "limit_applied": None,
        }
    ]
    entry["charts"] = [
        {
            "chart_id": f"chart-{index}",
            "source": "sql_result",
            "source_id": "sql-1",
            "figure": None,
            "title": None,
            "warnings": [],
            "size_bytes": chart_bytes,
        }
    ]
    entry["chart_refs"] = [f"chart-{index}"]
    entry["sql_result_refs"] = ["sql-1"]
    entry["bytes"] = estimate_entry_bytes(entry)
    return entry


def test_history_bounds_evict_oldest_runs_and_artifacts_deterministically() -> None:
    small = [_synthetic_entry(index) for index in range(12)]
    bounded_runs = enforce_history_bounds(small)
    assert len(bounded_runs) == MAX_HISTORY_RUNS
    assert [entry["question"] for entry in bounded_runs] == [
        f"Question {index}" for index in range(2, 12)
    ]

    big_frame = pd.DataFrame({"value": list(range(4000))})
    big = [
        _synthetic_entry(index, chart_bytes=7 * 1024 * 1024, frame=big_frame if index == 2 else None)
        for index in range(5)
    ]
    assert total_history_bytes(big) > MAX_ARTIFACT_MEMORY_BYTES
    bounded_bytes = enforce_history_bounds(big)
    assert [entry["question"] for entry in bounded_bytes] == [f"Question {index}" for index in range(5)]
    assert total_history_bytes(bounded_bytes) <= MAX_ARTIFACT_MEMORY_BYTES
    assert bounded_bytes[0]["charts"] == []
    assert bounded_bytes[0]["artifacts_evicted"] is True
    assert bounded_bytes[0]["final_answer"] == "Answer 0"
    assert bounded_bytes[1]["charts"][0]["chart_id"] == "chart-1"
    assert bounded_bytes[4]["charts"][0]["chart_id"] == "chart-4"


def test_eviction_notice_shown_while_text_answer_preserved() -> None:
    entry = build_error_entry(
        question="Kept question",
        dataset_name="sample.csv",
        dataset_generation=1,
        message="Kept answer",
    )
    entry["final_answer"] = "Kept answer"
    entry["artifacts_evicted"] = True
    entry["chart_refs"] = ["chart-1"]
    entry["sql_result_refs"] = []
    app = make_app()
    app.session_state["ask_ai_history"] = [entry]
    app.run()
    texts = markdown_texts(app)
    assert "Kept question" in texts
    assert "Kept answer" in texts
    notices = [warning.value for warning in app.warning]
    assert any("memory budget" in notice for notice in notices)
    assert sum("memory budget" in notice for notice in notices) == 1


def test_ask_ai_state_is_independent_of_sql_workspace_and_chart_builder() -> None:
    factory = ScriptedClientFactory()
    app = make_app(client_factory=factory)
    app.session_state["sql_results"] = {"sentinel": "sql-workspace-value"}
    app.session_state["viz_chart_spec"] = {"sentinel": "chart-builder-value"}
    submit_question(app, MARGIN_QUESTION)
    assert app.session_state["sql_results"] == {"sentinel": "sql-workspace-value"}
    assert app.session_state["viz_chart_spec"] == {"sentinel": "chart-builder-value"}
    click_clear_chat(app)
    assert app.session_state["sql_results"] == {"sentinel": "sql-workspace-value"}
    assert app.session_state["viz_chart_spec"] == {"sentinel": "chart-builder-value"}


def test_download_and_expander_interactions_never_reexecute_agent() -> None:
    factory = ScriptedClientFactory()
    app = make_app(client_factory=factory)
    submit_question(app, MARGIN_QUESTION)
    assert factory.call_count == 4
    assert any(item.label == "View generated SQL" for item in app.expander)
    assert any(item.label == "View query results" for item in app.expander)
    # AppTest renders expander contents without triggering a script rerun;
    # explicit reruns must also stay execution-free.
    for _ in range(3):
        app.run()
        assert factory.call_count == 4
    assert len(app.download_button) == 1
    assert app.download_button[0].url
    assert factory.call_count == 4
