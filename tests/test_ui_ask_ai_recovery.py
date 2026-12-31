"""Offline tests for explicit, tool-free interpretation recovery after rate limits."""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.ai import AIRateLimitError
from src.ai.schemas import LLMResponse, ToolCall
from src.data_loader import get_dataset_metadata, get_descriptive_statistics, load_csv
from src.ui import ai_service as service
from src.ui import ai_state as state
from src.ui.sample_data import SAMPLE_DATASET_PATH
from tests.ask_ai_helpers import (
    MARGIN_QUESTION,
    MARGIN_SQL,
    ScriptedClientFactory,
    click_button,
    history_entries,
    make_app,
    submit_question,
)
from tests.fake_llm_client import FakeLLMClient, text_response, tool_call, tool_response

pytestmark = pytest.mark.usefixtures("isolated_ai_env")

RECOVERY_ANSWER = "Revenue declined by 0.72%, from 782899.04 in 2024 to 777283.25 in 2025."

ANNUAL_SQL = (
    "SELECT CAST(SUBSTR(order_date, 1, 4) AS INTEGER) AS year, "
    "ROUND(SUM(revenue), 2) AS total_revenue "
    "FROM dataset GROUP BY year ORDER BY year"
)
MONTHLY_SQL = (
    "SELECT SUBSTR(order_date, 1, 7) AS month, "
    "ROUND(SUM(revenue), 2) AS monthly_revenue "
    "FROM dataset GROUP BY month ORDER BY month"
)
MONTHLY_CHART_ARGS: dict[str, Any] = {
    "source": "sql_result",
    "sql_result_id": "sql-2",
    "chart_spec": {
        "chart_type": "line",
        "x": "month",
        "y": "monthly_revenue",
        "aggregation": "none",
        "sort": "none",
    },
}

ANNUAL_STEPS = [
    tool_response(tool_call("c1", "get_dataset_schema", {})),
    tool_response(tool_call("c2", "execute_sql", {"sql": ANNUAL_SQL})),
    tool_response(tool_call("c3", "execute_sql", {"sql": MONTHLY_SQL})),
    tool_response(tool_call("c4", "create_chart", MONTHLY_CHART_ARGS)),
]


class SequentialFactory:
    """One scripted FakeLLMClient per explicit client construction."""

    def __init__(self, scripted_clients: list[list[Any]]) -> None:
        self.scripted_clients = list(scripted_clients)
        self.clients: list[FakeLLMClient] = []

    def __call__(self) -> FakeLLMClient:
        steps = self.scripted_clients[len(self.clients)]
        client = FakeLLMClient(steps)
        client.model = "scripted-recovery-model"
        self.clients.append(client)
        return client


def _rate_limit_factory(*, retry_after: float | None = 0.0) -> SequentialFactory:
    error = AIRateLimitError("Free-tier quota exceeded.", retry_after_seconds=retry_after)
    return SequentialFactory([ANNUAL_STEPS + [error], [text_response(RECOVERY_ANSWER)]])


def _submit_partial(app: Any, factory: SequentialFactory) -> None:
    submit_question(app, MARGIN_QUESTION)
    entry = history_entries(app)[0]
    assert entry["termination_reason"] == "rate_limit"
    assert entry["success"] is False
    assert entry["final_answer"] is None
    assert len(entry["sql_results"]) == 2
    assert len(entry["charts"]) == 1


def test_partial_rate_limit_shows_exact_message_and_recovery_button() -> None:
    factory = _rate_limit_factory(retry_after=12.5)
    app = make_app(client_factory=factory)
    _submit_partial(app, factory)

    assert state.RATE_LIMIT_PARTIAL_MESSAGE in [item.value for item in app.error]
    assert any(button.label == "Generate interpretation" for button in app.button)
    combined_error = " ".join(item.value for item in list(app.error) + list(app.caption))
    assert "Retry after 12.5 seconds." in combined_error
    assert "No automatic retry is attempted." in combined_error
    assert len(history_entries(app)[0]["sql_results"]) == 2
    assert len(history_entries(app)[0]["charts"]) == 1


def test_explicit_recovery_uses_one_tool_free_request_and_attaches_answer() -> None:
    factory = _rate_limit_factory()
    app = make_app(client_factory=factory)
    _submit_partial(app, factory)
    before = history_entries(app)[0]
    base_llm_calls = before["metrics"]["llm_calls"]
    base_prompt = before["metrics"]["prompt_tokens"]

    click_button(app, "Generate interpretation")
    assert len(factory.clients) == 2
    recovery_client = factory.clients[1]
    assert recovery_client.call_count == 1
    request = recovery_client.requests[0]
    assert request.tools == ()
    prompt = "\n".join(message.content or "" for message in request.messages)
    assert MARGIN_QUESTION in prompt
    assert "782899.04" in prompt
    assert "777283.25" in prompt
    assert '"monthly_revenue"' in prompt
    assert '"resolved_config"' not in prompt or '"chart_type":"line"' in prompt
    assert "plotly" not in prompt.lower()

    after = history_entries(app)[0]
    assert len(history_entries(app)) == 1
    assert after["run_id"] == before["run_id"]
    assert after["final_answer"] == RECOVERY_ANSWER
    assert after["success"] is True
    assert after["interpretation_recovered"] is True
    assert after["sql_result_refs"] == before["sql_result_refs"]
    assert after["chart_refs"] == before["chart_refs"]
    assert after["charts"] == before["charts"]
    assert after["sql_results"] == before["sql_results"]
    assert after["metrics"]["recovery_llm_calls"] == 1
    assert after["metrics"]["cumulative_llm_calls"] == base_llm_calls + 1
    assert after["metrics"]["recovery_prompt_tokens"] == 12
    assert after["metrics"]["cumulative_prompt_tokens"] == base_prompt + 12
    assert not any(button.label == "Generate interpretation" for button in app.button)
    assert len([message.value for message in app.markdown if "Revenue declined" in message.value]) == 1


def test_recovery_never_auto_triggers_on_rerun_or_duplicate_submission() -> None:
    factory = _rate_limit_factory()
    app = make_app(client_factory=factory)
    _submit_partial(app, factory)
    assert len(factory.clients) == 1

    app.run()
    app.run()
    assert len(factory.clients) == 1
    assert history_entries(app)[0]["final_answer"] is None

    click_button(app, "Generate interpretation")
    assert len(factory.clients) == 2
    app.run()
    app.run()
    assert len(factory.clients) == 2
    assert factory.clients[1].call_count == 1


def test_repeated_recovery_failure_preserves_evidence_and_counts_every_call() -> None:
    factory = SequentialFactory(
        [
            ANNUAL_STEPS + [AIRateLimitError("Quota exceeded")],
            [AIRateLimitError("Quota exceeded", retry_after_seconds=0.0)],
            [text_response(RECOVERY_ANSWER)],
        ]
    )
    app = make_app(client_factory=factory)
    _submit_partial(app, factory)
    base_llm_calls = history_entries(app)[0]["metrics"]["llm_calls"]

    click_button(app, "Generate interpretation")
    failed = history_entries(app)[0]
    assert failed["final_answer"] is None
    assert failed["interpretation_recovered"] is False
    assert failed["recovery_error"]["code"] == "RATE_LIMIT"
    assert "No automatic retry is attempted." in (failed["recovery_error_message"] or "")
    assert failed["metrics"]["recovery_llm_calls"] == 1
    assert failed["metrics"]["cumulative_llm_calls"] == base_llm_calls + 1
    assert len(failed["sql_results"]) == 2
    assert len(failed["charts"]) == 1
    assert any(button.label == "Generate interpretation" for button in app.button)

    click_button(app, "Generate interpretation")
    recovered = history_entries(app)[0]
    assert len(factory.clients) == 3
    assert all(client.call_count == 1 for client in factory.clients[1:])
    assert all(client.requests[0].tools == () for client in factory.clients[1:])
    assert recovered["final_answer"] == RECOVERY_ANSWER
    assert recovered["metrics"]["recovery_llm_calls"] == 2
    assert recovered["metrics"]["cumulative_llm_calls"] == base_llm_calls + 2
    assert recovered["metrics"]["recovery_prompt_tokens"] == 12
    assert recovered["metrics"]["cumulative_prompt_tokens"] == (
        recovered["metrics"]["prompt_tokens"] + 12
    )


def test_repeated_recovery_tokens_accumulate_accurately() -> None:
    factory = _rate_limit_factory()
    app = make_app(client_factory=factory)
    _submit_partial(app, factory)
    entry = history_entries(app)[0]
    base_prompt = entry["metrics"]["prompt_tokens"]

    first = service.recover_interpretation(entry, client_factory=lambda: FakeLLMClient([text_response(RECOVERY_ANSWER)]))
    assert first["metrics"]["recovery_llm_calls"] == 1
    assert first["metrics"]["recovery_prompt_tokens"] == 12
    assert first["metrics"]["cumulative_prompt_tokens"] == base_prompt + 12

    # Simulate one more explicit attempt after a lost interpretation to verify
    # cumulative accounting never overwrites previously reported recovery tokens.
    retry_source = dict(first)
    retry_source["final_answer"] = None
    retry_source["interpretation_recovered"] = False
    second = service.recover_interpretation(
        retry_source, client_factory=lambda: FakeLLMClient([text_response(RECOVERY_ANSWER)])
    )
    assert second["metrics"]["recovery_llm_calls"] == 2
    assert second["metrics"]["recovery_prompt_tokens"] == 24
    assert second["metrics"]["cumulative_prompt_tokens"] == base_prompt + 24


def test_recovery_respects_provider_retry_after() -> None:
    factory = _rate_limit_factory(retry_after=120.0)
    app = make_app(client_factory=factory)
    _submit_partial(app, factory)
    button = next(button for button in app.button if button.label == "Generate interpretation")
    assert button.disabled is True
    assert any("120 seconds" in caption.value for caption in app.caption)
    app.run()
    assert len(factory.clients) == 1


def test_recovery_does_not_invent_retry_timing() -> None:
    factory = _rate_limit_factory(retry_after=None)
    app = make_app(client_factory=factory)
    _submit_partial(app, factory)
    button = next(button for button in app.button if button.label == "Generate interpretation")
    assert button.disabled is False
    assert history_entries(app)[0]["recovery_retry_after_seconds"] is None
    captions = " ".join(item.value for item in app.caption)
    assert "Retry after" not in captions
    assert "No automatic retry is attempted." in captions


def test_dataset_replacement_invalidates_recovery() -> None:
    factory = _rate_limit_factory()
    app = make_app(client_factory=factory)
    _submit_partial(app, factory)
    old_entry = history_entries(app)[0]

    app.session_state["dataset_generation"] = 2
    app.session_state["dataset_df"] = load_csv(SAMPLE_DATASET_PATH).head(100)
    app.session_state["metadata"] = get_dataset_metadata(app.session_state["dataset_df"], source_name="replacement.csv")
    app.session_state["statistics"] = get_descriptive_statistics(app.session_state["dataset_df"])
    app.run()

    assert history_entries(app) == []
    assert not any(button.label == "Generate interpretation" for button in app.button)
    fresh_client = FakeLLMClient([text_response("Should not be called.")])
    untouched = service.recover_interpretation(
        old_entry, dataset_generation=2, client_factory=lambda: fresh_client
    )
    assert fresh_client.call_count == 0
    assert untouched["final_answer"] is None


def test_artifact_eviction_blocks_recovery_without_executions() -> None:
    factory = _rate_limit_factory()
    app = make_app(client_factory=factory)
    _submit_partial(app, factory)
    entry = history_entries(app)[0]

    evicted = state.enforce_history_bounds([dict(entry)], max_bytes=1)[0]
    assert evicted["artifacts_evicted"] is True
    assert state.has_sufficient_recovery_evidence(evicted) is False
    fresh_client = FakeLLMClient([text_response("Should not be called.")])
    untouched = service.recover_interpretation(evicted, client_factory=lambda: fresh_client)
    assert fresh_client.call_count == 0
    assert untouched["final_answer"] is None

    app.session_state["ask_ai_history"] = [evicted]
    app.run()
    assert any(state.INSUFFICIENT_EVIDENCE_MESSAGE in warning.value for warning in app.warning)
    button = next(
        (button for button in app.button if button.label == "Generate interpretation"),
        None,
    )
    assert button is None or button.disabled is True


def test_consent_gate_blocks_recovery_for_uploaded_dataset() -> None:
    factory = _rate_limit_factory()
    app = make_app(client_factory=factory, source="Uploaded file", name="uploaded.csv")
    app.checkbox[0].check().run()
    _submit_partial(app, factory)
    entry = history_entries(app)[0]

    fresh_client = FakeLLMClient([text_response("Should not be called.")])
    untouched = service.recover_interpretation(
        entry, consent_granted=False, client_factory=lambda: fresh_client
    )
    assert fresh_client.call_count == 0
    assert untouched["final_answer"] is None

    app.checkbox[0].uncheck().run()
    button = next(button for button in app.button if button.label == "Generate interpretation")
    assert button.disabled is True
    assert any("consent" in caption.value.lower() for caption in app.caption)


def test_independent_sessions_do_not_share_recovery_state() -> None:
    factory_a = _rate_limit_factory()
    factory_b = _rate_limit_factory()
    app_a = make_app(client_factory=factory_a)
    app_b = make_app(client_factory=factory_b)
    _submit_partial(app_a, factory_a)
    _submit_partial(app_b, factory_b)
    assert app_a.session_state["ask_ai_history"][0]["run_id"] != app_b.session_state["ask_ai_history"][0]["run_id"]

    click_button(app_a, "Generate interpretation")
    assert len(factory_a.clients) == 2
    assert len(factory_b.clients) == 1
    assert app_b.session_state["ask_ai_history"][0]["final_answer"] is None

    click_button(app_b, "Generate interpretation")
    assert len(factory_b.clients) == 2
    assert app_a.session_state["ask_ai_history"][0]["final_answer"] == RECOVERY_ANSWER
    assert app_b.session_state["ask_ai_history"][0]["final_answer"] == RECOVERY_ANSWER


def test_recovery_evidence_is_compact_exact_and_discloses_limitations() -> None:
    factory = _rate_limit_factory()
    app = make_app(client_factory=factory)
    _submit_partial(app, factory)
    entry = history_entries(app)[0]
    evidence_json, limitations = service.build_recovery_evidence(entry)
    assert len(evidence_json) <= service.MAX_RECOVERY_EVIDENCE_CHARS
    assert limitations == []
    evidence = json.loads(evidence_json)
    assert len(evidence["sql_results"]) == 2
    assert len(evidence["sql_results"][1]["rows"]) == 24
    assert evidence["sql_results"][1]["rows"][0] == ["2024-01", 55037.29]
    assert evidence["sql_results"][1]["rows"][-1] == ["2025-12", 73112.62]
    assert evidence["charts"][0]["source_id"] == "sql-2"
    assert evidence["charts"][0]["chart_type"] == "line"
    assert "plotly" not in evidence_json.lower()


def test_recovery_rejects_tool_calls_and_incomplete_evidence() -> None:
    factory = _rate_limit_factory()
    app = make_app(client_factory=factory)
    _submit_partial(app, factory)
    entry = history_entries(app)[0]

    tool_call_response = LLMResponse(
        content="",
        tool_calls=(ToolCall(id="bad-tool", name="execute_sql", arguments='{"sql":"SELECT 1"}'),),
        finish_reason="tool_calls",
        usage=None,
        model="scripted-recovery-model",
    )
    bad_client = FakeLLMClient([tool_call_response])
    rejected = service.recover_interpretation(entry, client_factory=lambda: bad_client)
    assert bad_client.call_count == 1
    assert rejected["final_answer"] is None
    assert rejected["interpretation_recovered"] is False
    assert rejected["recovery_error"]["code"] == "MALFORMED_TOOL_CALLS"
    assert len(rejected["sql_results"]) == 2
    assert len(rejected["charts"]) == 1

    incomplete = dict(entry)
    incomplete["sql_results"] = []
    incomplete["sql_result_refs"] = []
    no_client = FakeLLMClient([text_response("Should not be called.")])
    untouched = service.recover_interpretation(incomplete, client_factory=lambda: no_client)
    assert no_client.call_count == 0
    assert untouched["final_answer"] is None
