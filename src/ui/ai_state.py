"""Session-state helpers for the Ask AI conversational interface.

Conversation entries are lightweight snapshots stored in Streamlit session
state only. Each entry keeps the written answer, structured trace, execution
metrics, and only the SQL result frames and Plotly figures referenced by that
answer. Full ``AnalysisContext`` instances are never retained.
"""

from __future__ import annotations

import time
from copy import deepcopy
from typing import Any
from uuid import uuid4

import streamlit as st

from src.ui.sample_data import SAMPLE_DATASET_NAME

MAX_HISTORY_RUNS = 10
MAX_ARTIFACT_MEMORY_BYTES = 32 * 1024 * 1024
SAMPLE_DATASET_SOURCE = "Sample dataset"
ARTIFACT_EVICTION_MESSAGE = (
    "Older charts or query results were removed to stay within the session "
    "history memory budget. The written answer is preserved."
)
RATE_LIMIT_PARTIAL_MESSAGE = (
    "Analysis partially completed. Your available results are preserved. "
    "AI interpretation is temporarily unavailable due to provider limits."
)
INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Valid analytical results are no longer available for this question, so "
    "interpretation cannot be generated without unsupported conclusions."
)

ASK_AI_DEFAULTS: dict[str, Any] = {
    "ask_ai_history": [],
    "ask_ai_in_flight": False,
    "ask_ai_pending_submission": None,
    "ask_ai_last_executed_token": None,
    "ask_ai_recovery_in_flight": False,
    "ask_ai_pending_recovery": None,
    "ask_ai_last_recovery_token": None,
    "ask_ai_consent": False,
    "ask_ai_consent_generation": None,
    "ask_ai_bound_generation": None,
    "ask_ai_bound_dataframe_id": None,
    "ask_ai_draft": None,
    "ask_ai_draft_card": None,
    "ask_ai_notice": None,
    "ask_ai_widget_nonce": 0,
}


def initialize_ask_ai_state() -> None:
    """Initialize Ask AI session-state keys without touching provider state."""
    for key, value in ASK_AI_DEFAULTS.items():
        st.session_state.setdefault(key, deepcopy(value))


def reset_ask_ai_state(*, notice: str | None = None) -> None:
    """Clear all Ask AI state while keeping any injected test client factory."""
    nonce = int(st.session_state.get("ask_ai_widget_nonce", 0)) + 1
    for key, value in ASK_AI_DEFAULTS.items():
        st.session_state[key] = deepcopy(value)
    st.session_state["ask_ai_widget_nonce"] = nonce
    st.session_state["ask_ai_notice"] = notice


def sync_ask_ai_state() -> None:
    """Reset Ask AI state when the active dataset is cleared or replaced."""
    generation = int(st.session_state.get("dataset_generation", 0))
    dataframe = st.session_state.get("dataset_df")
    dataframe_id = id(dataframe) if dataframe is not None else None
    bound_generation = st.session_state.get("ask_ai_bound_generation")
    bound_id = st.session_state.get("ask_ai_bound_dataframe_id")

    generation_changed = bound_generation != generation
    dataframe_changed = bound_id != dataframe_id
    if generation_changed or dataframe_changed:
        reset_ask_ai_state()
    st.session_state["ask_ai_bound_generation"] = generation
    st.session_state["ask_ai_bound_dataframe_id"] = dataframe_id


def clear_chat() -> None:
    """Remove all questions, answers, artifacts, metrics and pending submissions."""
    nonce = int(st.session_state.get("ask_ai_widget_nonce", 0)) + 1
    for key in (
        "ask_ai_history",
        "ask_ai_pending_submission",
        "ask_ai_last_executed_token",
        "ask_ai_in_flight",
        "ask_ai_recovery_in_flight",
        "ask_ai_pending_recovery",
        "ask_ai_last_recovery_token",
        "ask_ai_draft",
        "ask_ai_draft_card",
    ):
        st.session_state[key] = deepcopy(ASK_AI_DEFAULTS[key])
    st.session_state["ask_ai_widget_nonce"] = nonce
    st.session_state["ask_ai_notice"] = "Chat cleared."


def is_uploaded_dataset() -> bool:
    """Return True when the active dataset came from a user upload."""
    source = str(st.session_state.get("dataset_source") or "")
    name = str(st.session_state.get("dataset_name") or "")
    if source == SAMPLE_DATASET_SOURCE:
        return False
    if source == "Uploaded file":
        return True
    if not source and name == SAMPLE_DATASET_NAME:
        return False
    return bool(source)


def consent_required() -> bool:
    """Uploaded datasets require explicit user opt-in before external analysis."""
    return is_uploaded_dataset()


def consent_granted() -> bool:
    """Return True when external AI analysis is permitted for the active dataset."""
    if not consent_required():
        return True
    generation = int(st.session_state.get("dataset_generation", 0))
    return bool(st.session_state.get("ask_ai_consent")) and (
        st.session_state.get("ask_ai_consent_generation") == generation
    )


def set_consent(granted: bool) -> None:
    """Record consent bound to the active dataset generation."""
    st.session_state["ask_ai_consent"] = bool(granted)
    st.session_state["ask_ai_consent_generation"] = (
        int(st.session_state.get("dataset_generation", 0)) if granted else None
    )


def queue_submission(question: str) -> None:
    """Queue an explicit question with a unique submission token."""
    st.session_state["ask_ai_pending_submission"] = {
        "question": str(question),
        "token": uuid4().hex,
    }


def consume_pending_submission() -> dict[str, str] | None:
    """Take and clear the pending explicit submission, if any."""
    pending = st.session_state.get("ask_ai_pending_submission")
    st.session_state["ask_ai_pending_submission"] = None
    if isinstance(pending, dict) and isinstance(pending.get("question"), str):
        return {
            "question": pending["question"],
            "token": str(pending.get("token") or ""),
        }
    return None


def mark_submission_executed(token: str) -> bool:
    """Return True once per token, preventing duplicate execution on reruns."""
    if token and st.session_state.get("ask_ai_last_executed_token") == token:
        return False
    st.session_state["ask_ai_last_executed_token"] = token or uuid4().hex
    return True


def set_draft(question: str, card: str | None = None) -> None:
    """Store a suggested or edited question for user review before submission."""
    st.session_state["ask_ai_draft"] = question
    st.session_state["ask_ai_draft_card"] = card


def clear_draft() -> None:
    """Dismiss the review draft."""
    st.session_state["ask_ai_draft"] = None
    st.session_state["ask_ai_draft_card"] = None


def get_history() -> list[dict[str, Any]]:
    """Return the stored conversation snapshots."""
    history = st.session_state.get("ask_ai_history")
    return history if isinstance(history, list) else []


def estimate_entry_bytes(entry: dict[str, Any]) -> int:
    """Estimate the in-memory footprint of one conversation snapshot."""
    total = 0
    for value in (
        entry.get("question"),
        entry.get("final_answer"),
        entry.get("termination_reason"),
    ):
        if isinstance(value, str):
            total += len(value.encode("utf-8"))
    for section in ("steps", "warnings", "executed_sql", "metrics", "error"):
        total += len(str(entry.get(section) or "").encode("utf-8"))
    for record in entry.get("sql_results") or []:
        total += len(str(record.get("sql") or "").encode("utf-8"))
        frame = record.get("dataframe")
        if frame is not None and hasattr(frame, "memory_usage"):
            try:
                total += int(frame.memory_usage(deep=True).sum())
            except (TypeError, ValueError):
                total += len(str(frame).encode("utf-8"))
    for chart in entry.get("charts") or []:
        size = chart.get("size_bytes")
        if isinstance(size, int) and size >= 0:
            total += size
        else:
            figure = chart.get("figure")
            if figure is not None and hasattr(figure, "to_json"):
                total += len(figure.to_json().encode("utf-8"))
    return total


def total_history_bytes(history: list[dict[str, Any]]) -> int:
    """Return the combined estimated artifact/memory footprint of the history."""
    return sum(estimate_entry_bytes(entry) for entry in history)


def enforce_history_bounds(
    history: list[dict[str, Any]],
    *,
    max_runs: int = MAX_HISTORY_RUNS,
    max_bytes: int = MAX_ARTIFACT_MEMORY_BYTES,
) -> list[dict[str, Any]]:
    """Apply deterministic oldest-first run and artifact-memory eviction."""
    bounded = list(history)
    while len(bounded) > max_runs:
        bounded.pop(0)

    while total_history_bytes(bounded) > max_bytes:
        candidate = next(
            (entry for entry in bounded if entry.get("charts") or entry.get("sql_results")),
            None,
        )
        if candidate is None:
            if len(bounded) > 1:
                bounded.pop(0)
                continue
            break
        if candidate.get("charts"):
            candidate["charts"] = []
        elif candidate.get("sql_results"):
            candidate["sql_results"] = []
        candidate["artifacts_evicted"] = True
        candidate["artifact_eviction_reason"] = ARTIFACT_EVICTION_MESSAGE
    return bounded


def append_history_entry(entry: dict[str, Any]) -> None:
    """Store one completed analysis snapshot under bounded history limits."""
    history = get_history()
    history.append(entry)
    st.session_state["ask_ai_history"] = enforce_history_bounds(history)


def queue_recovery(run_id: str) -> None:
    """Queue one explicit interpretation recovery for a specific history entry."""
    st.session_state["ask_ai_pending_recovery"] = {
        "run_id": str(run_id),
        "token": uuid4().hex,
    }


def consume_pending_recovery() -> dict[str, str] | None:
    """Take and clear one pending recovery request, if any."""
    pending = st.session_state.get("ask_ai_pending_recovery")
    st.session_state["ask_ai_pending_recovery"] = None
    if isinstance(pending, dict) and isinstance(pending.get("run_id"), str):
        return {"run_id": pending["run_id"], "token": str(pending.get("token") or "")}
    return None


def mark_recovery_executed(token: str) -> bool:
    """Return True once per explicit recovery token, preventing rerun duplicates."""
    if token and st.session_state.get("ask_ai_last_recovery_token") == token:
        return False
    st.session_state["ask_ai_last_recovery_token"] = token or uuid4().hex
    return True


def rate_limit_retry_after(entry: dict[str, Any]) -> float | None:
    """Return provider-reported retry-after seconds only when present and valid."""
    error = entry.get("error") if isinstance(entry.get("error"), dict) else {}
    details = error.get("details") if isinstance(error.get("details"), dict) else {}
    value = details.get("retry_after_seconds")
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 <= value <= 86400
        and value == value
    ):
        return float(value)
    return None


def recovery_wait_seconds(entry: dict[str, Any], *, now: float | None = None) -> float:
    """Return remaining provider-requested wait in seconds, if any."""
    available_at = entry.get("recovery_available_at")
    if isinstance(available_at, (int, float)) and not isinstance(available_at, bool):
        return max(0.0, float(available_at) - (time.monotonic() if now is None else now))
    return 0.0


def has_sufficient_recovery_evidence(entry: dict[str, Any]) -> bool:
    """Confirm valid, non-evicted SQL evidence and intact artifact references."""
    if not isinstance(entry, dict) or entry.get("artifacts_evicted"):
        return False
    sql_refs = list(entry.get("sql_result_refs") or [])
    chart_refs = list(entry.get("chart_refs") or [])
    sql_results = list(entry.get("sql_results") or [])
    charts = list(entry.get("charts") or [])
    if len(sql_results) != len(set(sql_refs)) or len(charts) != len(set(chart_refs)):
        return False
    for chart in charts:
        if not isinstance(chart, dict) or chart.get("figure") is None:
            return False
    return any(
        isinstance(record, dict)
        and record.get("dataframe") is not None
        and int(record.get("row_count") or 0) > 0
        for record in sql_results
    )


def is_rate_limited_partial(entry: dict[str, Any]) -> bool:
    """Return True for a rate-limited analysis with no final answer yet."""
    if not isinstance(entry, dict) or entry.get("final_answer"):
        return False
    error = entry.get("error") if isinstance(entry.get("error"), dict) else {}
    return (
        str(error.get("code") or "").upper() == "RATE_LIMIT"
        or str(entry.get("termination_reason") or "") == "rate_limit"
    )


def is_recovery_eligible(
    entry: dict[str, Any],
    *,
    dataset_generation: int | None = None,
    now: float | None = None,
) -> bool:
    """Confirm an explicit recovery is allowed for this exact entry and dataset."""
    if not is_rate_limited_partial(entry):
        return False
    if dataset_generation is not None and entry.get("dataset_generation") != int(dataset_generation):
        return False
    if not has_sufficient_recovery_evidence(entry):
        return False
    if recovery_wait_seconds(entry, now=now) > 0:
        return False
    return True
