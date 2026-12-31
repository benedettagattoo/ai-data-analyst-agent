"""Ask AI conversational analytics page backed by the Phase 3 agent."""

from __future__ import annotations

import streamlit as st

from src.ai import AIConfigurationError
from src.ai.guardrails import GuardrailViolation, validate_question
from src.ui import ai_components as components
from src.ui import ai_service as service
from src.ui import ai_state as state
from src.ui.layout import render_page_header
from src.ui.state import has_dataset

CHAT_PLACEHOLDER = "Ask anything about your dataset..."
CONFIGURATION_MESSAGE = (
    "Ask AI is not configured. Set GROQ_API_KEY in your environment or local .env "
    "file to enable external AI analysis."
)


def _go_to_overview() -> None:
    st.session_state["current_page"] = "Overview"


def _execute_pending_submission() -> None:
    """Consume one explicit submission and run the agent exactly once."""
    pending = state.consume_pending_submission()
    if pending is None:
        return
    if st.session_state.get("ask_ai_in_flight"):
        st.warning("An analysis is already in progress. Wait for it to finish before submitting again.")
        return
    if not state.mark_submission_executed(pending["token"]):
        return

    question = pending["question"]
    try:
        validate_question(question, service.DEFAULT_AGENT_CONFIG)
    except GuardrailViolation as violation:
        st.warning(violation.message)
        return

    if not state.consent_granted():
        st.warning("Explicit consent is required before analyzing this uploaded dataset.")
        return

    st.session_state["ask_ai_in_flight"] = True
    try:
        with st.spinner("Analyzing your data..."):
            entry = service.run_agent_analysis(
                question,
                dataframe=st.session_state["dataset_df"],
                dataset_name=st.session_state.get("dataset_name"),
                dataset_generation=int(st.session_state.get("dataset_generation", 0)),
                metadata=st.session_state.get("metadata"),
                statistics=st.session_state.get("statistics"),
            )
    except AIConfigurationError:
        entry = service.build_error_entry(
            question=question,
            dataset_name=st.session_state.get("dataset_name"),
            dataset_generation=int(st.session_state.get("dataset_generation", 0)),
            message=CONFIGURATION_MESSAGE,
            code="CONFIGURATION",
        )
    except Exception:  # noqa: BLE001 - never expose raw provider exceptions or paths.
        entry = service.build_error_entry(
            question=question,
            dataset_name=st.session_state.get("dataset_name"),
            dataset_generation=int(st.session_state.get("dataset_generation", 0)),
            message="The analysis could not be completed. Please try again.",
            code="ANALYSIS_ERROR",
        )
    finally:
        st.session_state["ask_ai_in_flight"] = False

    state.append_history_entry(entry)


def _execute_pending_recovery() -> None:
    """Consume one explicit interpretation recovery without re-running the agent."""
    pending = state.consume_pending_recovery()
    if pending is None:
        return
    if st.session_state.get("ask_ai_in_flight") or st.session_state.get("ask_ai_recovery_in_flight"):
        st.warning("An analysis is already in progress. Wait for it to finish before retrying.")
        return
    if not state.mark_recovery_executed(pending["token"]):
        return
    if not state.consent_granted():
        st.warning("Explicit consent is required before analyzing this uploaded dataset.")
        return

    generation = int(st.session_state.get("dataset_generation", 0))
    history = state.get_history()
    index = next(
        (pos for pos, item in enumerate(history) if item.get("run_id") == pending["run_id"]),
        None,
    )
    if index is None or not state.is_recovery_eligible(history[index], dataset_generation=generation):
        return

    st.session_state["ask_ai_recovery_in_flight"] = True
    try:
        with st.spinner("Generating interpretation from preserved results..."):
            updated = service.recover_interpretation(
                history[index],
                dataset_generation=generation,
                consent_granted=True,
            )
    except Exception:  # noqa: BLE001 - never expose raw provider exceptions.
        updated = dict(history[index])
        updated["recovery_attempts"] = int(updated.get("recovery_attempts") or 0) + 1
        updated["recovery_error_message"] = "Interpretation recovery could not be completed. Your results are preserved."
        service._merge_recovery_metrics(updated, recovery_calls=updated["recovery_attempts"], usage=None)
    finally:
        st.session_state["ask_ai_recovery_in_flight"] = False
    history[index] = updated
    st.session_state["ask_ai_history"] = history


def _render_empty_state(cards: list[dict[str, str]], *, nonce: int, granted: bool) -> None:
    """Render schema-aware suggestion cards and an editable review form."""
    components.render_suggestion_cards(cards, nonce=nonce)

    draft = st.session_state.get("ask_ai_draft")
    if not isinstance(draft, str) or not draft.strip():
        return

    draft_key = f"ask_ai_draft_input_{nonce}"
    with st.container(border=True):
        st.markdown("#### Review question")
        st.caption("Edit the suggested question before submitting it.")
        edited = st.text_area(
            "Question",
            value=draft,
            key=draft_key,
            height=90,
            label_visibility="collapsed",
        )
        send_col, cancel_col = st.columns([1, 1])
        with send_col:
            send = st.button(
                "Send question",
                type="primary",
                width="stretch",
                disabled=not granted,
            )
        with cancel_col:
            cancel = st.button("Cancel", width="stretch")

    if send:
        state.queue_submission(str(edited or ""))
        state.clear_draft()
        st.session_state.pop(draft_key, None)
        st.rerun()
    if cancel:
        state.clear_draft()
        st.session_state.pop(draft_key, None)
        st.rerun()


def _handle_suggestion_clicks(cards: list[dict[str, str]], *, nonce: int) -> None:
    """Populate the review draft when a suggestion card is chosen."""
    for card in cards:
        key = f"ask_ai_suggest_{nonce}_{card['id']}"
        if st.session_state.get(key):
            st.session_state.pop(key, None)
            state.set_draft(card["question"], card["id"])
            st.rerun()


def _render_conversation(*, nonce: int) -> None:
    """Render visible conversation history in chronological order."""
    for entry in state.get_history():
        with st.chat_message("user"):
            st.write(str(entry.get("question") or ""))
        components.render_assistant_entry(entry, nonce=nonce)


def render() -> None:
    """Render the Ask AI page."""
    render_page_header(
        "Ask AI",
        "Turn your questions into insights, queries and interactive charts.",
    )
    state.sync_ask_ai_state()
    state.initialize_ask_ai_state()
    nonce = int(st.session_state.get("ask_ai_widget_nonce", 0))

    if not has_dataset():
        with st.container(border=True):
            st.markdown("### No dataset loaded")
            st.write("Load a dataset from the Overview page to start asking questions about your data.")
            if st.button("Go to Overview", type="primary", on_click=_go_to_overview):
                st.rerun()
        return

    granted = state.consent_granted()
    chat_value = st.chat_input(
        CHAT_PLACEHOLDER,
        key=f"ask_ai_chat_input_{nonce}",
        disabled=not granted,
    )
    if chat_value is not None:
        state.queue_submission(chat_value)
    _execute_pending_submission()
    _execute_pending_recovery()

    components.render_dataset_identity()
    granted = components.render_privacy_notice(nonce=nonce)
    st.caption(components.MEMORY_NOTE)

    history = state.get_history()
    if not history:
        cards = components.build_suggestions(
            st.session_state["dataset_df"],
            metadata=st.session_state.get("metadata"),
            statistics=st.session_state.get("statistics"),
            config=service.DEFAULT_AGENT_CONFIG,
        )
        _handle_suggestion_clicks(cards, nonce=nonce)
        _render_empty_state(cards, nonce=nonce, granted=granted)
    else:
        _render_conversation(nonce=nonce)

    notice = st.session_state.get("ask_ai_notice")
    if notice:
        st.caption(notice)
        st.session_state["ask_ai_notice"] = None

    if history and st.button("Clear Chat", key=f"ask_ai_clear_{nonce}"):
        state.clear_chat()
        st.rerun()
