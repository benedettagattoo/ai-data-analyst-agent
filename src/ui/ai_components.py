"""Reusable presentation helpers for the Ask AI conversational interface."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
import streamlit as st

from src.ai import AgentConfig
from src.ui import ai_state as state
from src.ui.ai_service import friendly_error_message
from src.ui.ai_state import (
    ARTIFACT_EVICTION_MESSAGE,
    INSUFFICIENT_EVIDENCE_MESSAGE,
    RATE_LIMIT_PARTIAL_MESSAGE,
    consent_granted,
    consent_required,
    is_rate_limited_partial,
    set_consent,
)
from src.ui.components import classify_dtype, format_integer
from src.ui.pages.sql_workspace import build_numeric_column_config, prepare_result_for_display
from src.ui.theme import escape_text, icon

PRIVACY_NOTICE = (
    "Questions, dataset schema, selected statistics and limited SQL result previews may be "
    "transmitted to the configured external AI provider. The complete dataset is never sent "
    "automatically."
)
UPLOAD_CONSENT_LABEL = (
    "I consent to sending this uploaded dataset's schema, selected statistics and limited "
    "SQL result previews to the external AI provider."
)
MEMORY_NOTE = (
    "Each question is analyzed independently. Conversational follow-up memory is not yet implemented."
)

_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_JS_LINK_RE = re.compile(r"\]\(\s*(?:javascript|data|vbscript):[^)]*\)", re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r"^```[A-Za-z0-9_+#.-]*\s*$", re.MULTILINE)
# Streamlit's Markdown renderer supports remark-math/rehype-katex with $...$ and
# $$...$$ delimiters. Also accept common \(...\) and \[...\] delimiters, and
# leave fenced/inline code untouched.
_CODE_SEGMENT_RE = re.compile(
    r"(?P<fence>^[ \t]*(?:`{3,}|~{3,})[^\n]*(?:\n[\s\S]*?^[ \t]*(?:`{3,}|~{3,})[ \t]*$|$))"
    r"|(?P<inline>(?<!`)(`+)[^\n]*?(?<!`)\3(?!`))",
    re.MULTILINE,
)
_BRACKET_DISPLAY_MATH_RE = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)
_PAREN_MATH_RE = re.compile(r"\\\((.+?)\\\)", re.DOTALL)
_MATH_SPAN_RE = re.compile(
    r"(?P<display>\$\$(?:(?!\$\$).)*?\$\$)"
    r"|(?P<inline>(?<!\\)(?<!\$)\$(?![\s$])[^$\n]*?[^\s$]\$(?!\d))",
    re.DOTALL,
)
_UNBALANCED_MATH_DELIM_RE = re.compile(r"(?<!\\)\$\$?(?!\S)|(?<!\\)\$\$?(?=\s|$)|\\[()\[\]]")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?$")
_ID_COLUMN_RE = re.compile(r"(?:^|_)(?:id|code|key)$|(?:^|_)(?:id|code|key)_", re.IGNORECASE)
_DATE_HINT_RE = re.compile(r"date|time|day|month|year", re.IGNORECASE)
_MEASURE_PRIORITY = (
    "revenue",
    "sales",
    "amount",
    "total",
    "profit",
    "value",
    "price",
    "cost",
    "quantity",
    "score",
)
_GROUPING_PRIORITY = (
    "country",
    "region",
    "category",
    "segment",
    "status",
    "type",
    "channel",
    "group",
    "department",
    "state",
    "city",
)


# ---------------------------------------------------------------------------
# Safe rendering of untrusted model text
# ---------------------------------------------------------------------------


def _escape_html_outside_math(value: str) -> str:
    """Escape HTML in ordinary text while preserving native math delimiters."""
    value = _BRACKET_DISPLAY_MATH_RE.sub(lambda m: f"$$\n{m.group(1).strip()}\n$$", value)
    value = _PAREN_MATH_RE.sub(lambda m: f"${m.group(1).strip()}$", value)

    parts: list[str] = []
    cursor = 0
    for match in _MATH_SPAN_RE.finditer(value):
        # Unmatched delimiters in ordinary text become readable plain text.
        plain = _UNBALANCED_MATH_DELIM_RE.sub("", value[cursor:match.start()])
        parts.append(plain.replace("<", "&lt;").replace(">", "&gt;"))
        # KaTeX renders \lt and \gt safely without raw '<' or '>' characters.
        math_text = match.group(0).replace("<", r"\lt ").replace(">", r"\gt ")
        parts.append(math_text)
        cursor = match.end()
    plain = _UNBALANCED_MATH_DELIM_RE.sub("", value[cursor:])
    parts.append(plain.replace("<", "&lt;").replace(">", "&gt;"))
    return "".join(parts)


def sanitize_model_markdown(text: str) -> str:
    """Neutralize raw HTML, remote images and executable-looking code fences.

    Model output is untrusted text. It is rendered only as safe Markdown
    (``unsafe_allow_html=False``) with remote image syntax removed so external
    content is never loaded automatically. Native math delimiters are preserved
    (or normalized from common LaTeX delimiters); code blocks and inline code
    are kept intact so formulas inside them are never rewritten.
    """
    value = "" if text is None else str(text)

    def _sanitize_text(segment: str) -> str:
        cleaned = _MD_IMAGE_RE.sub(
            lambda m: f"[{m.group(1) or 'external image'} omitted]", segment
        )
        cleaned = _JS_LINK_RE.sub("](blocked:)", cleaned)
        cleaned = _escape_html_outside_math(cleaned)
        return _FENCE_OPEN_RE.sub("```", cleaned)

    parts: list[str] = []
    cursor = 0
    for match in _CODE_SEGMENT_RE.finditer(value):
        parts.append(_sanitize_text(value[cursor:match.start()]))
        # Fenced/inline code keeps its math delimiters untouched; only fence
        # language tags (which can inject attributes) and HTML brackets change.
        code = match.group(0).replace("<", "&lt;").replace(">", "&gt;")
        parts.append(_FENCE_OPEN_RE.sub("```", code))
        cursor = match.end()
    parts.append(_sanitize_text(value[cursor:]))
    return "".join(parts)


def _unique_warnings(warnings: list[str] | tuple[str, ...]) -> list[str]:
    """Deduplicate warnings while preserving order."""
    return list(dict.fromkeys(str(item) for item in warnings if str(item).strip()))


# ---------------------------------------------------------------------------
# Deterministic, schema-aware suggestion generation
# ---------------------------------------------------------------------------


def _dtype_map(dataframe: pd.DataFrame, metadata: dict[str, Any] | None) -> dict[str, str]:
    supplied = (metadata or {}).get("dtypes")
    if isinstance(supplied, dict) and supplied:
        return {str(column): str(dtype) for column, dtype in supplied.items()}
    return {str(column): str(dataframe[column].dtype) for column in dataframe.columns}


def _is_temporal_column(name: str, dtype: str, series: pd.Series) -> bool:
    """Detect a genuine datetime column or ISO/parseable date-like text column."""
    if classify_dtype(dtype) == "Datetime":
        return True
    if classify_dtype(dtype) != "Text":
        return False
    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return False
    if sample.map(lambda value: bool(_ISO_DATE_RE.match(value.strip()))).all():
        return True
    if _DATE_HINT_RE.search(name):
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        return bool(parsed.notna().mean() >= 0.8)
    return False


def _measure_rank(name: str) -> tuple[int, int, str]:
    lower = name.lower()
    for index, token in enumerate(_MEASURE_PRIORITY):
        if token in lower:
            return (0, index, name)
    return (1, len(_MEASURE_PRIORITY), name)


def _category_rank(name: str, unique: int) -> tuple[int, int, int, str]:
    lower = name.lower()
    for index, token in enumerate(_GROUPING_PRIORITY):
        if token in lower:
            return (0, index, unique, name)
    return (1, len(_GROUPING_PRIORITY), unique, name)


def _candidate_columns(
    dataframe: pd.DataFrame,
    dtypes: dict[str, str],
    statistics: dict[str, Any] | None,
) -> tuple[list[str], list[str], list[str], str | None]:
    """Return (numeric_measures, categories, text_columns, temporal_column)."""
    numeric: list[str] = []
    categories: list[tuple[int, int, int, str]] = []
    texts: list[str] = []
    temporal: list[str] = []
    stats = statistics if isinstance(statistics, dict) else {}

    for column in dataframe.columns:
        name = str(column)
        dtype = dtypes.get(name, str(dataframe[column].dtype))
        group = classify_dtype(dtype)
        if group == "Numeric" and not _ID_COLUMN_RE.search(name):
            numeric.append(name)
        elif group in ("Text", "Boolean"):
            texts.append(name)
            if _is_temporal_column(name, dtype, dataframe[column]):
                temporal.append(name)
                continue
            if _ID_COLUMN_RE.search(name):
                continue
            reported = stats.get(name)
            unique = None
            if isinstance(reported, dict) and isinstance(reported.get("unique"), int):
                unique = reported["unique"]
            if unique is None:
                try:
                    unique = int(dataframe[column].nunique(dropna=True))
                except (TypeError, ValueError):
                    continue
            if 2 <= unique <= 25:
                categories.append(_category_rank(name, unique))

    numeric.sort(key=_measure_rank)
    categories.sort()
    return (
        numeric,
        [item[3] for item in categories],
        texts,
        temporal[0] if temporal else None,
    )


def _trim_question(question: str, limit: int) -> str:
    return question if len(question) <= limit else question[: max(1, limit - 3)].rstrip() + "..."


def build_suggestions(
    dataframe: pd.DataFrame,
    *,
    metadata: dict[str, Any] | None = None,
    statistics: dict[str, Any] | None = None,
    config: AgentConfig | None = None,
) -> list[dict[str, str]]:
    """Build four compact, schema-compatible suggested questions deterministically."""
    limit = (config or AgentConfig()).max_question_characters
    dtypes = _dtype_map(dataframe, metadata)
    measures, categories, texts, temporal = _candidate_columns(dataframe, dtypes, statistics)
    measure = measures[0] if measures else None
    category = categories[0] if categories else None
    first_column = next((str(column) for column in dataframe.columns), None)

    if temporal and measure:
        trend_question = f"How has monthly {measure} changed over time?"
    elif temporal:
        trend_question = "How has the number of records changed over time?"
    elif measure:
        trend_question = f"How is {measure} distributed across the dataset?"
    elif first_column:
        trend_question = f"Which values appear most often in {first_column}?"
    else:
        trend_question = "How many records are in this dataset?"

    if category and measure:
        compare_question = f"Which {category} generated the highest {measure}? Create a bar chart."
    elif category:
        compare_question = f"Which {category} has the most records?"
    elif measure:
        compare_question = f"What are the summary statistics for {measure}?"
    elif first_column:
        compare_question = f"How many distinct values are in {first_column}?"
    else:
        compare_question = "Give me a row count and column summary for this dataset."

    cards = [
        {
            "id": "explore",
            "category": "Explore your data",
            "icon": "explore",
            "question": "Give me an overview of this dataset.",
        },
        {
            "id": "trends",
            "category": "Discover trends",
            "icon": "statistics",
            "question": trend_question,
        },
        {
            "id": "quality",
            "category": "Check data quality",
            "icon": "quality",
            "question": "Identify missing values and duplicate records.",
        },
        {
            "id": "compare",
            "category": "Compare performance",
            "icon": "database",
            "question": compare_question,
        },
    ]
    return [{**card, "question": _trim_question(card["question"], limit)} for card in cards]


# ---------------------------------------------------------------------------
# Header, privacy and suggestion UI
# ---------------------------------------------------------------------------


def render_dataset_identity() -> None:
    """Render active dataset identity in the dashboard's existing style."""
    metadata = st.session_state.get("metadata") or {}
    name = escape_text(st.session_state.get("dataset_name") or "Unknown dataset")
    source = escape_text(st.session_state.get("dataset_source") or "Unknown")
    rows = format_integer(int(metadata.get("rows", 0)))
    columns = format_integer(int(metadata.get("columns", 0)))
    st.markdown(
        '<div class="ada-identity">'
        f'<strong title="{name}">{name}</strong>'
        '<span class="ada-dot">•</span>'
        f'<span>Source: {source}</span>'
        '<span class="ada-dot">•</span>'
        f'<span>{rows} rows</span>'
        '<span class="ada-dot">•</span>'
        f'<span>{columns} columns</span>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_privacy_notice(*, nonce: int) -> bool:
    """Display the privacy notice and gather explicit consent for uploads."""
    st.info(PRIVACY_NOTICE, icon=":material/shield:")
    if not consent_required():
        return True
    granted = st.checkbox(
        UPLOAD_CONSENT_LABEL,
        key=f"ask_ai_consent_{nonce}",
        value=consent_granted(),
        on_change=lambda: set_consent(st.session_state[f"ask_ai_consent_{nonce}"]),
    )
    set_consent(granted)
    if not granted:
        st.caption("Enable explicit consent above to submit questions about this uploaded dataset.")
    return bool(granted)


def render_suggestion_cards(cards: list[dict[str, str]], *, nonce: int) -> None:
    """Render compact suggestion cards in a responsive two-column grid."""
    st.markdown("#### Suggested questions")
    for start in range(0, len(cards), 2):
        row = st.columns(2)
        for offset, card in enumerate(cards[start : start + 2]):
            with row[offset]:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="ada-suggestion-head">'
                        f'<span class="ada-suggestion-icon">{icon(card["icon"], size=16)}</span>'
                        f'<span class="ada-suggestion-category">{escape_text(card["category"])}</span>'
                        "</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"**{escape_text(card['question'])}**")
                    st.button(
                        "Review question",
                        key=f"ask_ai_suggest_{nonce}_{card['id']}",
                        width="stretch",
                    )


# ---------------------------------------------------------------------------
# Conversation presentation
# ---------------------------------------------------------------------------


def _render_entry_warnings(entry: dict[str, Any], *, shown: set[str]) -> None:
    """Display result warnings exactly once."""
    for warning in _unique_warnings(entry.get("warnings") or []):
        shown.add(warning)
        st.warning(warning)


_CHART_CONFIG_FIELDS: tuple[tuple[str, str], ...] = (
    ("chart_type", "Chart type"),
    ("source", "Data source"),
    ("source_id", "Source result ID"),
    ("x", "X column"),
    ("y", "Y column"),
    ("aggregation", "Aggregation"),
    ("sort", "Sorting"),
    ("value_format", "Numeric formatting"),
    ("plotted_row_count", "Plotted rows"),
)


def _render_chart_configuration(chart: dict[str, Any]) -> None:
    """Show the actual resolved chart metadata stored with the artifact."""
    config = chart.get("config")
    if not isinstance(config, dict):
        return
    with st.expander("View chart configuration", expanded=False):
        rows = []
        for key, label in _CHART_CONFIG_FIELDS:
            value = config.get(key)
            display = "None" if value is None else escape_text(str(value))
            rows.append({"Setting": label, "Value": display})
        st.dataframe(
            pd.DataFrame(rows, columns=["Setting", "Value"]),
            width="stretch",
            hide_index=True,
        )


def _render_charts(entry: dict[str, Any], *, nonce: int, shown: set[str]) -> None:
    """Render stored Plotly artifacts without regenerating or re-querying."""
    charts = entry.get("charts") or []
    chart_ids = {chart.get("chart_id") for chart in charts}
    missing = [
        ref for ref in (entry.get("chart_refs") or []) if ref not in chart_ids
    ]
    if missing and not entry.get("artifacts_evicted"):
        st.warning(
            f"{len(missing)} chart artifact(s) are no longer available in session history. "
            "The written answer is preserved."
        )
    for chart in charts:
        figure = chart.get("figure")
        if figure is None:
            st.warning("A stored chart artifact is unavailable.")
            continue
        for warning in _unique_warnings(chart.get("warnings") or []):
            if warning not in shown:
                shown.add(warning)
                st.warning(warning)
        st.plotly_chart(
            figure,
            width="stretch",
            key=f"ask_ai_{nonce}_{entry['run_id']}_chart_{chart['chart_id']}",
            config={"displaylogo": False, "responsive": True},
        )
        _render_chart_configuration(chart)


def _render_sql_statements(entry: dict[str, Any]) -> None:
    """Show every executed SQL statement associated with the run."""
    statements = entry.get("executed_sql") or []
    if not statements:
        return
    with st.expander("View generated SQL", expanded=False):
        for index, sql in enumerate(statements, start=1):
            if len(statements) > 1:
                st.markdown(f"**Statement {index}**")
            st.code(sql if isinstance(sql, str) and sql.strip() else "(empty query)", language="sql")


def _render_sql_results(entry: dict[str, Any], *, nonce: int, shown: set[str]) -> None:
    """Show stored result frames, counts, truncation notes and CSV downloads."""
    records = entry.get("sql_results") or []
    result_ids = {record.get("result_id") for record in records}
    missing = [
        ref for ref in (entry.get("sql_result_refs") or []) if ref not in result_ids
    ]
    if not records and not missing:
        return
    with st.expander("View query results", expanded=False):
        if not entry.get("artifacts_evicted"):
            for missing_ref in missing:
                st.warning(
                    f"Stored result {escape_text(missing_ref)} is no longer available in session history."
                )
        for record in records:
            result_id = str(record.get("result_id") or "result")
            st.markdown(f"**{escape_text(result_id)}**")
            st.caption(
                f"{format_integer(int(record.get('row_count') or 0))} rows • "
                f"{format_integer(int(record.get('column_count') or 0))} columns"
            )
            if record.get("truncated"):
                limit = record.get("limit_applied")
                limit_text = f" (row limit: {format_integer(int(limit))})" if limit is not None else ""
                warning = (
                    f"Query result {result_id} was truncated{limit_text}; "
                    "the analysis may not reflect all matching rows."
                )
                if warning not in shown:
                    shown.add(warning)
                    st.warning(warning)
            frame = record.get("dataframe")
            if frame is None:
                st.warning("The result DataFrame is unavailable.")
                continue
            display_frame = prepare_result_for_display(frame)
            st.dataframe(
                display_frame,
                column_config=build_numeric_column_config(display_frame) or None,
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "Download CSV",
                data=frame.to_csv(index=False).encode("utf-8"),
                file_name=f"ask_ai_{entry['run_id']}_{result_id}.csv",
                mime="text/csv",
                key=f"ask_ai_{nonce}_{entry['run_id']}_download_{result_id}",
            )


def _render_activity(entry: dict[str, Any]) -> None:
    """Display actual recorded operational steps only."""
    steps = entry.get("steps") or []
    if not steps:
        return
    with st.expander("View analysis steps", expanded=False):
        for step in steps:
            status = "✓" if step.get("success") else "✕"
            label = escape_text(step.get("label") or "Recorded step")
            duration = step.get("duration_seconds")
            duration_text = ""
            if isinstance(duration, (int, float)) and duration > 0:
                duration_text = f" · {float(duration):.2f}s"
            st.markdown(f"{status} {label}{duration_text}")


def _format_metric(value: Any) -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, float):
        return f"{value:.2f}s" if value >= 0 else "Unavailable"
    return str(value)


def _render_execution_details(entry: dict[str, Any]) -> None:
    """Display actual execution metrics; missing usage remains 'Unavailable'."""
    if not entry.get("metrics"):
        return
    metrics = entry["metrics"]
    rows = [
        ("Model name", metrics.get("model")),
        ("Execution time", metrics.get("execution_time_seconds")),
        ("LLM calls", metrics.get("llm_calls")),
        ("Tool calls", metrics.get("tool_calls")),
        ("SQL executions", metrics.get("sql_executions")),
        ("Charts generated", metrics.get("charts_generated")),
        ("Duplicate recoveries", metrics.get("duplicate_recoveries")),
        ("Prompt tokens", metrics.get("prompt_tokens")),
        ("Completion tokens", metrics.get("completion_tokens")),
        ("Total tokens", metrics.get("total_tokens")),
        ("Termination reason", metrics.get("termination_reason")),
    ]
    if metrics.get("recovery_llm_calls"):
        rows.extend(
            [
                ("Recovery LLM calls", metrics.get("recovery_llm_calls")),
                ("Cumulative LLM calls", metrics.get("cumulative_llm_calls")),
                ("Recovery prompt tokens", metrics.get("recovery_prompt_tokens")),
                ("Cumulative prompt tokens", metrics.get("cumulative_prompt_tokens")),
                ("Recovery completion tokens", metrics.get("recovery_completion_tokens")),
                ("Cumulative completion tokens", metrics.get("cumulative_completion_tokens")),
                ("Recovery total tokens", metrics.get("recovery_total_tokens")),
                ("Cumulative total tokens", metrics.get("cumulative_total_tokens")),
            ]
        )
    with st.expander("Execution details", expanded=False):
        st.dataframe(
            pd.DataFrame(
                [{"Metric": name, "Value": _format_metric(value)} for name, value in rows],
                columns=["Metric", "Value"],
            ),
            width="stretch",
            hide_index=True,
        )


def _render_recovery_controls(entry: dict[str, Any], *, nonce: int, granted: bool) -> None:
    """Explain a partial rate-limited analysis and offer one explicit recovery."""
    if not is_rate_limited_partial(entry):
        return
    sufficient = state.has_sufficient_recovery_evidence(entry)
    had_partials = bool(
        entry.get("sql_results")
        or entry.get("charts")
        or entry.get("sql_result_refs")
        or entry.get("chart_refs")
    )
    guidance = friendly_error_message(entry.get("error"), str(entry.get("termination_reason") or "rate_limit"))
    if sufficient or had_partials:
        st.error(RATE_LIMIT_PARTIAL_MESSAGE)
        if guidance:
            st.caption(guidance)
        st.caption(
            f"Completed analytical operations: {len(entry.get('sql_results') or [])} SQL result(s), "
            f"{len(entry.get('charts') or [])} chart(s). AI interpretation: unavailable."
        )
    else:
        st.error(guidance or RATE_LIMIT_PARTIAL_MESSAGE)
        return
    if entry.get("recovery_error_message"):
        st.warning(entry["recovery_error_message"])
    if not sufficient:
        st.warning(INSUFFICIENT_EVIDENCE_MESSAGE)
        return
    if entry.get("dataset_generation") != int(st.session_state.get("dataset_generation", 0)):
        return

    wait = state.recovery_wait_seconds(entry)
    in_flight = bool(
        st.session_state.get("ask_ai_in_flight") or st.session_state.get("ask_ai_recovery_in_flight")
    )
    disabled = not granted or wait > 0 or in_flight
    if wait > 0:
        st.caption(f"Provider asked to wait {wait:.0f} seconds before another interpretation request.")
    if not granted:
        st.caption("Enable explicit consent above to generate an interpretation of this uploaded dataset.")
    if st.button(
        "Generate interpretation",
        key=f"ask_ai_{nonce}_{entry['run_id']}_recover",
        disabled=disabled,
    ):
        state.queue_recovery(entry["run_id"])
        st.rerun()


def render_assistant_entry(entry: dict[str, Any], *, nonce: int) -> None:
    """Render one assistant answer with its safe artifacts and technical details."""
    with st.chat_message("assistant"):
        answer = entry.get("final_answer")
        if isinstance(answer, str) and answer.strip():
            st.markdown(sanitize_model_markdown(answer))

        if entry.get("interpretation_recovered"):
            st.caption("AI interpretation generated from preserved results after a provider rate limit.")
        elif is_rate_limited_partial(entry):
            _render_recovery_controls(entry, nonce=nonce, granted=consent_granted())
        elif not entry.get("success"):
            message = friendly_error_message(entry.get("error"), str(entry.get("termination_reason") or ""))
            st.error(message or "The analysis could not be completed. Please try again.")

        shown: set[str] = set()
        _render_entry_warnings(entry, shown=shown)
        if entry.get("artifacts_evicted"):
            st.warning(entry.get("artifact_eviction_reason") or ARTIFACT_EVICTION_MESSAGE)
        if not entry.get("success") and (entry.get("charts") or entry.get("sql_results")):
            st.warning("The analysis was incomplete. Partial query results or charts are shown below.")
        _render_charts(entry, nonce=nonce, shown=shown)
        _render_sql_statements(entry)
        _render_sql_results(entry, nonce=nonce, shown=shown)
        _render_activity(entry)
        _render_execution_details(entry)
