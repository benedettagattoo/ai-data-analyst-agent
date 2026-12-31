"""Deterministic, bounded and observable multi-step tool-calling agent.

``DataAnalystAgent`` connects a provider-independent ``LLMClient`` with the
allowlist ``ToolRegistry`` and a trusted ``AnalysisContext``. It is synchronous,
keeps no conversation memory between runs, never reads ``.env`` or imports
Streamlit, and enforces all limits from application-controlled ``AgentConfig``.

Synchronous calls (the provider completion and the worker-isolated SQL engine)
cannot always be interrupted mid-call: provider timeouts are passed to the
client and bounded by the remaining run deadline, while SQL execution uses the
registry's trusted engine timeout. The agent checks the monotonic deadline
before every dispatch and stops cleanly at the next boundary.

One identical, previously successful read-only tool request may be recovered
per run by reusing its still-valid structured result with the new tool-call ID,
without executing the underlying tool or counting a new SQL execution.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from typing import Any

from .agent_schemas import (
    TERMINATION_REASONS,
    AgentConfig,
    AgentError,
    AgentResult,
    AgentStep,
    TerminationReason,
    TokenUsageSummary,
)
from .client import LLMClient
from .context_optimization import ONE_SHOT_INSPECTION_TOOLS, compact_tool_message, select_tools
from .context import AnalysisContext, SQL_RESULT_SOURCE
from .guardrails import (
    CHART_TOOL_NAME,
    MAX_DUPLICATE_RECOVERIES,
    SQL_TOOL_NAME,
    GuardrailViolation,
    RunBudget,
    canonical_tool_signature,
    client_error_details,
    context_identity,
    map_client_error,
    validate_conversation_size,
    validate_llm_response,
    validate_question,
    validate_response_usage,
    validate_context,
)
from .prompts import SYSTEM_PROMPT, activity_label
from .schemas import ChatMessage, LLMRequest, LLMResponse, TokenUsage, ToolCall, ToolDefinition
from .tool_schemas import ToolResult, compact_json, sanitize_text
from .tools.registry import ToolRegistry

_REUSE_NUDGE = (
    "An identical tool request was already executed; its existing result was reused in the "
    "tool response above. Inspect that result carefully and answer directly when the available "
    "evidence is sufficient. Call a different tool only if a necessary operation remains."
)
_FINALIZE_NUDGE = (
    "Duplicate recovery limit reached. Use the available tool results to answer the user's "
    "question directly now, without calling any tools."
)


class _RunStop(Exception):
    """Internal signal carrying the finalized ``AgentResult``."""

    def __init__(self, result: AgentResult) -> None:
        super().__init__("Agent run finalized.")
        self.result = result


class DataAnalystAgent:
    """Provider-independent orchestration of bounded analytical tool calling."""

    def __init__(
        self,
        client: LLMClient,
        registry: ToolRegistry,
        config: AgentConfig | None = None,
    ) -> None:
        if not isinstance(client, LLMClient):
            raise TypeError("client must implement the LLMClient protocol.")
        if not isinstance(registry, ToolRegistry):
            raise TypeError("registry must be a ToolRegistry.")
        if config is None:
            config = AgentConfig()
        elif not isinstance(config, AgentConfig):
            raise TypeError("config must be an AgentConfig.")
        self.client = client
        self.registry = registry
        self.config = config

    @property
    def definitions(self) -> tuple[ToolDefinition, ...]:
        """Tool definitions supplied to the model on every completion request."""
        return self.registry.definitions()

    def run(self, question: str, context: AnalysisContext) -> AgentResult:
        """Run one bounded, run-local analysis and return a structured result."""
        try:
            return self._run(question, context)
        except _RunStop as stop:
            return stop.result

    def _run(self, question: str, context: AnalysisContext) -> AgentResult:
        """Execute the bounded loop; signal termination through ``_RunStop``."""
        started = time.monotonic()
        budget = RunBudget(config=self.config, deadline=started + self.config.overall_timeout_seconds)
        steps: list[AgentStep] = []
        warnings: list[str] = []
        usages: list[TokenUsage | None] = []
        collected_sql_refs: list[str] = []
        collected_chart_refs: list[str] = []
        executed_sql: list[str] = []
        messages: list[ChatMessage] = []
        # Strictly run-local: never shared across runs, datasets or sessions.
        # Store the exact budget-enforced model-facing payload alongside the
        # original result so reuse preserves all truncation warnings/omissions.
        successful_cache: dict[str, tuple[str, ToolResult, dict[str, Any]]] = {}
        completed_inspection_tools: set[str] = set()
        dataset_metadata_sent = False
        finalization_used = False

        def add_step(
            step_type: str,
            *,
            label: str | None = None,
            success: bool = True,
            duration: float = 0.0,
            tool_name: str | None = None,
            error_code: str | None = None,
            usage: TokenUsage | None = None,
            artifact_refs: dict[str, str] | None = None,
            warnings: Sequence[str] = (),
            detail: str | None = None,
            data: dict[str, Any] | None = None,
            recovery_info: dict[str, Any] | None = None,
        ) -> None:
            steps.append(
                AgentStep(
                    step_number=len(steps) + 1,
                    step_type=step_type,  # type: ignore[arg-type]
                    label=label
                    or activity_label(
                        step_type,
                        tool_name=tool_name,
                        success=success,
                        data=data,
                        detail=detail,
                    ),
                    success=success,
                    duration_seconds=duration,
                    tool_name=tool_name,
                    error_code=error_code,
                    usage=usage,
                    artifact_refs=dict(artifact_refs or {}),
                    warnings=tuple(sanitize_text(item, max_length=400) for item in warnings[:24]),
                    recovery_info=dict(recovery_info or {}),
                )
            )

        def add_warning(text: str | None) -> None:
            if text:
                cleaned = sanitize_text(text, max_length=400)
                if cleaned and cleaned not in warnings and len(warnings) < 24:
                    warnings.append(cleaned)

        def finalize(
            reason: TerminationReason,
            *,
            answer: str | None = None,
            error: AgentError | None = None,
        ) -> None:
            if reason not in TERMINATION_REASONS:
                raise ValueError(f"Unsupported termination reason: {reason!r}")

            # A SQL-derived chart legitimately references its source result_id,
            # so the same valid result can be collected twice during one run.
            # Deduplicate before comparing collected and still-valid references
            # to avoid reporting valid reuse as a stale artifact.
            unique_sql_refs = list(dict.fromkeys(collected_sql_refs))
            unique_chart_refs = list(dict.fromkeys(collected_chart_refs))
            valid_sql_refs = [ref for ref in unique_sql_refs if ref in context.sql_results]
            valid_chart_refs = [
                ref for ref in unique_chart_refs if context.get_chart_artifact(ref) is not None
            ]

            dropped = (len(unique_sql_refs) - len(valid_sql_refs)) + (
                len(unique_chart_refs) - len(valid_chart_refs)
            )
            if dropped > 0:
                add_warning(
                    f"Omitted {dropped} stale artifact reference(s) invalidated during this run."
                )
            if reason != "completed":
                add_warning(
                    f"The analysis stopped ({reason}) without producing a final answer."
                )

            clean_steps: list[AgentStep] = []
            for step in steps:
                refs = {
                    key: value
                    for key, value in step.artifact_refs.items()
                    if (key == "result_id" and value in valid_sql_refs)
                    or (key == "chart_id" and value in valid_chart_refs)
                }
                clean_steps.append(
                    AgentStep(
                        step_number=step.step_number,
                        step_type=step.step_type,
                        label=step.label,
                        success=step.success,
                        duration_seconds=step.duration_seconds,
                        tool_name=step.tool_name,
                        error_code=step.error_code,
                        usage=step.usage,
                        artifact_refs=refs,
                        warnings=step.warnings,
                        recovery_info=step.recovery_info,
                    )
                )

            raise _RunStop(
                AgentResult(
                    success=reason == "completed" and answer is not None and error is None,
                    final_answer=answer,
                    termination_reason=reason,
                    error=error,
                    steps=tuple(clean_steps),
                    executed_sql=tuple(executed_sql),
                    sql_result_refs=tuple(valid_sql_refs),
                    chart_refs=tuple(valid_chart_refs),
                    warnings=tuple(warnings),
                    llm_call_count=budget.llm_calls,
                    tool_call_count=budget.tool_calls,
                    sql_call_count=budget.sql_calls,
                    chart_call_count=budget.chart_calls,
                    duplicate_recoveries=budget.duplicate_recoveries,
                    token_usage=TokenUsageSummary.from_usages(usages),
                    duration_seconds=max(0.0, time.monotonic() - started),
                )
            )

        def violation_error(violation: GuardrailViolation) -> AgentError:
            return AgentError(violation.code, violation.message)

        def request_model(
            tools: tuple[ToolDefinition, ...],
        ) -> tuple[LLMResponse, tuple[ToolCall, ...]]:
            try:
                provider_timeout = budget.reserve_llm_call(time.monotonic())
                validate_conversation_size(messages, self.config)
            except GuardrailViolation as violation:
                add_warning(violation.warning)
                add_step(
                    "guardrail",
                    success=False,
                    error_code=violation.code,
                    detail="Applied execution limit",
                )
                finalize(violation.reason, error=violation_error(violation))

            request = LLMRequest(
                messages=tuple(messages),
                tools=tools,
                max_completion_tokens=self.config.max_completion_tokens_per_call,
                timeout_seconds=provider_timeout,
            )
            call_started = time.monotonic()
            try:
                response = self.client.complete(request)
            except Exception as exc:
                reason, code, safe_message = map_client_error(exc)
                add_step(
                    "llm_call",
                    success=False,
                    duration=time.monotonic() - call_started,
                    error_code=code,
                )
                add_step(
                    "guardrail",
                    success=False,
                    error_code=code,
                    detail="Provider request failed",
                )
                finalize(reason, error=AgentError(code, safe_message, client_error_details(exc)))

            call_duration = max(0.0, time.monotonic() - call_started)
            usage: TokenUsage | None = None
            if isinstance(response, LLMResponse):
                reported = validate_response_usage(response)
                if any(value is not None for value in reported):
                    usage = TokenUsage(*reported)
                    usages.append(usage)

            try:
                tool_calls = validate_llm_response(response, self.config)
            except GuardrailViolation as violation:
                add_step(
                    "llm_call",
                    success=False,
                    duration=call_duration,
                    error_code=violation.code,
                    usage=usage,
                )
                add_step(
                    "guardrail",
                    success=False,
                    error_code=violation.code,
                    detail="Validated model response",
                )
                finalize(violation.reason, error=violation_error(violation))

            add_step("llm_call", duration=call_duration, usage=usage)

            if time.monotonic() >= budget.deadline:
                add_warning("Overall time limit reached after the model response.")
                add_step(
                    "guardrail",
                    success=False,
                    error_code="RUN_TIMEOUT",
                    detail="Checked execution deadline",
                )
                finalize(
                    "timeout",
                    error=AgentError("RUN_TIMEOUT", "The analysis exceeded its overall time limit."),
                )
            return response, tool_calls

        def cache_successful_result(signature: str, tool_result: ToolResult) -> None:
            """Cache only still-valid, successful results for run-local recovery."""
            if not tool_result.success:
                return
            refs = tool_result.artifact_refs
            if tool_result.tool_name == SQL_TOOL_NAME:
                result_id = refs.get("result_id")
                if not result_id or result_id not in context.sql_results:
                    return
            if tool_result.tool_name == CHART_TOOL_NAME:
                chart_id = refs.get("chart_id")
                if not chart_id or context.get_chart_artifact(chart_id) is None:
                    return
            serialized = json.loads(tool_result.to_json())
            if not isinstance(serialized, dict):
                return
            successful_cache[signature] = (context_identity(context), tool_result, serialized)

        def cached_result_valid(cached_identity: str, tool_result: ToolResult) -> bool:
            if cached_identity != context_identity(context):
                return False
            refs = tool_result.artifact_refs
            result_id = refs.get("result_id")
            if result_id and result_id not in context.sql_results:
                return False
            chart_id = refs.get("chart_id")
            if chart_id and context.get_chart_artifact(chart_id) is None:
                return False
            if (
                tool_result.tool_name == CHART_TOOL_NAME
                and tool_result.data.get("source") == SQL_RESULT_SOURCE
                and tool_result.data.get("source_id") not in context.sql_results
            ):
                return False
            return True

        def recover_duplicate(call: ToolCall, signature: str) -> ToolResult | None:
            """Reuse a cached successful result once, without executing the tool."""
            if signature not in budget.seen_signatures or not budget.can_recover_duplicate():
                return None
            entry = successful_cache.get(signature)
            if entry is None:
                return None
            cached_identity, cached, cached_payload = entry
            if not cached_result_valid(cached_identity, cached):
                return None

            budget.check_deadline(time.monotonic())
            budget.duplicate_recoveries += 1
            budget.record_tool_outcome(True)

            cached_data = cached_payload.get("data")
            cached_warnings = cached_payload.get("warnings")
            cached_omitted = cached_payload.get("omitted")
            data = dict(cached_data) if isinstance(cached_data, dict) else dict(cached.data)
            prior_warnings = (
                tuple(str(item) for item in cached_warnings)
                if isinstance(cached_warnings, list)
                else cached.warnings
            )
            prior_omitted = (
                tuple(str(item) for item in cached_omitted)
                if isinstance(cached_omitted, list)
                else cached.omitted
            )
            truncated = bool(cached_payload.get("truncated") or cached.truncated)
            original_result_id = cached.artifact_refs.get("result_id")
            incomplete = bool(
                truncated
                or data.get("truncated")
                or data.get("preview_truncated")
                or data.get("engine_truncated")
                or data.get("result_complete") is False
                or data.get("completeness_status") not in (None, "complete")
            )
            suffix = f" ({original_result_id})" if original_result_id else ""
            incomplete_note = "Incomplete/truncated preview, not a complete result. " if incomplete else ""
            note = (
                f"Reused existing successful {call.name} result{suffix} (no new execution). "
                f"{incomplete_note}Answer from available evidence; call another tool only if necessary."
            )
            notice = {
                "reused": True,
                "original_result_id": original_result_id,
                "original_tool_call_id": cached.tool_call_id,
                "new_tool_call_id": call.id,
                "incomplete": incomplete,
                "message": note,
            }
            result_warnings = (sanitize_text(note, max_length=400), *prior_warnings)

            def build(payload_data: dict[str, Any]) -> ToolResult:
                return ToolResult(
                    tool_call_id=call.id,
                    tool_name=cached.tool_name or call.name,
                    success=True,
                    data=payload_data,
                    warnings=result_warnings,
                    duration=0.0,
                    truncated=truncated,
                    omitted=prior_omitted,
                    artifact_refs=dict(cached.artifact_refs),
                    output_budget_bytes=self.registry.output_budget_bytes,
                )

            recovered = build({**data, "reuse_notice": notice})
            if recovered.serialized_size() > self.registry.output_budget_bytes:
                recovered = build(data)
            add_step(
                "duplicate_recovery",
                success=True,
                tool_name=call.name,
                artifact_refs=dict(cached.artifact_refs),
                warnings=result_warnings,
                recovery_info={
                    "reused": True,
                    "original_result_id": original_result_id,
                    "original_tool_call_id": cached.tool_call_id,
                    "new_tool_call_id": call.id,
                    "incomplete": incomplete,
                },
            )
            return recovered

        def finalize_without_tools(rejected_calls: Sequence[ToolCall]) -> None:
            """One bounded tool-free finalization after an exhausted duplicate recovery."""
            nonlocal finalization_used
            finalization_used = True
            for call in rejected_calls:
                messages.append(
                    ChatMessage(
                        role="tool",
                        content=compact_json(
                            {
                                "tool_call_id": call.id,
                                "tool_name": call.name,
                                "success": False,
                                "error": {
                                    "code": "DUPLICATE_RECOVERY_LIMIT",
                                    "message": (
                                        "No new tool execution: this identical request was "
                                        "already recovered once. Answer from available results."
                                    ),
                                },
                            }
                        ),
                        tool_call_id=call.id,
                    )
                )
            messages.append(ChatMessage(role="user", content=_FINALIZE_NUDGE))
            response, calls = request_model(tools=())
            if calls:
                finalize(
                    "repeated_tool_call",
                    error=AgentError(
                        "REPEATED_TOOL_CALL",
                        "The model repeated identical tool requests and did not return a final answer.",
                    ),
                )
            add_step("final_answer", label="Prepared final answer")
            finalize("completed", answer=response.content)

        try:
            validate_context(context)
            clean_question = validate_question(question, self.config)
        except GuardrailViolation as violation:
            add_step(
                "guardrail",
                success=False,
                error_code=violation.code,
                detail="Rejected invalid analysis request",
            )
            finalize(violation.reason, error=violation_error(violation))

        messages.append(ChatMessage(role="system", content=SYSTEM_PROMPT))
        messages.append(ChatMessage(role="user", content=clean_question))

        while True:
            response, tool_calls = request_model(
                tools=select_tools(self.definitions, completed_tools=completed_inspection_tools)
            )

            if tool_calls:
                # Preserve exact provider tool call IDs, names and arguments.
                messages.append(
                    ChatMessage(
                        role="assistant",
                        content=response.content,
                        tool_calls=tool_calls,
                    )
                )
                try:
                    budget.check_tool_batch(tool_calls, time.monotonic())
                    validate_conversation_size(messages, self.config)
                except GuardrailViolation as violation:
                    add_warning(violation.warning)
                    add_step(
                        "guardrail",
                        success=False,
                        error_code=violation.code,
                        detail="Checked tool batch limits",
                    )
                    finalize(violation.reason, error=violation_error(violation))

                recovered_any = False
                for index, call in enumerate(tool_calls):
                    signature = canonical_tool_signature(call, context, self.registry)
                    try:
                        recovered = recover_duplicate(call, signature)
                        if recovered is None:
                            budget.reserve_tool_call(call, signature, time.monotonic())
                    except GuardrailViolation as violation:
                        add_warning(violation.warning)
                        add_step(
                            "guardrail",
                            success=False,
                            error_code=violation.code,
                            tool_name=call.name,
                            detail="Checked tool request guardrails",
                        )
                        if (
                            violation.code == "REPEATED_TOOL_CALL"
                            and budget.duplicate_recoveries >= MAX_DUPLICATE_RECOVERIES
                            and not finalization_used
                        ):
                            add_warning("Duplicate recovery limit reached; requested a tool-free final answer.")
                            finalize_without_tools(tool_calls[index:])
                        finalize(violation.reason, error=violation_error(violation))

                    if recovered is not None:
                        tool_result = recovered
                        recovered_any = True
                    else:
                        tool_result = self._execute_tool(call, context)
                        cache_successful_result(signature, tool_result)

                    include_dataset_metadata = False
                    if call.name == SQL_TOOL_NAME and tool_result.success and (
                        not dataset_metadata_sent or "reuse_notice" in tool_result.data
                    ):
                        include_dataset_metadata = True
                        dataset_metadata_sent = True
                    messages.append(
                        ChatMessage(
                            role="tool",
                            content=compact_tool_message(
                                tool_result.to_dict(),
                                include_dataset_metadata=include_dataset_metadata,
                            ),
                            tool_call_id=call.id,
                        )
                    )
                    if tool_result.success and call.name in ONE_SHOT_INSPECTION_TOOLS:
                        completed_inspection_tools.add(call.name)
                    if recovered is None:
                        refs = {
                            key: value
                            for key, value in tool_result.artifact_refs.items()
                            if key in ("result_id", "chart_id")
                            and isinstance(value, str)
                            and value
                        }
                        data = tool_result.data if isinstance(tool_result.data, dict) else {}
                        add_step(
                            "tool_call",
                            success=tool_result.success,
                            duration=tool_result.duration,
                            tool_name=tool_result.tool_name,
                            error_code=(
                                tool_result.error.get("code")
                                if isinstance(tool_result.error, dict)
                                else None
                            ),
                            artifact_refs=refs,
                            warnings=tool_result.warnings,
                            data=data,
                        )
                        if tool_result.success:
                            if call.name == SQL_TOOL_NAME:
                                sql_text = data.get("executed_sql")
                                if isinstance(sql_text, str) and sql_text:
                                    executed_sql.append(sql_text)
                                result_id = refs.get("result_id")
                                if result_id:
                                    collected_sql_refs.append(result_id)
                            elif call.name == CHART_TOOL_NAME:
                                chart_id = refs.get("chart_id")
                                if chart_id:
                                    collected_chart_refs.append(chart_id)
                                result_id = refs.get("result_id")
                                if result_id:
                                    collected_sql_refs.append(result_id)

                        try:
                            validate_conversation_size(messages, self.config)
                            budget.record_tool_outcome(tool_result.success)
                        except GuardrailViolation as violation:
                            add_warning(violation.warning)
                            add_step(
                                "guardrail",
                                success=False,
                                error_code=violation.code,
                                detail="Checked post-tool limits",
                            )
                            finalize(violation.reason, error=violation_error(violation))
                    else:
                        try:
                            validate_conversation_size(messages, self.config)
                        except GuardrailViolation as violation:
                            add_warning(violation.warning)
                            add_step(
                                "guardrail",
                                success=False,
                                error_code=violation.code,
                                detail="Checked post-tool limits",
                            )
                            finalize(violation.reason, error=violation_error(violation))

                if recovered_any:
                    messages.append(ChatMessage(role="user", content=_REUSE_NUDGE))
                    try:
                        validate_conversation_size(messages, self.config)
                    except GuardrailViolation as violation:
                        add_warning(violation.warning)
                        add_step(
                            "guardrail",
                            success=False,
                            error_code=violation.code,
                            detail="Checked post-recovery conversation size",
                        )
                        finalize(violation.reason, error=violation_error(violation))
                continue

            add_step("final_answer", label="Prepared final answer")
            finalize("completed", answer=response.content)

    def _execute_tool(self, call: ToolCall, context: AnalysisContext) -> ToolResult:
        """Dispatch exclusively through the allowlist registry with controlled errors."""
        try:
            return self.registry.execute(call, context)
        except Exception:  # noqa: BLE001 - custom registries must never leak tracebacks
            call_id = sanitize_text(call.id, max_length=256) if isinstance(call.id, str) else ""
            return ToolResult(
                tool_call_id=call_id,
                tool_name=sanitize_text(call.name, max_length=128) if isinstance(call.name, str) else "",
                success=False,
                error={"code": "INTERNAL_ERROR", "message": "Tool execution failed."},
            )
