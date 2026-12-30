"""Regression tests for explicit SQL result completeness and factual grounding.

Real Groq output reproduced all five benchmark country totals but fabricated
'other approximately 15 countries' and called a complete result a top-five
subset. These tests pin down the model-facing SQL completeness metadata and
grounding rules using the real SQL engine with an offline scripted LLM.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.ai import (
    AnalysisContext,
    DataAnalystAgent,
    ToolCall,
    build_default_registry,
)
from src.ai.agent_schemas import AgentConfig
from src.ai.groq_client import _build_messages
from src.ai.prompts import SYSTEM_PROMPT
from src.ai.tool_schemas import TRUNCATION_WARNING, ToolResult
from src.data_loader import get_dataset_metadata, get_descriptive_statistics, load_csv
from src.ui.sample_data import SAMPLE_DATASET_PATH
from tests.fake_llm_client import FakeLLMClient, text_response, tool_call, tool_response

pytestmark = pytest.mark.usefixtures("isolated_ai_env")

BENCHMARK_SQL = (
    "SELECT country, SUM(revenue) AS total_revenue "
    "FROM dataset GROUP BY country ORDER BY total_revenue DESC"
)
EXPECTED_TOTALS = [
    ("Spain", 330436.69),
    ("Germany", 329473.99),
    ("France", 307680.02),
    ("Italy", 305690.11),
    ("Netherlands", 286901.48),
]
EXPECTED_COUNTRIES = {country for country, _ in EXPECTED_TOTALS}
QUESTION = (
    "Which country generated the highest total revenue? Calculate total revenue for each "
    "country, rank them in descending order and explain the results."
)


@pytest.fixture
def ecommerce_context() -> AnalysisContext:
    df = load_csv(SAMPLE_DATASET_PATH)
    return AnalysisContext(
        df,
        dataset_id="ecommerce_sales_sample",
        dataset_metadata=get_dataset_metadata(df, source_name="ecommerce_sales_sample.csv"),
        descriptive_statistics=get_descriptive_statistics(df),
    )


def run_sql(
    context: AnalysisContext,
    sql: str,
    *,
    output_budget_bytes: int = 8192,
    sql_max_rows: int = 100,
    sql_preview_rows: int = 20,
    call_id: str = "call-sql",
) -> dict[str, Any]:
    registry = build_default_registry(
        output_budget_bytes=output_budget_bytes,
        sql_max_rows=sql_max_rows,
        sql_preview_rows=sql_preview_rows,
    )
    result = registry.execute(
        ToolCall(id=call_id, name="execute_sql", arguments=json.dumps({"sql": sql})),
        context,
    )
    assert result.success is True
    payload = json.loads(result.to_json())
    assert_completeness_consistent(payload)
    return payload


def assert_completeness_consistent(payload: dict[str, Any]) -> None:
    """No combination of limits may claim completeness while rows are omitted."""
    data = payload["data"]
    status = data.get("completeness_status")
    complete = data.get("result_complete")
    unseen = data.get("unseen_result_rows")
    if status is None:
        # Last-resort minimal payload below ~450 bytes: no completeness keys
        # survive, but the payload must still explicitly reject completeness.
        assert payload["truncated"] is True
        assert complete is False
        assert payload["error"]["code"] == "OUTPUT_BUDGET_EXCEEDED"
        assert TRUNCATION_WARNING in payload["warnings"]
        return
    assert status in {"complete", "preview_truncated", "engine_truncated", "serialization_truncated"}
    assert isinstance(complete, bool)
    assert "unseen_result_rows" in data
    returned = data.get("returned_row_count")
    preview = data.get("preview_rows")
    shown = len(preview) if isinstance(preview, list) else 0
    statement = data.get("completeness_statement")

    if payload["truncated"] or status == "serialization_truncated":
        assert status == "serialization_truncated"
        assert complete is False
        assert unseen is None
    elif data["engine_truncated"]:
        assert status == "engine_truncated"
        assert complete is False
        assert unseen is None
    elif status == "preview_truncated" or (returned is not None and shown < returned):
        assert status == "preview_truncated"
        assert complete is False
        assert unseen == returned - shown
    else:
        assert status == "complete"
        assert complete is True
        assert unseen == 0
        assert shown == returned

    if isinstance(statement, str):
        assert ("Complete query result" in statement) is bool(complete)
        if unseen is None:
            assert "unknown" in statement.lower()


def test_complete_five_row_result_with_preview_limit_20(
    ecommerce_context: AnalysisContext,
) -> None:
    payload = run_sql(ecommerce_context, BENCHMARK_SQL)
    data = payload["data"]

    assert data["returned_row_count"] == 5
    assert data["preview_row_count"] == 5
    assert data["preview_limit"] == 20
    assert data["engine_truncated"] is False
    assert data["preview_truncated"] is False
    assert data["result_complete"] is True
    assert data["unseen_result_rows"] == 0
    assert data["completeness_status"] == "complete"
    assert data["completeness_statement"] == (
        "Complete query result. All 5 returned rows are shown. No additional result rows exist."
    )
    assert data["omitted_information"] == []
    assert data["dataset_rows"] == 5000
    assert data["dataset_quality"] == {
        "duplicate_rows": 25,
        "duplicates_removed": False,
        "duplicate_impact_on_query": "unknown",
    }
    assert payload["warnings"] == []
    assert payload["truncated"] is False
    assert [(row["country"], round(row["total_revenue"], 2)) for row in data["preview_rows"]] == (
        EXPECTED_TOTALS
    )


def test_complete_result_exactly_equal_to_preview_limit(
    ecommerce_context: AnalysisContext,
) -> None:
    payload = run_sql(ecommerce_context, BENCHMARK_SQL, sql_preview_rows=5)
    data = payload["data"]
    assert data["preview_limit"] == 5
    assert data["returned_row_count"] == 5
    assert data["preview_row_count"] == 5
    assert data["preview_truncated"] is False
    assert data["result_complete"] is True
    assert data["unseen_result_rows"] == 0
    assert data["completeness_status"] == "complete"
    assert "All 5 returned rows are shown" in data["completeness_statement"]


def test_preview_truncation_reports_known_unseen_count(
    ecommerce_context: AnalysisContext,
) -> None:
    payload = run_sql(ecommerce_context, BENCHMARK_SQL, sql_preview_rows=2)
    data = payload["data"]
    assert data["engine_truncated"] is False
    assert data["preview_truncated"] is True
    assert data["returned_row_count"] == 5
    assert data["preview_row_count"] == 2
    assert data["result_complete"] is False
    assert data["unseen_result_rows"] == 3
    assert data["completeness_status"] == "preview_truncated"
    assert data["completeness_statement"] == (
        "Preview-truncated query result. 2 of 5 returned rows are shown; 3 returned rows are omitted."
    )
    assert data["omitted_information"] == ["rows_beyond_preview_limit"]
    assert len(data["preview_rows"]) == 2


def test_engine_truncation_reports_unknown_total_size(
    ecommerce_context: AnalysisContext,
) -> None:
    payload = run_sql(ecommerce_context, BENCHMARK_SQL, sql_max_rows=2)
    data = payload["data"]
    assert data["engine_truncated"] is True
    assert data["returned_row_count"] == 2
    assert data["limit_applied"] == 2
    assert data["result_complete"] is False
    assert data["unseen_result_rows"] is None
    assert data["completeness_status"] == "engine_truncated"
    assert "total result size is unknown" in data["completeness_statement"]
    assert any("truncated by the engine" in warning for warning in payload["warnings"])


def test_serialization_budget_truncation_never_claims_completeness(
    ecommerce_context: AnalysisContext,
) -> None:
    payload = run_sql(ecommerce_context, BENCHMARK_SQL, output_budget_bytes=900)
    data = payload["data"]
    assert payload["truncated"] is True
    assert TRUNCATION_WARNING in payload["warnings"]
    assert any(marker.startswith("data.preview_rows") for marker in payload["omitted"])
    assert data["result_complete"] is False
    assert data["unseen_result_rows"] is None
    assert data["completeness_status"] == "serialization_truncated"
    assert "unknown" in data["completeness_statement"].lower()


def test_tight_serialization_budget_stays_consistent(ecommerce_context: AnalysisContext) -> None:
    payload = run_sql(ecommerce_context, BENCHMARK_SQL, output_budget_bytes=400)
    assert payload["truncated"] is True
    assert TRUNCATION_WARNING in payload["warnings"]
    assert payload["data"].get("result_complete") is False
    assert payload["data"].get("completeness_status") in (None, "serialization_truncated")
    assert payload["data"].get("unseen_result_rows") is None


def test_empty_query_result_is_complete_with_zero_rows(
    ecommerce_context: AnalysisContext,
) -> None:
    sql = "SELECT country, SUM(revenue) AS total_revenue FROM dataset WHERE country = 'Atlantis' GROUP BY country"
    payload = run_sql(ecommerce_context, sql)
    data = payload["data"]
    assert data["returned_row_count"] == 0
    assert data["preview_rows"] == []
    assert data["result_complete"] is True
    assert data["unseen_result_rows"] == 0
    assert data["completeness_status"] == "complete"
    assert data["completeness_statement"] == (
        "Complete query result. The query returned 0 rows. No result rows exist."
    )


def test_explicit_sql_limit_completeness_is_query_scoped_not_dataset_scoped(
    ecommerce_context: AnalysisContext,
) -> None:
    sql = f"{BENCHMARK_SQL} LIMIT 3"
    payload = run_sql(ecommerce_context, sql)
    data = payload["data"]
    assert data["returned_row_count"] == 3
    assert data["preview_row_count"] == 3
    assert data["result_complete"] is True
    assert data["unseen_result_rows"] == 0
    assert data["completeness_status"] == "complete"
    assert data["completeness_statement"] == (
        "Complete query result. All 3 returned rows are shown. No additional result rows exist."
    )
    assert data["dataset_rows"] == 5000  # Query result != dataset coverage.
    assert "LIMIT/WHERE/HAVING/sampling narrow scope" in SYSTEM_PROMPT


def test_unknown_total_result_size_is_explicitly_null_not_invented(
    ecommerce_context: AnalysisContext,
) -> None:
    for max_rows in (1, 2, 4):
        data = run_sql(ecommerce_context, BENCHMARK_SQL, sql_max_rows=max_rows)["data"]
        assert data["engine_truncated"] is True
        assert data["unseen_result_rows"] is None
        assert "unknown" in data["completeness_statement"].lower()


def test_completeness_metadata_is_consistent_across_limit_combinations(
    ecommerce_context: AnalysisContext,
) -> None:
    for max_rows in (2, 100):
        for preview_rows in (2, 5, 20):
            for budget in (900, 8192):
                run_sql(
                    ecommerce_context,
                    BENCHMARK_SQL,
                    sql_max_rows=max_rows,
                    sql_preview_rows=preview_rows,
                    output_budget_bytes=budget,
                )


def test_data_quality_metadata_is_available_without_raw_data_or_deduplication() -> None:
    df = load_csv(SAMPLE_DATASET_PATH)
    context = AnalysisContext(df, dataset_id="no_precomputed_metadata")
    payload = run_sql(context, BENCHMARK_SQL)
    data = payload["data"]

    assert data["dataset_rows"] == 5000
    assert data["dataset_quality"] == {
        "duplicate_rows": 25,
        "duplicates_removed": False,
        "duplicate_impact_on_query": "unknown",
    }
    assert [(row["country"], round(row["total_revenue"], 2)) for row in data["preview_rows"]] == (
        EXPECTED_TOTALS
    )
    assert "raw_rows" not in json.dumps(payload)
    assert "order_id" not in json.dumps(payload)


def test_tool_outputs_contain_no_fabricated_categories_or_inferred_currency(
    ecommerce_context: AnalysisContext,
) -> None:
    payload = run_sql(ecommerce_context, BENCHMARK_SQL)
    data = payload["data"]
    countries = {row["country"] for row in data["preview_rows"]}
    assert countries == EXPECTED_COUNTRIES

    serialized = json.dumps(payload, ensure_ascii=True).lower()
    assert "other" not in serialized
    assert "approximately" not in serialized
    for currency in ("$", "€", "£", "usd", "eur", "gbp", "currency"):
        assert currency not in serialized
    assert "Do not infer currency, units or business definitions" in SYSTEM_PROMPT


def test_duplicate_recovery_preserves_completeness_metadata(
    ecommerce_context: AnalysisContext,
) -> None:
    registry = build_default_registry()
    client = FakeLLMClient(
        [
            tool_response(tool_call("c1", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("c2", "execute_sql", {"sql": BENCHMARK_SQL})),
            text_response(
                "Spain leads with 330436.69, followed by Germany with 329473.99; "
                "all five countries are shown in the complete result."
            ),
        ]
    )
    result = DataAnalystAgent(client, registry, AgentConfig()).run(QUESTION, ecommerce_context)

    assert result.success is True
    assert result.duplicate_recoveries == 1
    assert result.sql_call_count == 1
    recovery = next(step for step in result.steps if step.step_type == "duplicate_recovery")
    assert recovery.recovery_info["incomplete"] is False

    messages = client.requests[2].messages
    assert [m.role for m in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "user",
    ]
    assert messages[5].tool_call_id == "c2"
    original = json.loads(messages[3].content or "{}")
    recovered = json.loads(messages[5].content or "{}")
    assert_completeness_consistent(original)
    assert_completeness_consistent(recovered)
    for key in (
        "result_complete",
        "unseen_result_rows",
        "completeness_status",
        "completeness_statement",
        "dataset_rows",
        "dataset_quality",
        "preview_rows",
        "returned_row_count",
    ):
        assert recovered["data"][key] == original["data"][key]
    assert recovered["data"]["result_id"] == original["data"]["result_id"] == "sql-1"
    assert recovered["data"]["reuse_notice"]["reused"] is True


def test_benchmark_workflow_exact_model_facing_messages(
    ecommerce_context: AnalysisContext,
) -> None:
    """Verify exact messages on the real Groq-shaped benchmark sequence, offline."""
    registry = build_default_registry()
    executed: list[ToolCall] = []
    real_execute = registry.execute

    def spy_execute(call: ToolCall, context: AnalysisContext) -> ToolResult:
        executed.append(call)
        return real_execute(call, context)

    registry.execute = spy_execute  # type: ignore[method-assign]
    client = FakeLLMClient(
        [
            tool_response(tool_call("call-schema", "get_dataset_schema", {})),
            tool_response(tool_call("call-sql-1", "execute_sql", {"sql": BENCHMARK_SQL})),
            tool_response(tool_call("call-sql-2", "execute_sql", {"sql": BENCHMARK_SQL})),
            text_response(
                "Spain generated the highest total revenue (330436.69), followed by Germany "
                "(329473.99), France (307680.02), Italy (305690.11) and Netherlands (286901.48)."
            ),
        ]
    )
    result = DataAnalystAgent(client, registry, AgentConfig()).run(QUESTION, ecommerce_context)

    assert result.success is True
    assert result.termination_reason == "completed"
    assert [call.name for call in executed] == ["get_dataset_schema", "execute_sql"]
    assert result.duplicate_recoveries == 1
    assert result.sql_call_count == 1

    messages = client.requests[3].messages
    assert [m.role for m in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "user",
    ]
    assert [m.tool_call_id for m in messages if m.role == "tool"] == [
        "call-schema",
        "call-sql-1",
        "call-sql-2",
    ]
    provider_messages = _build_messages(messages)
    assert [m["tool_call_id"] for m in provider_messages if m["role"] == "tool"] == [
        "call-schema",
        "call-sql-1",
        "call-sql-2",
    ]

    sql_message = json.loads(messages[5].content or "{}")
    recovered_message = json.loads(messages[7].content or "{}")
    assert sql_message["warnings"] == []
    assert_completeness_consistent(sql_message)
    assert_completeness_consistent(recovered_message)
    assert len(recovered_message["warnings"]) == 1
    assert recovered_message["warnings"][0].startswith("Reused existing successful execute_sql result")
    for payload in (sql_message, recovered_message):
        data = payload["data"]
        assert data["result_id"] == "sql-1"
        assert data["result_complete"] is True
        assert data["unseen_result_rows"] == 0
        assert data["completeness_status"] == "complete"
        assert data["completeness_statement"] == (
            "Complete query result. All 5 returned rows are shown. No additional result rows exist."
        )
        assert [(row["country"], round(row["total_revenue"], 2)) for row in data["preview_rows"]] == (
            EXPECTED_TOTALS
        )
        assert "other approximately" not in json.dumps(data)

    assert recovered_message["tool_call_id"] == "call-sql-2"
    assert recovered_message["data"]["reuse_notice"]["reused"] is True
    assert "reused" in (messages[8].content or "").lower()

    for rule in (
        "Never invent rows, categories, countries",
        "preview_limit and limit_applied are configured caps, not observed counts",
        "Query completeness means only rows returned by that query",
        "Do not infer currency, units or business definitions",
        "Zero missing values alone do not prove a dataset is clean or complete",
        "mention known duplicate rows",
        "avoid unsupported business/causal explanations",
    ):
        assert rule in SYSTEM_PROMPT
