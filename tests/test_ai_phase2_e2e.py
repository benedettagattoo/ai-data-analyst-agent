"""Local end-to-end Phase 2 verification without any LLM or network calls."""

from __future__ import annotations

import json
import socket

import pandas as pd
import pytest

from src.ai import AnalysisContext, ToolCall, build_default_registry
from src.data_loader import get_dataset_metadata, get_descriptive_statistics, load_csv
from src.ui.sample_data import SAMPLE_DATASET_PATH

SQL_QUERY = (
    "SELECT\n    country,\n    ROUND(SUM(revenue), 2) AS total_revenue\n"
    "FROM dataset\nGROUP BY country\nORDER BY total_revenue DESC"
)

EXPECTED_BARS = [
    ("Spain", 330436.69),
    ("Germany", 329473.99),
    ("France", 307680.02),
    ("Italy", 305690.11),
    ("Netherlands", 286901.48),
]


def test_phase2_local_e2e_sequence(monkeypatch: pytest.MonkeyPatch) -> None:
    # Hard guarantee: no network access or credentials are used in this sequence.
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    def _blocked_connect(self, *args, **kwargs):  # noqa: ANN001, ANN202, ARG001
        raise AssertionError("Network access is disabled in Phase 2 local E2E tests.")

    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)

    df = load_csv(SAMPLE_DATASET_PATH)
    context = AnalysisContext(
        df,
        dataset_id="ecommerce_sales_sample",
        dataset_metadata=get_dataset_metadata(df, source_name="ecommerce_sales_sample.csv"),
        descriptive_statistics=get_descriptive_statistics(df),
    )
    registry = build_default_registry()

    def invoke(call_id: str, name: str, arguments: dict) -> dict:
        result = registry.execute(
            ToolCall(id=call_id, name=name, arguments=json.dumps(arguments, allow_nan=False)),
            context,
        )
        assert result.success is True, f"{name} failed: {result.error}"
        assert result.tool_call_id == call_id
        payload = result.to_dict()
        assert payload["truncated"] is False
        assert len(result.to_json().encode("utf-8")) <= 8192
        json.loads(result.to_json(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        return payload

    schema = invoke("call-schema", "get_dataset_schema", {})
    assert schema["data"]["table_name"] == "dataset"
    assert schema["data"]["rows"] == 5000
    assert schema["data"]["column_count"] == 16

    profile = invoke("call-profile", "get_dataset_profile", {"columns": ["country", "revenue"]})
    assert profile["data"]["rows"] == 5000
    assert profile["data"]["duplicate_rows"] == 25
    assert set(profile["data"]["numeric_statistics"]) == {"revenue"}

    sql = invoke("call-sql", "execute_sql", {"sql": SQL_QUERY})
    result_id = sql["data"]["result_id"]
    assert sql["data"]["returned_row_count"] == 5
    assert sql["data"]["preview_row_count"] == 5
    assert sql["data"]["preview_rows"] == [
        {"country": "Spain", "total_revenue": 330436.69},
        {"country": "Germany", "total_revenue": 329473.99},
        {"country": "France", "total_revenue": 307680.02},
        {"country": "Italy", "total_revenue": 305690.11},
        {"country": "Netherlands", "total_revenue": 286901.48},
    ]

    chart = invoke(
        "call-chart",
        "create_chart",
        {
            "source": "sql_result",
            "sql_result_id": result_id,
            "chart_spec": {
                "chart_type": "bar",
                "x": "country",
                "y": "total_revenue",
                "aggregation": "none",
            },
        },
    )
    assert chart["data"]["source"] == "sql_result"
    assert chart["data"]["source_id"] == result_id
    assert chart["data"]["plotted_row_count"] == 5

    artifact = context.get_chart_artifact(chart["data"]["chart_id"])
    assert artifact is not None
    assert list(zip(artifact.figure.data[0].x, artifact.figure.data[0].y)) == EXPECTED_BARS

    assert df.shape == (5000, 16)
    assert context.dataset.shape == (5000, 16)
    pd.testing.assert_frame_equal(context.dataset, df)
