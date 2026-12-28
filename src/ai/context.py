"""Session-independent analysis context for deterministic AI tools.

An ``AnalysisContext`` is constructed by trusted application code for one
analysis session. It owns a defensive copy of the active DataFrame, optional
precomputed metadata/statistics, the latest SQL result and bounded local chart
artifacts. Tool arguments supplied by a model can never create or replace the
context or its dataset.

The original DataFrame passed by the application is never mutated, and no
module-level mutable dataset state exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from .tool_schemas import ToolError, sanitize_text
from src.sql_engine import SqlQueryResult
from src.visualization.prepare import PreparedChartData
from src.visualization.spec import ChartSpec

ORIGINAL_DATASET_SOURCE = "original_dataset"
SQL_RESULT_SOURCE = "sql_result"
VALID_CHART_SOURCES = (ORIGINAL_DATASET_SOURCE, SQL_RESULT_SOURCE)

DEFAULT_MAX_CHART_ARTIFACTS = 20
DEFAULT_MAX_CHART_DATA_ROWS = 10_000
DEFAULT_MAX_ARTIFACT_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_TOTAL_ARTIFACT_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ChartArtifact:
    """Local-only chart artifact kept inside one ``AnalysisContext``."""

    chart_id: str
    source: str
    source_id: str | None
    spec: ChartSpec
    figure: go.Figure
    prepared: PreparedChartData
    warnings: tuple[str, ...] = ()
    size_bytes: int = 0


@dataclass(slots=True)
class AnalysisContext:
    """Mutable local state for a single analysis session.

    All tools receive this object explicitly from trusted application code.
    Artifacts (full SQL result frames, Plotly figures, prepared chart data)
    remain here and are never serialized into model-facing tool responses.
    """

    dataset: pd.DataFrame
    dataset_id: str | None = None
    dataset_metadata: dict[str, Any] | None = None
    descriptive_statistics: dict[str, Any] | None = None
    max_chart_artifacts: int = DEFAULT_MAX_CHART_ARTIFACTS
    max_chart_data_rows: int = DEFAULT_MAX_CHART_DATA_ROWS
    max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES
    max_total_artifact_bytes: int = DEFAULT_MAX_TOTAL_ARTIFACT_BYTES
    sql_result: SqlQueryResult | None = None
    sql_result_id: str | None = None
    chart_artifacts: dict[str, ChartArtifact] = field(default_factory=dict)
    _sql_generation: int = field(default=0, init=False, repr=False)
    _chart_generation: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, pd.DataFrame):
            raise TypeError("dataset must be a pandas DataFrame.")
        # Defensive deep copy isolates this session context from external mutation.
        self.dataset = self.dataset.copy(deep=True)
        self.dataset_metadata = (
            dict(self.dataset_metadata) if isinstance(self.dataset_metadata, dict) else None
        )
        self.descriptive_statistics = (
            dict(self.descriptive_statistics)
            if isinstance(self.descriptive_statistics, dict)
            else None
        )
        self.dataset_id = (
            sanitize_text(self.dataset_id, max_length=128) if self.dataset_id is not None else None
        )
        self.max_chart_artifacts = _positive_int(self.max_chart_artifacts, "max_chart_artifacts")
        self.max_chart_data_rows = _positive_int(self.max_chart_data_rows, "max_chart_data_rows")
        self.max_artifact_bytes = _positive_int(self.max_artifact_bytes, "max_artifact_bytes")
        self.max_total_artifact_bytes = _positive_int(
            self.max_total_artifact_bytes, "max_total_artifact_bytes"
        )

    @property
    def chart_count(self) -> int:
        return len(self.chart_artifacts)

    @property
    def total_artifact_bytes(self) -> int:
        return sum(artifact.size_bytes for artifact in self.chart_artifacts.values())

    def record_sql_result(self, result: SqlQueryResult) -> str | None:
        """Store a new SQL result, invalidating any previous result and SQL charts.

        Returns the new result identifier, or ``None`` if the execution failed or
        produced no DataFrame. The generation counter guarantees that reused IDs
        never occur, even for identical queries.
        """
        self._sql_generation += 1
        self._invalidate_sql_charts()
        if not isinstance(result, SqlQueryResult) or not result.ok or result.dataframe is None:
            self.sql_result = None
            self.sql_result_id = None
            return None
        self.sql_result = result
        self.sql_result_id = f"sql-{self._sql_generation}"
        return self.sql_result_id

    def clear_sql_result(self) -> None:
        """Invalidate the current SQL result and all SQL-derived chart artifacts."""
        self._sql_generation += 1
        self.sql_result = None
        self.sql_result_id = None
        self._invalidate_sql_charts()

    def get_sql_result(self, result_id: str) -> SqlQueryResult:
        """Return the active SQL result for ``result_id`` or raise ``ToolError``."""
        if (
            not isinstance(result_id, str)
            or not result_id
            or self.sql_result is None
            or self.sql_result_id is None
            or result_id != self.sql_result_id
        ):
            raise ToolError(
                "STALE_SQL_RESULT",
                "The requested SQL result is missing or stale. Run execute_sql again before charting.",
            )
        df = self.sql_result.dataframe
        if df is None or df.empty or len(self.sql_result.columns) == 0:
            raise ToolError(
                "EMPTY_SQL_RESULT",
                "The stored SQL result has no rows to chart.",
            )
        return self.sql_result

    def add_chart_artifact(
        self,
        *,
        source: str,
        source_id: str | None,
        spec: ChartSpec,
        figure: go.Figure,
        prepared: PreparedChartData,
        warnings: tuple[str, ...] = (),
    ) -> tuple[str, tuple[str, ...]]:
        """Store a locally generated chart artifact under strict size bounds.

        Returns ``(chart_id, eviction_warnings)``. Oldest artifacts are evicted
        first when the count or total byte budget would be exceeded.
        """
        if source not in VALID_CHART_SOURCES:
            raise ToolError("INVALID_SOURCE", "Chart source must be original_dataset or sql_result.")
        if len(prepared.data) > self.max_chart_data_rows:
            raise ToolError(
                "CHART_ARTIFACT_TOO_LARGE",
                f"Prepared chart data exceeds the {self.max_chart_data_rows}-row artifact limit.",
            )

        data_bytes = int(prepared.data.memory_usage(deep=True).sum())
        figure_bytes = len(figure.to_json().encode("utf-8"))
        size_bytes = data_bytes + figure_bytes
        if size_bytes > self.max_artifact_bytes:
            raise ToolError(
                "CHART_ARTIFACT_TOO_LARGE",
                "Chart artifact exceeds the configured local size limit.",
            )

        self._chart_generation += 1
        chart_id = f"chart-{self._chart_generation}"
        artifact = ChartArtifact(
            chart_id=chart_id,
            source=source,
            source_id=source_id,
            spec=spec,
            figure=figure,
            prepared=prepared,
            warnings=tuple(warnings),
            size_bytes=size_bytes,
        )

        evictions: list[str] = []
        while (
            len(self.chart_artifacts) >= self.max_chart_artifacts
            or self.total_artifact_bytes + size_bytes > self.max_total_artifact_bytes
        ):
            if not self.chart_artifacts:
                break
            oldest_id = next(iter(self.chart_artifacts))
            del self.chart_artifacts[oldest_id]
            evictions.append(f"Evicted oldest local chart artifact {oldest_id} to enforce storage bounds.")

        self.chart_artifacts[chart_id] = artifact
        return chart_id, tuple(evictions)

    def get_chart_artifact(self, chart_id: str) -> ChartArtifact | None:
        """Look up a local chart artifact by identifier (trusted caller API)."""
        if not isinstance(chart_id, str):
            return None
        return self.chart_artifacts.get(chart_id)

    def _invalidate_sql_charts(self) -> None:
        stale = [
            chart_id
            for chart_id, artifact in self.chart_artifacts.items()
            if artifact.source == SQL_RESULT_SOURCE
        ]
        for chart_id in stale:
            del self.chart_artifacts[chart_id]


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value
