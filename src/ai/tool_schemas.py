"""Structured tool results, controlled tool errors and strict JSON handling.

This module is independent of Streamlit and LLM providers. Tool results carry
only model-facing data; Plotly figures, prepared DataFrames and full SQL result
frames stay in the local ``AnalysisContext``.

Model-facing tool responses are bounded by a configurable byte budget. Truncation
is deterministic, always sets ``truncated=True``, records every omission in
``omitted`` and adds an explicit warning so results are never silently reduced.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from .exceptions import redact_secrets
from .schemas import ChatMessage

DEFAULT_MODEL_OUTPUT_BUDGET_BYTES = 8192  # 8 KiB per model-facing tool response
MAX_ARGUMENT_PAYLOAD_BYTES = 65536  # 64 KiB raw JSON arguments
MAX_TOOL_CALL_ID_LENGTH = 256
MAX_ERROR_MESSAGE_LENGTH = 500
MAX_WARNINGS = 24
MAX_WARNING_LENGTH = 400
_MAX_JSON_DEPTH = 16

TRUNCATION_WARNING = (
    "Model-facing tool output exceeded the configured output size budget and was "
    "truncated deterministically; see 'omitted' for details."
)

# Keys retained first when reducing a model-facing data payload. Essential
# identifiers and compact counters survive longest.
ESSENTIAL_DATA_KEYS = frozenset(
    {
        "result_id",
        "chart_id",
        "source",
        "source_id",
        "chart_type",
        "title",
        "status",
        "success",
        "row_count",
        "returned_row_count",
        "plotted_row_count",
        "engine_truncated",
        "preview_truncated",
        "result_complete",
        "unseen_result_rows",
        "completeness_status",
        "completeness_statement",
        "truncated",
    }
)

_PATH_RE = re.compile(
    r"(?:/(?:Users|home|var|tmp|private|opt|mnt|Volumes)/[^\s\"'<>]{2,})"
    r"|(?:[A-Za-z]:\\[^\s\"'<>]{2,})"
)


def sanitize_text(text: object, *, max_length: int = MAX_ERROR_MESSAGE_LENGTH) -> str:
    """Return a bounded, credential-free, path-free user-facing string."""
    value = "" if text is None else str(text)
    value = redact_secrets(value)
    value = _PATH_RE.sub("[PATH]", value)
    value = value.replace("\r", " ").replace("\n", " ")
    value = " ".join(value.split())
    if len(value) > max_length:
        value = value[: max_length - 3].rstrip() + "..."
    return value


def _json_safe(value: Any, *, depth: int = 0) -> Any:
    """Convert a value into strict JSON-compatible Python data (allow_nan=False)."""
    if depth > _MAX_JSON_DEPTH:
        return "[truncated:max_depth]"
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item, depth=depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item, depth=depth + 1) for item in value]
    if isinstance(value, (datetime, date, pd.Timestamp)):
        if isinstance(value, pd.Timestamp) and pd.isna(value):
            return None
        return value.isoformat()
    if isinstance(value, pd.Timedelta):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, np.datetime64):
        ts = pd.Timestamp(value)
        return None if pd.isna(ts) else ts.isoformat()
    if isinstance(value, Decimal):
        return format(value, "f") if value.is_finite() else None
    if isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    try:
        if bool(pd.isna(value)):
            return None
    except Exception:  # noqa: BLE001 - non-scalar objects fall back to str
        pass
    return str(value)


def compact_json(data: Any) -> str:
    """Serialize strictly JSON-compatible data with compact separators."""
    return json.dumps(
        _json_safe(data),
        allow_nan=False,
        separators=(",", ":"),
        ensure_ascii=True,
    )


class ToolError(Exception):
    """Controlled tool failure that maps to a structured model-facing error."""

    def __init__(
        self,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = sanitize_text(code, max_length=64).upper()
        self.message = sanitize_text(message)
        self.details = _json_safe(details) if isinstance(details, dict) else {}

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


@dataclass(frozen=True, slots=True)
class ToolExecutionData:
    """Local, pre-budget output produced by a tool handler."""

    data: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    artifact_refs: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Structured, strictly JSON-serializable result of one tool call.

    Attributes:
        tool_call_id: Preserved provider tool call identifier.
        tool_name: Name of the executed tool.
        success: Whether the tool completed successfully.
        data: Compact model-facing data only (never raw rows or Plotly figures).
        error: Structured error mapping with ``code`` and ``message``, or None.
        warnings: Model-facing warnings about truncation or data limitations.
        duration: Wall-clock execution duration in seconds.
        truncated: True when the model-facing payload was reduced to fit the budget.
        omitted: Explicit list of omitted fields/ranges when truncated.
        artifact_refs: Local artifact identifiers (e.g. ``result_id``, ``chart_id``).
        output_budget_bytes: Configured model-facing byte budget for this result.
    """

    tool_call_id: str
    tool_name: str
    success: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None
    warnings: tuple[str, ...] = ()
    duration: float = 0.0
    truncated: bool = False
    omitted: tuple[str, ...] = ()
    artifact_refs: dict[str, str] = field(default_factory=dict)
    output_budget_bytes: int = DEFAULT_MODEL_OUTPUT_BUDGET_BYTES

    def to_dict(self, *, max_bytes: int | None = None) -> dict[str, Any]:
        """Return the budget-enforced, strictly JSON-compatible model-facing dict."""
        budget = self.output_budget_bytes if max_bytes is None else max_bytes
        if (
            isinstance(budget, bool)
            or not isinstance(budget, int)
            or budget < 256
        ):
            raise ValueError("Output budget must be an integer of at least 256 bytes.")

        duration = float(self.duration)
        if not math.isfinite(duration) or duration < 0:
            duration = 0.0

        payload: dict[str, Any] = {
            "tool_call_id": sanitize_text(self.tool_call_id, max_length=MAX_TOOL_CALL_ID_LENGTH),
            "tool_name": sanitize_text(self.tool_name, max_length=128),
            "success": bool(self.success),
            "data": _json_safe(self.data),
            "error": _json_safe(self.error) if self.error is not None else None,
            "warnings": [
                sanitize_text(warning, max_length=MAX_WARNING_LENGTH)
                for warning in self.warnings[:MAX_WARNINGS]
            ],
            "duration": round(duration, 6),
            "truncated": bool(self.truncated),
            "omitted": [sanitize_text(item, max_length=128) for item in self.omitted],
        }
        if len(self.warnings) > MAX_WARNINGS:
            payload["warnings"].append(
                f"Omitted {len(self.warnings) - MAX_WARNINGS} additional warning(s)."
            )
        if self.artifact_refs:
            payload["artifact_refs"] = _json_safe(self.artifact_refs)

        return _enforce_budget(payload, budget)

    def to_json(self, *, max_bytes: int | None = None) -> str:
        """Return the compact JSON string for the model-facing tool message."""
        return compact_json(self.to_dict(max_bytes=max_bytes))

    def serialized_size(self, *, max_bytes: int | None = None) -> int:
        """Return the UTF-8 byte size of the model-facing JSON response."""
        return len(self.to_json(max_bytes=max_bytes).encode("utf-8"))

    def to_chat_message(self, *, max_bytes: int | None = None) -> ChatMessage:
        """Convert to an existing ``ChatMessage`` with ``role='tool'``."""
        return ChatMessage(
            role="tool",
            content=self.to_json(max_bytes=max_bytes),
            tool_call_id=self.tool_call_id,
        )


def _render(payload: dict[str, Any]) -> str:
    return json.dumps(payload, allow_nan=False, separators=(",", ":"), ensure_ascii=True)


def _mark_truncated(payload: dict[str, Any], omitted: list[str]) -> None:
    payload["truncated"] = True
    warnings = list(payload.get("warnings", []))
    if TRUNCATION_WARNING not in warnings:
        warnings.insert(0, TRUNCATION_WARNING)
    payload["warnings"] = warnings
    payload["omitted"] = list(dict.fromkeys(omitted))


def _shorten_string(value: str, max_chars: int) -> str:
    """Return a shortened string whose length never exceeds ``max_chars``."""
    suffix = "...[truncated]"
    if max_chars <= len(suffix):
        return suffix[:max_chars]
    prefix = value[: max_chars - len(suffix)].rstrip()
    return f"{prefix}{suffix}"[:max_chars]


def _record_omission(omitted: list[str], marker: str, *, group: str | None = None) -> None:
    """Record an omission, replacing prior markers for the same field/range."""
    if group is not None:
        omitted[:] = [item for item in omitted if not item.startswith(group)]
    omitted.append(marker)


def _size(payload: dict[str, Any]) -> int:
    return len(_render(payload).encode("utf-8"))


def _enforce_budget(payload: dict[str, Any], budget: int) -> dict[str, Any]:
    """Deterministically reduce ``payload`` until its JSON fits ``budget`` bytes."""
    result: dict[str, Any] = dict(payload)
    result["warnings"] = list(result.get("warnings", []))
    omitted: list[str] = list(result.get("omitted", []))
    if result.get("truncated"):
        omitted.append("already_truncated")

    if _size(result) <= budget:
        result["omitted"] = list(dict.fromkeys(omitted))
        return result

    _mark_truncated(result, omitted)
    result["omitted"] = omitted
    data = dict(result.get("data") or {})
    result["data"] = data

    # Step 1: drop the largest non-essential data fields first.
    while _size(result) > budget:
        candidates = [
            key
            for key in data
            if key not in ESSENTIAL_DATA_KEYS and isinstance(data[key], (dict, list, str))
        ]
        if not candidates:
            break
        key = sorted(candidates, key=lambda k: (-len(_render(data[k])), k))[0]
        del data[key]
        _record_omission(omitted, f"data.{key}")

    # Step 2: reduce list values inside data deterministically from the end.
    while _size(result) > budget:
        list_keys = sorted(
            (key for key, value in data.items() if isinstance(value, list) and value),
            key=lambda k: (-len(_render(data[k])), k),
        )
        if not list_keys:
            break
        key = list_keys[0]
        items = data[key]
        keep = len(items) // 2
        data[key] = items[:keep]
        if not data[key]:
            del data[key]
            _record_omission(omitted, f"data.{key}", group=f"data.{key}[")
            _record_omission(omitted, f"data.{key}")
        else:
            _record_omission(omitted, f"data.{key}[{keep}:]", group=f"data.{key}[")

    # Step 3: reduce nested dict values inside data.
    while _size(result) > budget:
        dict_keys = sorted(
            (key for key, value in data.items() if isinstance(value, dict) and value),
            key=lambda k: (-len(_render(data[k])), k),
        )
        if not dict_keys:
            break
        key = dict_keys[0]
        mapping = data[key]
        subkey = sorted(mapping, key=lambda k: (-len(_render(mapping[k])), k))[0]
        del mapping[subkey]
        if not mapping:
            del data[key]
            _record_omission(omitted, f"data.{key}", group=f"data.{key}.")
        else:
            _record_omission(omitted, f"data.{key}.{subkey}", group=f"data.{key}.")

    # Step 4: shorten long strings in data and error messages.
    while _size(result) > budget:
        string_keys = sorted(
            (
                key
                for key, value in data.items()
                if isinstance(value, str) and len(value) > 40
            ),
            key=lambda k: (-len(data[k]), k),
        )
        if string_keys:
            key = string_keys[0]
            data[key] = _shorten_string(data[key], 40)
            _record_omission(omitted, f"data.{key} (characters)")
            continue
        error = result.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            if len(error["message"]) > 80:
                error["message"] = _shorten_string(error["message"], 80)
                _record_omission(omitted, "error.message (characters)")
                continue
            if isinstance(error.get("details"), dict) and error["details"]:
                error.pop("details")
                _record_omission(omitted, "error.details")
                continue
        break

    # Step 5: drop non-truncation warnings from the end in shrinking halves,
    # always preserving the canonical truncation warning.
    warnings: list[str] = result["warnings"]
    while _size(result) > budget:
        droppable = [i for i, text in enumerate(warnings) if text != TRUNCATION_WARNING]
        if not droppable:
            break
        start = droppable[len(droppable) // 2]
        warnings[:] = [
            text for i, text in enumerate(warnings) if i < start or text == TRUNCATION_WARNING
        ]
        _record_omission(omitted, f"warnings[{start}:]", group="warnings[")

    # Step 6: drop remaining data keys (least essential first, then by size).
    while _size(result) > budget and data:
        key = sorted(data, key=lambda k: (k not in ESSENTIAL_DATA_KEYS, -len(_render(data[k])), k))[0]
        del data[key]
        _record_omission(omitted, f"data.{key}")

    # Step 7: last-resort minimal payload that still preserves all field names,
    # the tool call identifier and an explicit truncation notice.
    if _size(result) > budget:
        return _minimal_payload(result, omitted, budget)

    result["omitted"] = list(dict.fromkeys(omitted))
    _reconcile_sql_completeness(result, budget)
    return result


def _minimal_payload(
    result: dict[str, Any], omitted: list[str], budget: int
) -> dict[str, Any]:
    """Build a minimal bounded payload that never claims completeness while truncated."""
    minimal: dict[str, Any] = {
        "tool_call_id": result["tool_call_id"],
        "tool_name": result["tool_name"],
        "success": result["success"],
        "data": {},
        "error": {"code": "OUTPUT_BUDGET_EXCEEDED", "message": "Output exceeded budget."},
        "warnings": (
            [TRUNCATION_WARNING]
            if result.get("truncated")
            else ["Output truncated to the configured budget."]
        ),
        "duration": result["duration"],
        "truncated": True,
        "omitted": list(dict.fromkeys(omitted + ["all_data"])),
    }
    if "artifact_refs" in result:
        minimal["artifact_refs"] = {}
    if result.get("tool_name") == "execute_sql" and result.get("success") is True:
        minimal["data"] = {
            "result_complete": False,
            "unseen_result_rows": None,
            "completeness_status": "serialization_truncated",
            "completeness_statement": "Incomplete query result; total omitted rows unknown.",
        }
    while _size(minimal) > budget and minimal["omitted"]:
        last = minimal["omitted"][-1]
        if len(last) > 24:
            minimal["omitted"][-1] = last[:21] + "..."
        else:
            minimal["omitted"].pop()
    for key in (
        "completeness_statement",
        "completeness_status",
        "unseen_result_rows",
        "result_complete",
    ):
        if _size(minimal) <= budget:
            break
        minimal["data"].pop(key, None)
    if _size(minimal) > budget:
        minimal["error"] = {"code": "OUTPUT_BUDGET_EXCEEDED", "message": "Truncated."}
    if _size(minimal) > budget:
        raise ValueError("Output budget is too small for a minimal tool result.")
    return minimal


def _reconcile_sql_completeness(payload: dict[str, Any], budget: int) -> None:
    """Prevent budget reduction from leaving contradictory SQL completeness metadata."""
    if payload.get("tool_name") != "execute_sql" or payload.get("success") is not True:
        return
    data = payload.get("data")
    if not isinstance(data, dict) or not any(
        key in data
        for key in ("returned_row_count", "completeness_status", "result_complete", "preview_limit")
    ):
        return

    preview_rows = data.get("preview_rows")
    shown_rows = len(preview_rows) if isinstance(preview_rows, list) else None
    if shown_rows is not None:
        data["preview_row_count"] = shown_rows
    else:
        data.pop("preview_row_count", None)

    returned = data.get("returned_row_count")
    returned_int = returned if isinstance(returned, int) and not isinstance(returned, bool) else None
    shown = data.get("preview_row_count")
    shown_int = shown if isinstance(shown, int) and not isinstance(shown, bool) else None

    omitted_markers = payload.get("omitted", [])
    rows_omitted_by_budget = any(
        isinstance(marker, str) and marker.startswith("data.preview_rows")
        for marker in omitted_markers
    ) or (returned_int is not None and shown_int is not None and shown_int < returned_int)
    budget_truncated = rows_omitted_by_budget and bool(payload.get("truncated"))
    engine_truncated = bool(data.get("engine_truncated"))
    preview_truncated = data.get("preview_truncated") is True or (
        returned_int is not None and shown_int is not None and returned_int > shown_int
    )

    if budget_truncated:
        data["result_complete"] = False
        data["unseen_result_rows"] = None
        data["completeness_status"] = "serialization_truncated"
        data["completeness_statement"] = (
            "Serialization-budget-truncated query result. Shown rows are incomplete; "
            "total omitted row count is unknown."
        )
        data["preview_truncated"] = preview_truncated or shown_rows == 0
    elif engine_truncated:
        data["result_complete"] = False
        data["unseen_result_rows"] = None
        data["completeness_status"] = "engine_truncated"
        data["completeness_statement"] = (
            f"Engine-truncated query result. Only the first {returned_int} permitted rows "
            "are available; total result size is unknown."
            if returned_int is not None
            else "Engine-truncated query result. Total result size is unknown."
        )
    elif preview_truncated:
        unseen = (
            returned_int - shown_int
            if returned_int is not None and shown_int is not None
            else None
        )
        data["result_complete"] = False
        data["unseen_result_rows"] = unseen
        data["completeness_status"] = "preview_truncated"
        data["completeness_statement"] = (
            f"Preview-truncated query result. {shown_int} of {returned_int} returned rows "
            f"are shown; {unseen} returned rows are omitted."
            if shown_int is not None and returned_int is not None and unseen is not None
            else "Preview-truncated query result. Not all returned rows are shown."
        )
    else:
        data["result_complete"] = True
        data["unseen_result_rows"] = 0
        data["completeness_status"] = "complete"
        data["completeness_statement"] = (
            "Complete query result. The query returned 0 rows. No result rows exist."
            if returned_int == 0
            else (
                f"Complete query result. All {returned_int} returned rows are shown. "
                "No additional result rows exist."
                if returned_int is not None
                else "Complete query result. All returned rows are shown. "
                "No additional result rows exist."
            )
        )

    compact = {
        "serialization_truncated": "Incomplete query result; omitted rows unknown.",
        "engine_truncated": "Engine-truncated query result; total size unknown.",
        "preview_truncated": "Incomplete query result; omitted rows exist.",
        "complete": "Complete query result; all rows shown.",
    }[data["completeness_status"]]
    while _size(payload) > budget:
        statement = data.get("completeness_statement")
        if isinstance(statement, str) and statement != compact:
            data["completeness_statement"] = compact
            continue
        if "dataset_quality" in data:
            del data["dataset_quality"]
            _record_omission(payload["omitted"], "data.dataset_quality")
            continue
        droppable = sorted(
            key for key in data if key not in ESSENTIAL_DATA_KEYS
        )
        if droppable:
            key = droppable[0]
            del data[key]
            _record_omission(payload["omitted"], f"data.{key}")
            continue
        if "completeness_statement" in data:
            del data["completeness_statement"]
            _record_omission(payload["omitted"], "data.completeness_statement")
            continue
        break
    if _size(payload) > budget:
        minimal = _minimal_payload(payload, payload["omitted"], budget)
        payload.clear()
        payload.update(minimal)
