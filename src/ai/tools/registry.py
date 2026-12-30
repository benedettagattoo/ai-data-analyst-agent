"""Explicit allowlist-based registry for deterministic analytical tools.

Tool dispatch is a plain dictionary lookup keyed by registered name. No
``eval``, ``exec``, dynamic imports or unrestricted ``getattr`` are used. The
analysis context is always supplied by trusted application code as a separate
argument; it is never derived from model-generated JSON.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..context import AnalysisContext
from ..schemas import ToolCall, ToolDefinition
from ..tool_schemas import (
    MAX_ARGUMENT_PAYLOAD_BYTES,
    DEFAULT_MODEL_OUTPUT_BUDGET_BYTES,
    ToolError,
    ToolExecutionData,
    ToolResult,
    sanitize_text,
)

TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
MAX_ARGUMENT_DEPTH = 12
MAX_COLLECTION_ITEMS = 512
MAX_COLLECTION_KEY_LENGTH = 128

ToolHandler = Callable[[dict[str, Any], AnalysisContext], ToolExecutionData]


@dataclass(frozen=True, slots=True)
class _RegisteredTool:
    definition: ToolDefinition
    handler: ToolHandler


@dataclass(frozen=True, slots=True)
class ToolRegistryConfig:
    """Trusted limits applied to AI-invoked tools (never LLM-controlled)."""

    output_budget_bytes: int = DEFAULT_MODEL_OUTPUT_BUDGET_BYTES
    max_argument_payload_bytes: int = MAX_ARGUMENT_PAYLOAD_BYTES
    sql_max_rows: int = 100
    sql_timeout_seconds: float = 5.0
    sql_preview_rows: int = 20

    def __post_init__(self) -> None:
        positive_int(self.output_budget_bytes, "output_budget_bytes")
        positive_int(self.max_argument_payload_bytes, "max_argument_payload_bytes")
        positive_int(self.sql_max_rows, "sql_max_rows")
        positive_int(self.sql_preview_rows, "sql_preview_rows")
        if (
            isinstance(self.sql_timeout_seconds, bool)
            or not isinstance(self.sql_timeout_seconds, (int, float))
            or not math.isfinite(self.sql_timeout_seconds)
            or not (0 < self.sql_timeout_seconds <= 30.0)
        ):
            raise ValueError("sql_timeout_seconds must be a finite number in (0, 30].")


class ToolRegistry:
    """Allowlist registry that validates and executes analytical tool calls.

    Construction requires no credentials, makes no network calls and never reads
    ``.env``. Register tools explicitly with :meth:`register` or use
    :func:`build_default_registry`.
    """

    def __init__(
        self,
        *,
        config: ToolRegistryConfig | None = None,
        output_budget_bytes: int = DEFAULT_MODEL_OUTPUT_BUDGET_BYTES,
        max_argument_payload_bytes: int = MAX_ARGUMENT_PAYLOAD_BYTES,
        sql_max_rows: int = 100,
        sql_timeout_seconds: float = 5.0,
        sql_preview_rows: int = 20,
    ) -> None:
        if config is None:
            config = ToolRegistryConfig(
                output_budget_bytes=output_budget_bytes,
                max_argument_payload_bytes=max_argument_payload_bytes,
                sql_max_rows=sql_max_rows,
                sql_timeout_seconds=sql_timeout_seconds,
                sql_preview_rows=sql_preview_rows,
            )
        self.config = config
        self._tools: dict[str, _RegisteredTool] = {}

    @property
    def output_budget_bytes(self) -> int:
        return self.config.output_budget_bytes

    def register(self, definition: ToolDefinition, handler: ToolHandler) -> None:
        """Register one tool. Duplicate names and invalid definitions are rejected."""
        if not isinstance(definition, ToolDefinition):
            raise TypeError("definition must be a ToolDefinition.")
        name = definition.name
        if not isinstance(name, str) or not TOOL_NAME_RE.fullmatch(name):
            raise ValueError("Tool names must match ^[a-z][a-z0-9_]{0,63}$.")
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered.")
        if not callable(handler):
            raise TypeError("handler must be callable.")
        params = definition.parameters
        if (
            not isinstance(params, Mapping)
            or params.get("type") != "object"
            or not isinstance(params.get("properties", {}), Mapping)
            or params.get("additionalProperties", False) is not False
        ):
            raise ValueError(
                "Tool parameters must be an object JSON schema with "
                "'additionalProperties': False."
            )
        self._tools[name] = _RegisteredTool(definition=definition, handler=handler)

    def definitions(self) -> tuple[ToolDefinition, ...]:
        """Return the registered ``ToolDefinition`` objects in registration order."""
        return tuple(entry.definition for entry in self._tools.values())

    def get(self, name: str) -> ToolDefinition | None:
        """Look up a registered tool definition by name."""
        if not isinstance(name, str):
            return None
        entry = self._tools.get(name)
        return entry.definition if entry is not None else None

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def validate_arguments(self, name: str, raw_arguments: str) -> dict[str, Any]:
        """Parse and validate raw JSON arguments for a registered tool.

        Raises:
            ToolError: For unknown tools, oversized payloads, malformed JSON,
                non-finite numbers, unexpected arguments or invalid types.
        """
        entry = self._tools.get(name) if isinstance(name, str) else None
        if entry is None:
            raise ToolError(
                "UNKNOWN_TOOL",
                f"Tool '{sanitize_text(name, max_length=64)}' is not available.",
            )

        if not isinstance(raw_arguments, str):
            raise ToolError("MALFORMED_JSON", "Tool arguments must be a JSON string.")
        if len(raw_arguments.encode("utf-8")) > self.config.max_argument_payload_bytes:
            raise ToolError(
                "ARGUMENT_TOO_LARGE",
                "Tool arguments exceed the maximum allowed payload size.",
            )

        def _reject_constant(value: str) -> Any:
            raise ValueError(f"Non-finite JSON constant is not allowed: {value}")

        try:
            parsed = json.loads(raw_arguments, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            raise ToolError("MALFORMED_JSON", "Tool arguments are not valid JSON.") from None

        if not isinstance(parsed, dict):
            raise ToolError("INVALID_ARGUMENTS", "Tool arguments must be a JSON object.")

        _validate_json_tree(parsed, depth=1, path="arguments")
        validation_schema = entry.definition.validation_parameters or entry.definition.parameters
        _validate_against_schema(parsed, validation_schema, path="arguments")
        return dict(parsed)

    def execute(self, tool_call: ToolCall, context: AnalysisContext, /) -> ToolResult:
        """Validate and execute one ``ToolCall`` against a trusted ``AnalysisContext``.

        The result always preserves ``tool_call.id``, including on failures.
        Unexpected exceptions are mapped to generic controlled errors so no
        internal traceback, file path or credential can reach the model.
        """
        started = time.perf_counter()
        call_id = (
            sanitize_text(tool_call.id, max_length=256)
            if isinstance(tool_call, ToolCall) and isinstance(tool_call.id, str)
            else ""
        )
        name = tool_call.name if isinstance(tool_call, ToolCall) else ""
        tool_name = sanitize_text(name, max_length=128) if isinstance(name, str) else ""

        try:
            if not isinstance(tool_call, ToolCall):
                raise ToolError("INVALID_ARGUMENTS", "A structured ToolCall is required.")
            if not isinstance(context, AnalysisContext):
                raise ToolError("INTERNAL_ERROR", "A valid analysis context is required.")
            if not call_id:
                raise ToolError("INVALID_ARGUMENTS", "Tool call id must be a non-empty string.")

            args = self.validate_arguments(tool_call.name, tool_call.arguments)
            entry = self._tools[tool_call.name]
            outcome = entry.handler(args, context)
            if not isinstance(outcome, ToolExecutionData):
                raise ToolError("TOOL_FAILED", "Tool returned an invalid internal result.")

            warnings = _bounded_warnings(outcome.warnings)
            return ToolResult(
                tool_call_id=call_id,
                tool_name=tool_call.name,
                success=True,
                data=outcome.data,
                warnings=warnings,
                duration=max(0.0, time.perf_counter() - started),
                artifact_refs=outcome.artifact_refs,
                output_budget_bytes=self.config.output_budget_bytes,
            )
        except ToolError as exc:
            return ToolResult(
                tool_call_id=call_id,
                tool_name=tool_name,
                success=False,
                error=exc.to_dict(),
                duration=max(0.0, time.perf_counter() - started),
                output_budget_bytes=self.config.output_budget_bytes,
            )
        except Exception:  # noqa: BLE001 - controlled boundary, never leak tracebacks
            return ToolResult(
                tool_call_id=call_id,
                tool_name=tool_name,
                success=False,
                error={"code": "INTERNAL_ERROR", "message": "Tool execution failed."},
                duration=max(0.0, time.perf_counter() - started),
                output_budget_bytes=self.config.output_budget_bytes,
            )


def _bounded_warnings(warnings: Sequence[object]) -> tuple[str, ...]:
    from ..tool_schemas import MAX_WARNINGS

    result = tuple(
        sanitize_text(item, max_length=400)
        for item in list(warnings)[:MAX_WARNINGS]
        if item is not None
    )
    if len(warnings) > MAX_WARNINGS:
        result += (f"Omitted {len(warnings) - MAX_WARNINGS} additional warning(s).",)
    return result


def _validate_json_tree(value: Any, *, depth: int, path: str) -> None:
    if depth > MAX_ARGUMENT_DEPTH:
        raise ToolError("INVALID_ARGUMENTS", "Tool arguments are nested too deeply.")
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        if abs(value) > 10**18:
            raise ToolError("INVALID_ARGUMENT_VALUE", f"{path} contains an out-of-range integer.")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ToolError("INVALID_ARGUMENT_VALUE", f"{path} contains a non-finite number.")
        return
    if isinstance(value, list):
        if len(value) > MAX_COLLECTION_ITEMS:
            raise ToolError("ARGUMENT_TOO_LARGE", f"{path} contains too many items.")
        for index, item in enumerate(value):
            _validate_json_tree(item, depth=depth + 1, path=f"{path}[{index}]")
        return
    if isinstance(value, dict):
        if len(value) > MAX_COLLECTION_ITEMS:
            raise ToolError("ARGUMENT_TOO_LARGE", f"{path} contains too many fields.")
        for key, item in value.items():
            if not isinstance(key, str) or len(key) > MAX_COLLECTION_KEY_LENGTH:
                raise ToolError("INVALID_ARGUMENTS", f"{path} contains an invalid field name.")
            _validate_json_tree(item, depth=depth + 1, path=f"{path}.{key}")
        return
    raise ToolError("INVALID_ARGUMENTS", f"{path} contains an unsupported JSON value.")


_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


def _matches_type(value: Any, expected: str) -> bool:
    types = _JSON_TYPES.get(expected)
    if types is None:
        return True
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and (not isinstance(value, float) or math.isfinite(value))
        )
    return isinstance(value, types)


def _validate_against_schema(value: dict[str, Any], schema: Mapping[str, Any], *, path: str) -> None:
    """Validate a JSON object against the small JSON Schema subset used by tools."""
    if schema.get("type") != "object":
        raise ToolError("INTERNAL_ERROR", "Tool schema must describe an object.")

    properties = schema.get("properties", {})
    if not isinstance(properties, Mapping):
        raise ToolError("INTERNAL_ERROR", "Tool schema properties are invalid.")
    required = schema.get("required", [])
    if not isinstance(required, (list, tuple)):
        raise ToolError("INTERNAL_ERROR", "Tool schema required list is invalid.")

    missing = sorted(str(field) for field in required if field not in value)
    if missing:
        raise ToolError("MISSING_ARGUMENT", f"Missing required argument(s): {', '.join(missing)}.")

    unexpected = sorted(set(value) - set(properties))
    if unexpected and schema.get("additionalProperties", False) is False:
        raise ToolError(
            "UNEXPECTED_ARGUMENT",
            f"Unexpected argument(s): {', '.join(unexpected)}.",
        )

    for key, item in value.items():
        if key not in properties:
            continue
        prop = properties[key]
        if not isinstance(prop, Mapping):
            continue
        _validate_value(item, prop, path=f"{path}.{key}")


def _validate_value(value: Any, schema: Mapping[str, Any], *, path: str) -> None:
    expected = schema.get("type")
    if expected is not None:
        allowed = (expected,) if isinstance(expected, str) else tuple(expected)
        if not any(_matches_type(value, item) for item in allowed):
            raise ToolError(
                "INVALID_ARGUMENT_TYPE",
                f"{path} must be of type {' or '.join(str(t) for t in allowed)}.",
            )
    if "enum" in schema and isinstance(schema["enum"], (list, tuple)):
        if value not in schema["enum"]:
            raise ToolError(
                "INVALID_ARGUMENT_VALUE",
                f"{path} must be one of: {', '.join(str(v) for v in schema['enum'])}.",
            )
    if isinstance(value, str):
        if isinstance(schema.get("minLength"), int) and len(value) < schema["minLength"]:
            raise ToolError("INVALID_ARGUMENT_VALUE", f"{path} is too short.")
        if isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
            raise ToolError("INVALID_ARGUMENT_VALUE", f"{path} is too long.")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(schema.get("minimum"), (int, float)) and value < schema["minimum"]:
            raise ToolError("INVALID_ARGUMENT_VALUE", f"{path} is below the minimum.")
        if isinstance(schema.get("maximum"), (int, float)) and value > schema["maximum"]:
            raise ToolError("INVALID_ARGUMENT_VALUE", f"{path} is above the maximum.")
    if isinstance(value, list):
        if isinstance(schema.get("minItems"), int) and len(value) < schema["minItems"]:
            raise ToolError("INVALID_ARGUMENT_VALUE", f"{path} requires more items.")
        if isinstance(schema.get("maxItems"), int) and len(value) > schema["maxItems"]:
            raise ToolError("INVALID_ARGUMENT_VALUE", f"{path} has too many items.")
        items_schema = schema.get("items")
        if isinstance(items_schema, Mapping):
            for index, item in enumerate(value):
                _validate_value(item, items_schema, path=f"{path}[{index}]")
    if isinstance(value, dict) and isinstance(schema.get("properties"), Mapping):
        # Nullable object schemas declare type=["object", "null"], but a dict
        # value is definitively an object here.
        _validate_against_schema(
            value,
            {**schema, "type": "object"},
            path=path,
        )


def positive_int(value: Any, name: str) -> int:
    """Validate a trusted configuration integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value
