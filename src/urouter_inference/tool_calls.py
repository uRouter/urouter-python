"""Explicit, client-owned review and dispatch of completed function calls."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from .types import FunctionCall, FunctionCallOutput


@dataclass(frozen=True)
class ToolDecision:
    action: Literal["approve", "edit", "cancel"]
    arguments: dict[str, Any] | None = None

    @classmethod
    def approve(cls) -> ToolDecision:
        return cls("approve")

    @classmethod
    def edit(cls, arguments: dict[str, Any]) -> ToolDecision:
        return cls("edit", arguments)

    @classmethod
    def cancel(cls) -> ToolDecision:
        return cls("cancel")


def resolve_tool_call(
    call: FunctionCall,
    *,
    handlers: Mapping[str | tuple[str, str], Callable[[dict[str, Any]], Any]],
    review: Callable[[FunctionCall, dict[str, Any]], ToolDecision],
) -> FunctionCallOutput:
    """Return one output for a completed call after the application's decision.

    Register namespaced tools with a (namespace, name) key. Handlers validate
    the selected arguments and return text or a JSON-serializable result.
    """
    if call.status not in {None, "completed"}:
        raise ValueError("Only completed function calls can be reviewed.")
    address = (call.namespace, call.name) if call.namespace is not None else call.name
    if address not in handlers:
        raise ValueError("The requested function has no registered handler.")
    arguments = json.loads(call.arguments)
    if not isinstance(arguments, dict):
        raise ValueError("Function arguments must be a JSON object.")
    decision = review(call, arguments)
    if decision.action == "cancel":
        result = {"status": "cancelled"}
    elif decision.action == "approve":
        result = handlers[address](arguments)
    elif decision.action == "edit" and isinstance(decision.arguments, dict):
        result = handlers[address](decision.arguments)
    else:
        raise ValueError("Expected approval, cancellation, or edited arguments.")
    output = (
        result
        if isinstance(result, str)
        else json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    )
    return {"type": "function_call_output", "call_id": call.call_id, "output": output}
