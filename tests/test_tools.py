import json

import pytest

from urouter_inference import FunctionCall, ToolDecision, resolve_tool_call


def call(**fields):
    params = {
        "type": "function_call",
        "name": "convert",
        "call_id": "call_1",
        "arguments": '{"value":100}',
    }
    return FunctionCall.model_validate({**params, **fields})


def test_review_can_replace_arguments_or_decline_without_execution():
    seen = []

    def convert(args):
        seen.append(args["value"])
        return {"converted": args["value"] * 2}

    handlers = {"convert": convert}
    result = resolve_tool_call(
        call(), handlers=handlers, review=lambda c, a: ToolDecision.edit({"value": 7})
    )
    cancelled = resolve_tool_call(
        call(), handlers=handlers, review=lambda c, a: ToolDecision.cancel()
    )
    assert json.loads(result["output"]) == {"converted": 14} and result["call_id"] == "call_1"
    assert json.loads(cancelled["output"])["status"] == "cancelled"
    assert seen == [7]


@pytest.mark.parametrize(
    "changes", [{"namespace": "unknown"}, {"status": "in_progress"}, {"arguments": "[]"}]
)
def test_unregistered_incomplete_and_invalid_calls_never_execute(changes):
    with pytest.raises(ValueError):
        resolve_tool_call(
            call(**changes),
            handlers={"convert": lambda args: pytest.fail("executed")},
            review=lambda c, a: ToolDecision.approve(),
        )
