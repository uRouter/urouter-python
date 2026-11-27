"""Two paid turns with a client-reviewed local function and a stored continuation."""

import os
from uuid import uuid4

from urouter_inference import FunctionCall, ToolDecision, URouter, resolve_tool_call
from urouter_inference.types import FunctionTool

STOCK = {"notebook": 8, "pencil": 21}
LOOKUP: FunctionTool = {
    "type": "function",
    "name": "lookup_stock",
    "description": "Look up local stock for one item.",
    "parameters": {
        "type": "object",
        "properties": {"item": {"type": "string", "enum": list(STOCK)}},
        "required": ["item"],
        "additionalProperties": False,
    },
}


def review(call: FunctionCall, args: dict) -> ToolDecision:
    print(f"Review {call.name} with {args!r}")
    answer = input("Approve, edit or cancel? [a/e/c] ").strip().lower()
    if answer == "a":
        return ToolDecision.approve()
    if answer == "e":
        return ToolDecision.edit({"item": input("Choose notebook or pencil: ").strip()})
    return ToolDecision.cancel()


def lookup(args: dict) -> str:
    item = args.get("item")
    if len(args) != 1 or not isinstance(item, str) or item not in STOCK:
        return "Unknown stock item."
    return f"{item}: {STOCK[item]} units"


def operation_key() -> str:
    key = str(uuid4())
    print(f"Idempotency-Key {key}", flush=True)
    return key


def main() -> None:
    model = os.environ["UROUTER_MODEL"]
    with URouter() as client:
        first = client.responses.create(
            model=model,
            input="How many notebooks are in stock?",
            tools=[LOOKUP],
            tool_choice={"type": "function", "name": "lookup_stock"},
            max_output_tokens=128,
            store=True,
            idempotency_key=operation_key(),
        )
        print(f"Request {first.http_request_id}")
        try:
            if first.status != "completed" or not first.function_calls:
                raise SystemExit(f"No completed tool call in response {first.id}")
            results = [
                resolve_tool_call(call, handlers={"lookup_stock": lookup}, review=review)
                for call in first.function_calls
            ]
            answer = client.responses.create(
                model=model,
                previous_response_id=first.id,
                input=results,
                max_output_tokens=128,
                idempotency_key=operation_key(),
            )
            print(f"Request {answer.http_request_id}\n{answer.output_text}")
        finally:
            client.responses.delete(first.id)


if __name__ == "__main__":
    main()
