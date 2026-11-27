import asyncio
import json
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from urouter_inference import (
    APIError,
    AsyncURouter,
    Model,
    ToolDecision,
    URouter,
    resolve_tool_call,
)

SCENARIOS = json.loads((Path(__file__).parents[1] / "contract/v1/scenarios.json").read_text())[
    "scenarios"
]


class Chunks(httpx.SyncByteStream, httpx.AsyncByteStream):
    """Single-byte reads split CRLF pairs and the Unicode character in the tool arguments."""

    def __init__(self, data):
        self.data = data.replace("\n", "\r\n").encode()

    def __iter__(self):
        for byte in self.data:
            yield bytes([byte])

    async def __aiter__(self):
        for chunk in self:
            yield chunk


def replay(name):
    exchanges = iter(SCENARIOS[name])

    def handler(request):
        expected = next(exchanges)
        req, resp = expected["request"], expected["response"]
        assert request.method == req["method"]
        assert request.url.raw_path.decode() == req["path"]
        assert request.headers["authorization"] == "Bearer test-only"
        for key, value in req.get("headers", {}).items():
            assert request.headers[key] == value
        if "json" in req:
            assert json.loads(request.content) == req["json"]
        if "sse" in resp:
            return httpx.Response(
                resp["status"], headers=resp["headers"], stream=Chunks(resp["sse"])
            )
        return httpx.Response(resp["status"], headers=resp["headers"], json=resp["json"])

    return httpx.MockTransport(handler), exchanges


def test_pricing_keeps_subcent_rates_and_missing_holds():
    transport, exchanges = replay("catalog")
    with URouter(api_key="test-only", transport=transport) as client:
        catalog = client.models.list(max_tokens=64)
    text, video = catalog.data
    assert isinstance(text, Model)
    assert Decimal(text.urouter.rates["input_token"].usd) * 10**6 == Decimal("0.123456789012")
    assert text.urouter.required_credit.output_tokens == 64
    assert video.urouter.required_credit is None
    assert next(exchanges, None) is None


def test_streamed_tool_result_feeds_the_original_saved_call():
    async def run():
        transport, exchanges = replay("responses_tool")
        async with AsyncURouter(api_key="test-only", transport=transport) as client:
            tool = {
                "type": "function",
                "name": "look_up_price",
                "parameters": {
                    "type": "object",
                    "properties": {"item": {"type": "string"}},
                    "required": ["item"],
                    "additionalProperties": False,
                },
                "strict": True,
            }
            async with client.responses.stream(
                model="example-text",
                input="What is the price of café?",
                tools=[tool],
                max_output_tokens=64,
                store=True,
                idempotency_key="example-price-lookup",
            ) as events:
                fragments = []
                async for event in events:
                    if event.type == "response.function_call_arguments.delta":
                        fragments.append(event.delta)
                    if event.type == "response.completed":
                        saved = event.response
            (call,) = saved.function_calls
            assert json.loads("".join(fragments)) == {"item": "café"}
            assert "".join(fragments) == call.arguments
            assert saved.http_request_id == "req_00000000000040008000000000000001"
            prices = {"café": "2.40"}
            result = resolve_tool_call(
                call,
                review=lambda call, args: ToolDecision.approve(),
                handlers={
                    "look_up_price": lambda args: {"currency": "USD", "price": prices[args["item"]]}
                },
            )
            reply = await client.responses.create(
                model=saved.model,
                previous_response_id=saved.id,
                input=[result],
                max_output_tokens=64,
                idempotency_key="example-price-answer",
            )
        assert reply.output_text == "The café costs $2.40."
        assert next(exchanges, None) is None

    asyncio.run(run())


def test_recover_ambiguous_operation_without_submitting_it_again():
    transport, exchanges = replay("billing_recovery")
    with URouter(api_key="test-only", transport=transport) as client:
        with pytest.raises(APIError) as caught:
            client.chat.completions.create(
                model="example-text",
                messages=[{"role": "user", "content": "Say hello."}],
                max_tokens=64,
                idempotency_key="example-greeting",
            )
        error = caught.value
        assert (error.status_code, error.code) == (409, "outcome_unknown")
        status = client.requests.retrieve(error.request_id)
    assert status.financial_state == "held"
    assert Decimal(status.reserved_usd) > 0
    assert status.settled_usd is None
    assert next(exchanges, None) is None
