import asyncio
import json

import httpx
import pytest

from urouter_inference import APIError, AsyncURouter, ProtocolError, URouter


def frame(choices, **extra):
    chunk = {
        "id": "chatcmpl_test",
        "object": "chat.completion.chunk",
        "created": 123,
        "model": "demo",
        "choices": choices,
        **extra,
    }
    return ("data: " + json.dumps(chunk, ensure_ascii=False) + "\r\n\r\n").encode()


def choice(delta, finish_reason=None):
    return [{"index": 0, "delta": delta, "finish_reason": finish_reason}]


class FragmentedReply(httpx.SyncByteStream):
    def __init__(self):
        self.closed = False

    def __iter__(self):
        start = frame(choice({"content": "Café", "role": "assistant"}))
        split = start.index("é".encode()) + 1
        yield b": keep-alive\r\n\r\n" + start[:split]
        yield start[split:]
        yield frame(
            choice(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"q":'},
                        }
                    ]
                }
            )
        )
        yield frame(
            choice(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "function": {"arguments": '"value"}'},
                        }
                    ]
                },
                "tool_calls",
            )
        )
        yield frame(
            [],
            usage={
                "prompt_tokens": 5,
                "completion_tokens": 4,
                "total_tokens": 9,
                "completion_tokens_details": {"reasoning_tokens": 1},
            },
        )
        yield b"data: [DO"
        yield b"NE]\r"
        yield b"\n\r\n"
        raise AssertionError("The client consumed bytes after the completed stream.")

    def close(self):
        self.closed = True


def test_client_receives_tool_fragments_and_final_usage_before_done():
    reply = FragmentedReply()
    messages = [{"role": "user", "content": "test"}]

    def serve(request):
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["messages"] == messages and body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        assert request.headers["Idempotency-Key"] == "conversation-turn"
        assert request.headers["X-Price-Quote"] == "quote-1"
        return httpx.Response(200, stream=reply, headers={"x-request-id": "req_accepted"})

    with URouter(transport=httpx.MockTransport(serve)) as client:
        with client.chat.completions.stream(
            model="demo",
            messages=messages,
            stream_options={"include_usage": True},
            idempotency_key="conversation-turn",
            price_quote="quote-1",
        ) as chunks:
            text, first, second, final = chunks
    assert text.choices[0].delta.content == "Café"
    assert text.http_request_id == "req_accepted"
    opened, continuation = (
        first.choices[0].delta.tool_calls[0],
        second.choices[0].delta.tool_calls[0],
    )
    assert opened.id == "call_1" and opened.index == continuation.index
    assert json.loads(opened.function.arguments + continuation.function.arguments) == {"q": "value"}
    assert second.choices[0].finish_reason == "tool_calls"
    assert not final.choices and final.usage.total_tokens == 9
    assert final.usage.completion_tokens_details.reasoning_tokens == 1
    assert reply.closed


def test_finish_reason_without_done_is_incomplete():
    partial = frame(choice({"content": "partial"}, "stop"))
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, headers={"x-request-id": "req_accepted"}, content=partial
        )
    )
    with URouter(transport=transport) as client:
        with client.chat.completions.stream(model="demo", messages=[]) as chunks:
            assert next(chunks).choices[0].delta.content == "partial"
            with pytest.raises(ProtocolError, match="DONE") as caught:
                next(chunks)
    assert caught.value.request_id == "req_accepted"


def test_async_in_stream_error_after_partial_output_preserves_request_id():
    seen = []
    failure = (
        b'data: {"error":{"code":"outcome_unknown","message":"Recover the original request."}}\n\n'
    )
    payload = frame(choice({"reasoning_content": "checking"})) + failure

    def serve(request):
        seen.append(request)
        assert "stream_options" not in json.loads(request.content)
        return httpx.Response(200, content=payload, headers={"x-request-id": "req_recover"})

    async def run():
        async with AsyncURouter(transport=httpx.MockTransport(serve)) as client:
            with pytest.raises(APIError) as caught:
                async with client.chat.completions.stream(model="demo", messages=[]) as chunks:
                    outputs = []
                    async for chunk in chunks:
                        outputs.append(chunk.choices[0].delta.reasoning_content)
        assert outputs == ["checking"]
        assert caught.value.request_id == "req_recover"
        assert caught.value.code == "outcome_unknown"
        assert caught.value.status_code == 200

    asyncio.run(run())
    assert len(seen) == 1
