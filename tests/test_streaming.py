import httpx
import pytest

from urouter_inference import APIError, ProtocolError, TransportError, URouter


class Disconnect(httpx.SyncByteStream):
    def __init__(self):
        self.closed = False

    def __iter__(self):
        yield b'data: {"type":"response.output_text.delta","delta":"hello"}\n\n'
        raise httpx.ReadError("peer disconnected")

    def close(self):
        self.closed = True


def test_early_close_releases_stream_without_consuming_remainder():
    body = Disconnect()
    transport = httpx.MockTransport(lambda req: httpx.Response(200, stream=body))
    with URouter(transport=transport) as client:
        with client.responses.stream(model="m", input="test") as events:
            assert next(events).delta == "hello"
        assert body.closed


def test_network_disconnect_retains_accepted_request_id():
    body = Disconnect()
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, headers={"x-request-id": "req_accepted"}, stream=body)
    )
    with URouter(transport=transport) as client:
        with client.responses.stream(model="m", input="test") as events:
            assert next(events).delta == "hello"
            with pytest.raises(TransportError) as caught:
                next(events)
    assert caught.value.request_id == "req_accepted" and body.closed


@pytest.mark.parametrize(
    "data,error",
    [
        ('data: {"type":"response.output_text.delta","delta":"partial"}\n\n', ProtocolError),
        ('data: {"type":"response.completed"}\n\n', ProtocolError),
        (
            'event: error\ndata: {"code":"outcome_unknown",\ndata: "message":"Check the request."}\n\n',
            APIError,
        ),
    ],
)
def test_stream_protocol_failures_preserve_recovery_id(data, error):
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, content=data, headers={"x-request-id": "req_accepted"})
    )
    with URouter(transport=transport) as client:
        with pytest.raises(error) as caught:
            with client.responses.stream(model="m", input="test") as events:
                list(events)
    assert caught.value.request_id == "req_accepted"
    if isinstance(caught.value, APIError):
        assert caught.value.code == "outcome_unknown"


def test_stream_handles_unicode_line_separator_inside_text_and_terminal_incomplete():
    data = (
        '\ufeff: heartbeat\r\n\r\nevent: response.output_text.delta\rdata: {"delta":"a\u2028b"}\r\r'
        + (
            'event: response.incomplete\ndata: {"response":{"id":"resp_x","model":"m","status":"incomplete",'
            '"output":[],"incomplete_details":{"reason":"max_output_tokens"}}}\n\n'
        )
    )
    transport = httpx.MockTransport(lambda req: httpx.Response(200, content=data.encode()))
    with URouter(transport=transport) as client:
        with client.responses.stream(model="m", input="test") as events:
            text, end = events
    assert text.delta == "a\u2028b"
    assert end.response.incomplete_details.reason == "max_output_tokens"
