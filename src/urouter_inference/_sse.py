"""Incremental UTF-8 SSE framing with LF, CR and CRLF support."""

from __future__ import annotations

import codecs
import json
import re
from collections.abc import AsyncIterator, Iterator
from typing import Any, NamedTuple

import httpx

from ._http import async_read_chunks, parse_model, read_chunks
from .errors import APIError, ProtocolError
from .types import ErrorDetail, StreamEvent

_TERMINAL = {"response.completed", "response.incomplete", "response.failed"}
_NEWLINE = re.compile(r"[\r\n]")


class Frame(NamedTuple):
    name: str
    data: str


class _Decoder:
    def __init__(self, response: httpx.Response) -> None:
        self.request_id = response.headers.get("x-request-id")
        self.decoder = codecs.getincrementaldecoder("utf-8-sig")()
        self.name = ""
        self.data: list[str] = []
        self.partial: list[str] = []
        self.cr = False

    def feed(self, chunk: bytes) -> Iterator[Frame]:
        try:
            text = self.decoder.decode(chunk)
        except UnicodeDecodeError as exc:
            raise ProtocolError(
                "Invalid UTF-8 in event stream.", request_id=self.request_id
            ) from exc
        start = 0
        for match in _NEWLINE.finditer(text):
            end = match.start()
            if not (self.cr and start == end and text[end] == "\n"):
                self.partial.append(text[start:end])
                line = "".join(self.partial)
                self.partial.clear()
                event = self.line(line)
                if event is not None:
                    yield event
            self.cr = text[end] == "\r"
            start = end + 1
        if text[start:]:
            self.cr = False
            self.partial.append(text[start:])

    def line(self, value: str) -> Frame | None:
        if value:
            field, _, data = value.partition(":")
            data = data.removeprefix(" ")
            if field == "data":
                self.data.append(data)
            elif field == "event":
                self.name = data
            return None
        name, self.name = self.name, ""
        if not self.data:
            return None
        data = "\n".join(self.data)
        self.data.clear()
        return Frame(name, data)


def frames(response: httpx.Response) -> Iterator[Frame]:
    decoder = _Decoder(response)
    for chunk in read_chunks(response):
        yield from decoder.feed(chunk)


async def async_frames(response: httpx.Response) -> AsyncIterator[Frame]:
    decoder = _Decoder(response)
    async for chunk in async_read_chunks(response):
        for frame in decoder.feed(chunk):
            yield frame


def json_object(data: str, request_id: str | None) -> dict[str, Any]:
    try:
        item = json.loads(data)
    except ValueError as exc:
        raise ProtocolError("Invalid JSON in event stream.", request_id=request_id) from exc
    if not isinstance(item, dict):
        raise ProtocolError("Expected an event object.", request_id=request_id)
    return item


def _response_event(frame: Frame, response: httpx.Response) -> StreamEvent:
    request_id = response.headers.get("x-request-id")
    item = json_object(frame.data, request_id)
    if frame.name:
        item.setdefault("type", frame.name)
    event = parse_model(StreamEvent, item, request_id)
    if event.type == "error":
        detail = ErrorDetail(
            message=event.message or "The stream failed.", code=event.code, param=event.param
        )
        raise APIError(detail, status_code=response.status_code, headers=response.headers)
    if event.type in _TERMINAL and event.response is None:
        raise ProtocolError("Missing terminal response snapshot.", request_id=request_id)
    if event.response is not None:
        event.response._request_id = request_id
    return event


def events(response: httpx.Response) -> Iterator[StreamEvent]:
    for frame in frames(response):
        event = _response_event(frame, response)
        yield event
        if event.type in _TERMINAL:
            return
    raise ProtocolError(
        "The event stream ended before a terminal response.",
        request_id=response.headers.get("x-request-id"),
    )


async def async_events(response: httpx.Response) -> AsyncIterator[StreamEvent]:
    async for frame in async_frames(response):
        event = _response_event(frame, response)
        yield event
        if event.type in _TERMINAL:
            return
    raise ProtocolError(
        "The event stream ended before a terminal response.",
        request_id=response.headers.get("x-request-id"),
    )
