"""Text, model discovery and request recovery resources."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Literal

from pydantic import Field
from typing_extensions import Required, TypedDict, Unpack

from ._http import AsyncTransport, Transport, operation_headers, segment
from ._sse import async_events, events
from .chat_stream import (
    ChatCompletionChunk,
    ChatStreamOptions,
    async_chat_chunks,
    chat_chunks,
    chat_payload,
)
from .types import (
    APIModel,
    CatalogPage,
    RequestStatus,
    Response,
    ResponseDeletion,
    ResponseParams,
    StreamEvent,
)


class CatalogQuery(TypedDict, total=False):
    max_tokens: int
    kind: Literal["text", "image", "video", "audio"]
    n: int
    size: str
    duration_seconds: int
    characters: int
    source_image: bool
    voice: str
    response_format: str
    limit: int
    after: str


class KeyInfo(APIModel):
    name: str
    prefix: str
    models: list[str] = Field(default_factory=list)
    operations: list[str] = Field(default_factory=list)
    expires_at: str | None = None


class ChatParams(TypedDict, total=False):
    model: Required[str]
    messages: Required[list[dict[str, Any]]]
    max_tokens: int
    max_completion_tokens: int
    temperature: float
    top_p: float
    frequency_penalty: float
    presence_penalty: float
    stop: str | list[str]
    reasoning_effort: str
    response_format: dict[str, Any]
    tools: list[dict[str, Any]]
    tool_choice: str | dict[str, Any]
    parallel_tool_calls: bool
    n: Literal[1]


class ChatFunction(APIModel):
    name: str
    arguments: str


class ChatToolCall(APIModel):
    id: str
    type: Literal["function"]
    function: ChatFunction


class ChatMessage(APIModel):
    role: str
    content: str | None = None
    reasoning_content: str | None = None
    refusal: str | None = None
    tool_calls: list[ChatToolCall] | None = None


class ChatChoice(APIModel):
    index: int
    finish_reason: str | None = None
    message: ChatMessage


class ChatUsage(APIModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletion(APIModel):
    id: str
    model: str
    choices: list[ChatChoice]
    usage: ChatUsage | None = None


class Models:
    def __init__(self, transport: Transport) -> None:
        self._t = transport

    def list(self, **query: Unpack[CatalogQuery]) -> CatalogPage:
        return self._t.model(CatalogPage, "GET", "/models", params=query)


class AsyncModels:
    def __init__(self, transport: AsyncTransport) -> None:
        self._t = transport

    async def list(self, **query: Unpack[CatalogQuery]) -> CatalogPage:
        return await self._t.model(CatalogPage, "GET", "/models", params=query)


class Key:
    def __init__(self, transport: Transport) -> None:
        self._t = transport

    def retrieve(self) -> KeyInfo:
        return self._t.model(KeyInfo, "GET", "/key")


class AsyncKey:
    def __init__(self, transport: AsyncTransport) -> None:
        self._t = transport

    async def retrieve(self) -> KeyInfo:
        return await self._t.model(KeyInfo, "GET", "/key")


class Requests:
    def __init__(self, transport: Transport) -> None:
        self._t = transport

    def retrieve(self, request_id: str) -> RequestStatus:
        return self._t.model(RequestStatus, "GET", "/requests/" + segment(request_id))


class AsyncRequests:
    def __init__(self, transport: AsyncTransport) -> None:
        self._t = transport

    async def retrieve(self, request_id: str) -> RequestStatus:
        return await self._t.model(RequestStatus, "GET", "/requests/" + segment(request_id))


def _payload(params: Mapping[str, Any], streaming: bool = False) -> Mapping[str, Any]:
    if "stream" in params:
        raise ValueError("Choose responses.create() for JSON or responses.stream() for events.")
    return {**params, "stream": True} if streaming else params


class Responses:
    def __init__(self, transport: Transport) -> None:
        self._t = transport

    def create(
        self,
        *,
        idempotency_key: str | None = None,
        price_quote: str | None = None,
        **params: Unpack[ResponseParams],
    ) -> Response:
        return self._t.model(
            Response,
            "POST",
            "/responses",
            body=_payload(params),
            headers=operation_headers(idempotency_key, price_quote),
        )

    @contextmanager
    def stream(
        self,
        *,
        idempotency_key: str | None = None,
        price_quote: str | None = None,
        **params: Unpack[ResponseParams],
    ) -> Iterator[Iterator[StreamEvent]]:
        headers = {**operation_headers(idempotency_key, price_quote), "Accept": "text/event-stream"}
        with self._t.stream(
            "POST", "/responses", body=_payload(params, True), headers=headers
        ) as response:
            yield events(response)

    def retrieve(self, response_id: str) -> Response:
        return self._t.model(Response, "GET", "/responses/" + segment(response_id))

    def delete(self, response_id: str) -> ResponseDeletion:
        return self._t.model(ResponseDeletion, "DELETE", "/responses/" + segment(response_id))


class AsyncResponses:
    def __init__(self, transport: AsyncTransport) -> None:
        self._t = transport

    async def create(
        self,
        *,
        idempotency_key: str | None = None,
        price_quote: str | None = None,
        **params: Unpack[ResponseParams],
    ) -> Response:
        return await self._t.model(
            Response,
            "POST",
            "/responses",
            body=_payload(params),
            headers=operation_headers(idempotency_key, price_quote),
        )

    @asynccontextmanager
    async def stream(
        self,
        *,
        idempotency_key: str | None = None,
        price_quote: str | None = None,
        **params: Unpack[ResponseParams],
    ) -> AsyncIterator[AsyncIterator[StreamEvent]]:
        headers = {**operation_headers(idempotency_key, price_quote), "Accept": "text/event-stream"}
        async with self._t.stream(
            "POST", "/responses", body=_payload(params, True), headers=headers
        ) as response:
            yield async_events(response)

    async def retrieve(self, response_id: str) -> Response:
        return await self._t.model(Response, "GET", "/responses/" + segment(response_id))

    async def delete(self, response_id: str) -> ResponseDeletion:
        return await self._t.model(ResponseDeletion, "DELETE", "/responses/" + segment(response_id))


class ChatCompletions:
    def __init__(self, transport: Transport) -> None:
        self._t = transport

    def create(
        self,
        *,
        idempotency_key: str | None = None,
        price_quote: str | None = None,
        **params: Unpack[ChatParams],
    ) -> ChatCompletion:
        return self._t.model(
            ChatCompletion,
            "POST",
            "/chat/completions",
            body=chat_payload(params),
            headers=operation_headers(idempotency_key, price_quote),
        )

    @contextmanager
    def stream(
        self,
        *,
        stream_options: ChatStreamOptions | None = None,
        idempotency_key: str | None = None,
        price_quote: str | None = None,
        **params: Unpack[ChatParams],
    ) -> Iterator[Iterator[ChatCompletionChunk]]:
        headers = {**operation_headers(idempotency_key, price_quote), "Accept": "text/event-stream"}
        body = chat_payload(params, streaming=True, stream_options=stream_options)
        with self._t.stream("POST", "/chat/completions", body=body, headers=headers) as response:
            yield chat_chunks(response)


class AsyncChatCompletions:
    def __init__(self, transport: AsyncTransport) -> None:
        self._t = transport

    async def create(
        self,
        *,
        idempotency_key: str | None = None,
        price_quote: str | None = None,
        **params: Unpack[ChatParams],
    ) -> ChatCompletion:
        return await self._t.model(
            ChatCompletion,
            "POST",
            "/chat/completions",
            body=chat_payload(params),
            headers=operation_headers(idempotency_key, price_quote),
        )

    @asynccontextmanager
    async def stream(
        self,
        *,
        stream_options: ChatStreamOptions | None = None,
        idempotency_key: str | None = None,
        price_quote: str | None = None,
        **params: Unpack[ChatParams],
    ) -> AsyncIterator[AsyncIterator[ChatCompletionChunk]]:
        headers = {**operation_headers(idempotency_key, price_quote), "Accept": "text/event-stream"}
        body = chat_payload(params, streaming=True, stream_options=stream_options)
        async with self._t.stream(
            "POST", "/chat/completions", body=body, headers=headers
        ) as response:
            yield async_chat_chunks(response)
