"""OpenAI-compatible Chat Completions stream chunks."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any, Literal

import httpx
from typing_extensions import TypedDict

from ._http import parse_model
from ._sse import Frame, async_frames, frames, json_object
from .errors import APIError, ProtocolError
from .types import APIModel, ErrorDetail, InputTokenDetails, OutputTokenDetails


class ChatStreamOptions(TypedDict, total=False):
    include_usage: bool


class FunctionDelta(APIModel):
    name: str | None = None
    arguments: str | None = None


class ToolCallDelta(APIModel):
    index: int
    id: str | None = None
    type: str | None = None
    function: FunctionDelta | None = None


class ChatDelta(APIModel):
    role: str | None = None
    content: str | None = None
    reasoning_content: str | None = None
    refusal: str | None = None
    tool_calls: list[ToolCallDelta] | None = None


class ChunkChoice(APIModel):
    index: int
    delta: ChatDelta
    finish_reason: str | None = None


class ChunkUsage(APIModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_tokens_details: InputTokenDetails | None = None
    completion_tokens_details: OutputTokenDetails | None = None


class ChatCompletionChunk(APIModel):
    id: str
    object: Literal["chat.completion.chunk"]
    created: int
    model: str
    choices: list[ChunkChoice]
    usage: ChunkUsage | None = None


def chat_payload(
    params: Mapping[str, Any],
    *,
    streaming: bool = False,
    stream_options: ChatStreamOptions | None = None,
) -> Mapping[str, Any]:
    if "stream" in params:
        raise ValueError("Use chat.completions.stream() to request a stream.")
    if not streaming:
        if "stream_options" in params:
            raise ValueError("Pass stream_options to chat.completions.stream().")
        return params
    body = {**params, "stream": True}
    if stream_options is not None:
        body["stream_options"] = stream_options
    return body


def _chunk(frame: Frame, response: httpx.Response) -> ChatCompletionChunk | None:
    if frame.data == "[DONE]" and frame.name != "error":
        return None
    request_id = response.headers.get("x-request-id")
    item = json_object(frame.data, request_id)
    if item.get("error") is not None or frame.name == "error":
        detail = parse_model(ErrorDetail, item.get("error", item), request_id)
        raise APIError(detail, status_code=response.status_code, headers=response.headers)
    return parse_model(ChatCompletionChunk, item, request_id)


def _interrupted(response: httpx.Response) -> ProtocolError:
    return ProtocolError(
        "Chat stream ended before [DONE].",
        request_id=response.headers.get("x-request-id"),
    )


def chat_chunks(response: httpx.Response) -> Iterator[ChatCompletionChunk]:
    for frame in frames(response):
        chunk = _chunk(frame, response)
        if chunk is None:
            return
        yield chunk
    raise _interrupted(response)


async def async_chat_chunks(response: httpx.Response) -> AsyncIterator[ChatCompletionChunk]:
    async for frame in async_frames(response):
        chunk = _chunk(frame, response)
        if chunk is None:
            return
        yield chunk
    raise _interrupted(response)
