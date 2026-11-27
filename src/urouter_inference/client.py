from __future__ import annotations

from types import TracebackType

import httpx

from ._http import AsyncTransport, Transport
from .resources import AsyncCustomer, AsyncMedia, AsyncReseller, Customer, Media, Reseller
from .text import (
    AsyncChatCompletions,
    AsyncKey,
    AsyncModels,
    AsyncRequests,
    AsyncResponses,
    ChatCompletions,
    Key,
    Models,
    Requests,
    Responses,
)


class _Chat:
    def __init__(self, transport: Transport) -> None:
        self.completions = ChatCompletions(transport)


class _AsyncChat:
    def __init__(self, transport: AsyncTransport) -> None:
        self.completions = AsyncChatCompletions(transport)


class URouter:
    """Synchronous uRouter client. Use a context manager or call close()."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | httpx.Timeout = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._t = Transport(api_key, base_url, timeout, transport)
        self.models = Models(self._t)
        self.key = Key(self._t)
        self.responses = Responses(self._t)
        self.chat = _Chat(self._t)
        self.requests = Requests(self._t)
        self.media = Media(self._t)
        self.customer = Customer(self._t)
        self.reseller = Reseller(self._t)

    def __enter__(self) -> URouter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._t.http.close()


class AsyncURouter:
    """Asynchronous uRouter client. Use async with or call aclose()."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | httpx.Timeout = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._t = AsyncTransport(api_key, base_url, timeout, transport)
        self.models = AsyncModels(self._t)
        self.key = AsyncKey(self._t)
        self.responses = AsyncResponses(self._t)
        self.chat = _AsyncChat(self._t)
        self.requests = AsyncRequests(self._t)
        self.media = AsyncMedia(self._t)
        self.customer = AsyncCustomer(self._t)
        self.reseller = AsyncReseller(self._t)

    async def __aenter__(self) -> AsyncURouter:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._t.http.aclose()
