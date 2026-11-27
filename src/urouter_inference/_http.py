from __future__ import annotations

import os
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager
from typing import Any, AsyncIterator, Iterator, TypeVar
from urllib.parse import quote

import httpx
from pydantic import ValidationError

from .errors import APIError, ProtocolError, TransportError
from .types import APIModel, ErrorDetail

DEFAULT_BASE_URL = "https://api.urouter.net/v1"
M = TypeVar("M", bound=APIModel)


def segment(value: str) -> str:
    if not value or value in {".", ".."} or any(ord(c) < 32 for c in value):
        raise ValueError("Expected a nonempty resource ID.")
    return quote(value, safe="")


def operation_headers(key: str | None = None, price_quote: str | None = None) -> dict[str, str]:
    headers: dict[str, str] = {}
    if key is not None:
        if not key.strip() or len(key) > 200:
            raise ValueError("An idempotency key must be nonblank and at most 200 characters.")
        headers["Idempotency-Key"] = key
    if price_quote is not None:
        headers["X-Price-Quote"] = price_quote
    return headers


def parse_json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise ProtocolError(
            "Expected a JSON response.", request_id=response.headers.get("x-request-id")
        ) from exc


def parse_model(cls: type[M], data: Any, request_id: str | None) -> M:
    try:
        result = cls.model_validate(data)
    except ValidationError as exc:
        raise ProtocolError(f"Invalid {cls.__name__} response.", request_id=request_id) from exc
    result._request_id = request_id
    return result


def check_status(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        value = response.json()
    except ValueError:
        value = None
    raw = value.get("error") if isinstance(value, dict) else None
    # Edge and intermediary errors may omit the API envelope.
    detail = raw.copy() if isinstance(raw, dict) else {}
    if not isinstance(detail.get("message"), str):
        detail["message"] = f"uRouter returned HTTP {response.status_code}."
    if isinstance(value, dict) and not detail.get("request_id"):
        detail["request_id"] = value.get("request_id")
    try:
        error = ErrorDetail.model_validate(detail)
    except ValidationError:
        error = ErrorDetail(message=detail["message"])
    raise APIError(error, status_code=response.status_code, headers=response.headers)


@contextmanager
def _network(response: httpx.Response | None = None) -> Iterator[None]:
    """Translate HTTP failures where I/O happens, retaining accepted request IDs."""
    try:
        yield
    except httpx.RequestError as exc:
        request_id = response.headers.get("x-request-id") if response is not None else None
        raise TransportError(
            "The uRouter connection was interrupted.", request_id=request_id
        ) from exc


def read_chunks(response: httpx.Response) -> Iterator[bytes]:
    with _network(response):
        yield from response.iter_bytes()


async def async_read_chunks(response: httpx.Response) -> AsyncIterator[bytes]:
    with _network(response):
        async for chunk in response.aiter_bytes():
            yield chunk


class _Endpoint:
    def __init__(self, api_key: str | None, base_url: str | None) -> None:
        self.key = api_key if api_key is not None else os.environ.get("UROUTER_API_KEY")
        self.base = httpx.URL(base_url or os.environ.get("UROUTER_BASE_URL") or DEFAULT_BASE_URL)
        if (
            self.base.scheme not in {"https", "http"}
            or not self.base.host
            or self.base.query
            or self.base.fragment
            or self.base.userinfo
        ):
            raise ValueError(
                "base_url must be an absolute HTTP(S) API URL without credentials, query, or fragment."
            )

    def arguments(
        self,
        path: str,
        body: Any = None,
        params: Any = None,
        headers: Any = None,
        timeout: httpx.Timeout | None = None,
    ) -> dict[str, Any]:
        request_headers = {
            "User-Agent": "urouter-inference-python/0.1.0",
            "Accept": "application/json",
        }
        if self.key:
            request_headers["Authorization"] = f"Bearer {self.key}"
        request_headers.update(headers or {})
        return {
            "url": str(self.base).rstrip("/") + "/" + path.lstrip("/"),
            "headers": request_headers,
            "json": body,
            "params": {k: v for k, v in (params or {}).items() if v is not None},
            "follow_redirects": False,
            **({"timeout": timeout} if timeout is not None else {}),
        }


class Transport(_Endpoint):
    def __init__(
        self,
        api_key: str | None,
        base_url: str | None,
        timeout: float | httpx.Timeout,
        transport: httpx.BaseTransport | None,
    ) -> None:
        super().__init__(api_key, base_url)
        self.http = httpx.Client(timeout=timeout, transport=transport)

    def binary(self, method: str, path: str, **options: Any) -> httpx.Response:
        with self.stream(method, path, **options) as response:
            with _network(response):
                response.read()
            return response

    def json(self, method: str, path: str, **options: Any) -> Any:
        return parse_json(self.binary(method, path, **options))

    def model(self, cls: type[M], method: str, path: str, **options: Any) -> M:
        response = self.binary(method, path, **options)
        return parse_model(cls, parse_json(response), response.headers.get("x-request-id"))

    @contextmanager
    def stream(self, method: str, path: str, **options: Any) -> Iterator[httpx.Response]:
        with ExitStack() as stack:
            with _network():
                response = stack.enter_context(
                    self.http.stream(method, **self.arguments(path, **options))
                )
            if not response.is_success:
                with _network(response):
                    response.read()
                check_status(response)
            yield response


class AsyncTransport(_Endpoint):
    def __init__(
        self,
        api_key: str | None,
        base_url: str | None,
        timeout: float | httpx.Timeout,
        transport: httpx.AsyncBaseTransport | None,
    ) -> None:
        super().__init__(api_key, base_url)
        self.http = httpx.AsyncClient(timeout=timeout, transport=transport)

    async def binary(self, method: str, path: str, **options: Any) -> httpx.Response:
        async with self.stream(method, path, **options) as response:
            with _network(response):
                await response.aread()
            return response

    async def json(self, method: str, path: str, **options: Any) -> Any:
        return parse_json(await self.binary(method, path, **options))

    async def model(self, cls: type[M], method: str, path: str, **options: Any) -> M:
        response = await self.binary(method, path, **options)
        return parse_model(cls, parse_json(response), response.headers.get("x-request-id"))

    @asynccontextmanager
    async def stream(self, method: str, path: str, **options: Any) -> AsyncIterator[httpx.Response]:
        async with AsyncExitStack() as stack:
            with _network():
                response = await stack.enter_async_context(
                    self.http.stream(method, **self.arguments(path, **options))
                )
            if not response.is_success:
                with _network(response):
                    await response.aread()
                check_status(response)
            yield response
