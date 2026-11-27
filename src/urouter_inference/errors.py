"""Errors raised by the uRouter client."""

from __future__ import annotations

import httpx

from .types import ErrorDetail


class URouterError(Exception):
    """Base class for SDK request, protocol, and transport errors."""

    def __init__(self, message: str, *, request_id: str | None = None) -> None:
        super().__init__(message)
        self.request_id = request_id


class APIError(URouterError):
    """An HTTP rejection or an error reported after an event stream opened."""

    def __init__(self, detail: ErrorDetail, *, status_code: int, headers: httpx.Headers) -> None:
        super().__init__(
            detail.message, request_id=headers.get("x-request-id") or detail.request_id
        )
        self.detail = detail
        self.code = detail.code
        self.status_code = status_code
        self.headers = headers
        self.retry_after = headers.get("retry-after")


class TransportError(URouterError):
    """The connection failed. A submitted operation may still have been accepted."""


class ProtocolError(URouterError):
    """The server returned unreadable data or a stream ended before its terminal event."""
