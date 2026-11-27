"""Errors raised by the uRouter client."""

from __future__ import annotations

import re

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

    @property
    def speech_job_id(self) -> str | None:
        """Owned speech job advertised by an ambiguous submission, when available."""
        if self.status_code != 409 or self.code != "outcome_unknown":
            return None
        pattern = r"job_[0-9a-f]{32}"
        for header in ("x-urouter-job-id", "x-job-id"):
            value = self.headers.get(header)
            if value and re.fullmatch(pattern, value):
                return value
        location = self.headers.get("location", "")
        match = re.fullmatch(rf"(?:(?:/gateway)?/v1/audio/)?speech/jobs/({pattern})", location)
        return match.group(1) if match else None


class TransportError(URouterError):
    """The connection failed. A submitted operation may still have been accepted."""


class ProtocolError(URouterError):
    """The server returned unreadable data or a stream ended before its terminal event."""
