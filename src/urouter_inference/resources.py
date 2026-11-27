"""Public media, reseller-management and customer-account resources."""

from __future__ import annotations

import asyncio
import hmac
import math
import re
import time
from collections.abc import Mapping
from typing import Any, Literal

import httpx
from typing_extensions import Unpack

from . import resource_types as rt
from ._http import AsyncTransport, Transport, operation_headers, segment
from .errors import ProtocolError, URouterError
from .types import CustomerCatalogPage


def _job_path(kind: rt.JobKind, job_id: str) -> str:
    paths = {
        "speech": "audio/speech/jobs",
        "music": "music/generations",
        "video": "video/generations",
    }
    if kind not in paths:
        raise ValueError("Choose speech, music or video")
    return f"/{paths[kind]}/{segment(job_id)}"


def _cancel_path(kind: rt.CancellableKind, job_id: str) -> str:
    if kind not in ("video", "music"):
        raise ValueError("Cancellation is available for video and music jobs")
    return _job_path(kind, job_id)


def _artifact_path(kind: rt.JobKind, job_id: str, index: int) -> str:
    if type(index) is not int or index < 0:
        raise ValueError("Artifact index must be a nonnegative integer")
    return f"{_job_path(kind, job_id)}/artifacts/{index}"


def _subaccount_path(subaccount_id: str) -> str:
    return f"/reseller/subaccounts/{segment(subaccount_id)}"


def _provided(**fields: Any) -> dict[str, Any]:
    return {name: value for name, value in fields.items() if value is not None}


def _params(filters: Mapping[str, Any]) -> dict[str, Any]:
    return {"from" if name == "from_" else name: value for name, value in filters.items()}


def _file(response: httpx.Response, job_id: str | None = None) -> rt.MediaFile:
    return rt.MediaFile(
        content=response.content,
        content_type=response.headers.get("content-type", "application/octet-stream"),
        request_id=response.headers.get("x-request-id"),
        job_id=response.headers.get("x-job-id")
        or response.headers.get("x-urouter-job-id")
        or job_id,
        location=response.headers.get("location"),
    )


def _speech_artifact(job: rt.MediaJob, job_id: str) -> rt.Artifact | None:
    if job.id != job_id or job.kind != "speech":
        raise ProtocolError(
            "Speech lookup returned a different job.", request_id=job.http_request_id
        )
    if job.status in {"failed", "rejected", "canceled"} or job.result_state in {
        "failed",
        "expired",
    }:
        detail = job.result_error or job.error
        reason = f" ({detail.code})" if detail else ""
        raise URouterError(
            f"Speech job {job.id} ended with status={job.status}, result_state={job.result_state}{reason}.",
            request_id=job.http_request_id,
        )
    if job.result_state != "ready":
        return None
    if len(job.results) != 1 or job.results[0].bytes <= 0:
        raise ProtocolError(
            "Expected one nonempty ready speech artifact.", request_id=job.http_request_id
        )
    return job.results[0]


def _remaining(job_id: str, deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError(
            f"Speech job {job_id} did not become available before the recovery deadline."
        )
    return seconds


def _read_timeout(settings: httpx.Timeout, seconds: float) -> httpx.Timeout:
    return httpx.Timeout(
        **{
            name: min(value, seconds) if value is not None else seconds
            for name, value in settings.as_dict().items()
        }
    )


def _check_speech_file(
    response: httpx.Response, artifact: rt.Artifact, job_id: str
) -> rt.MediaFile:
    result = _file(response, job_id)
    if (
        result.job_id != job_id
        or len(result.content) != artifact.bytes
        or result.content_type.partition(";")[0].lower()
        != artifact.content_type.partition(";")[0].lower()
    ):
        raise ProtocolError(
            "Downloaded speech differs from the owned artifact description.",
            request_id=result.request_id,
        )
    return result


def verify_webhook(
    raw_body: bytes,
    headers: Mapping[str, str],
    *,
    secret: str,
    tolerance_seconds: int = 300,
    now: float | None = None,
) -> rt.WebhookEvent:
    """Verify the signed bytes, timestamp and event ID. Deduplicate accepted events by event.id."""
    values = {name.lower(): value for name, value in headers.items()}
    timestamp = values.get("x-event-timestamp", "")
    signature = values.get("x-event-signature", "")
    current_time = time.time() if now is None else now
    if not secret or not math.isfinite(current_time) or not 0 <= tolerance_seconds:
        raise ValueError("Supply a signing secret, finite time and nonnegative tolerance")
    if (
        not re.fullmatch(r"[0-9]{1,12}", timestamp)
        or abs(current_time - int(timestamp)) > tolerance_seconds
    ):
        raise ValueError("Invalid or expired webhook timestamp")
    expected = (
        "v1=" + hmac.digest(secret.encode(), timestamp.encode() + b"." + raw_body, "sha256").hex()
    )
    if not re.fullmatch(r"v1=[0-9a-f]{64}", signature) or not hmac.compare_digest(
        signature, expected
    ):
        raise ValueError("Invalid webhook signature")
    event = rt.WebhookEvent.model_validate_json(raw_body)
    if event.id != values.get("x-event-id"):
        raise ValueError("Mismatched webhook event ID")
    return event


class Media:
    """Generate images and speech, and recover or download media jobs."""

    def __init__(self, transport: Transport):
        self._http = transport

    def create_image(
        self,
        *,
        model: str,
        prompt: str,
        size: str | None = None,
        n: int | None = None,
        response_format: Literal["b64_json"] | None = None,
        idempotency_key: str | None = None,
        price_quote: str | None = None,
    ) -> rt.ImageResult:
        body = _provided(
            model=model, prompt=prompt, size=size, n=n, response_format=response_format
        )
        return self._http.model(
            rt.ImageResult,
            "POST",
            "/images/generations",
            body=body,
            headers=operation_headers(idempotency_key, price_quote),
        )

    def get_image(self, request_id: str) -> rt.ImageResult:
        return self._http.model(rt.ImageResult, "GET", f"/images/requests/{segment(request_id)}")

    def create_speech(
        self,
        *,
        model: str,
        input: str,
        voice: str,
        response_format: rt.SpeechFormat | None = None,
        idempotency_key: str | None = None,
        price_quote: str | None = None,
    ) -> rt.MediaFile:
        body = _provided(model=model, input=input, voice=voice, response_format=response_format)
        response = self._http.binary(
            "POST",
            "/audio/speech",
            body=body,
            headers=operation_headers(idempotency_key, price_quote),
        )
        return _file(response)

    def recover_speech(self, job_id: str, *, timeout: float = 120.0) -> rt.MediaFile:
        """Wait for an existing owned speech job and download its verified artifact."""
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Speech recovery timeout must be finite and positive.")
        deadline = time.monotonic() + timeout
        pause = 1.0
        path = _job_path("speech", job_id)
        while True:
            budget = _read_timeout(self._http.http.timeout, _remaining(job_id, deadline))
            job = self._http.model(rt.MediaJob, "GET", path, timeout=budget)
            artifact = _speech_artifact(job, job_id)
            if artifact is not None:
                budget = _read_timeout(self._http.http.timeout, _remaining(job_id, deadline))
                response = self._http.binary(
                    "GET", _artifact_path("speech", job_id, artifact.artifact_index), timeout=budget
                )
                return _check_speech_file(response, artifact, job_id)
            time.sleep(min(pause, _remaining(job_id, deadline)))
            pause = min(5.0, 2 * pause)

    def create_video(
        self,
        *,
        model: str,
        prompt: str,
        idempotency_key: str,
        duration_seconds: int | None = None,
        source_image: str | None = None,
        price_quote: str | None = None,
    ) -> rt.MediaJob:
        body = _provided(
            model=model, prompt=prompt, duration_seconds=duration_seconds, source_image=source_image
        )
        return self._http.model(
            rt.MediaJob,
            "POST",
            "/video/generations",
            body=body,
            headers=operation_headers(idempotency_key, price_quote),
        )

    def create_music(
        self,
        *,
        model: str,
        prompt: str,
        idempotency_key: str,
        duration_seconds: int | None = None,
        lyrics_prompt: str | None = None,
        price_quote: str | None = None,
    ) -> rt.MediaJob:
        body = _provided(
            model=model,
            prompt=prompt,
            duration_seconds=duration_seconds,
            lyrics_prompt=lyrics_prompt,
        )
        return self._http.model(
            rt.MediaJob,
            "POST",
            "/music/generations",
            body=body,
            headers=operation_headers(idempotency_key, price_quote),
        )

    def get_job(self, kind: rt.JobKind, job_id: str) -> rt.MediaJob:
        return self._http.model(rt.MediaJob, "GET", _job_path(kind, job_id))

    def cancel_job(self, kind: rt.CancellableKind, job_id: str) -> rt.MediaJob:
        return self._http.model(rt.MediaJob, "DELETE", _cancel_path(kind, job_id))

    def download(self, kind: rt.JobKind, job_id: str, index: int) -> rt.MediaFile:
        """Fetch an artifact by its job's result index through this client's API origin."""
        response = self._http.binary("GET", _artifact_path(kind, job_id, index))
        return _file(response, job_id)


class Reseller:
    """Workspace management using server-side reseller management credentials."""

    def __init__(self, transport: Transport):
        self._http = transport

    def enrollment(self) -> rt.Enrollment:
        return self._http.model(rt.Enrollment, "GET", "/reseller")

    def catalog(self, **filters: Unpack[rt.CatalogFilter]) -> CustomerCatalogPage:
        """Return one page of final customer prices. Continue with after=page.next_cursor."""
        return self._http.model(
            CustomerCatalogPage, "GET", "/reseller/catalog", params=dict(filters)
        )

    def model(self, model_id: str, **filters: Unpack[rt.CatalogFilter]) -> rt.CustomerModelDetail:
        return self._http.model(
            rt.CustomerModelDetail,
            "GET",
            f"/reseller/catalog/{segment(model_id)}",
            params=dict(filters),
        )

    def services(self) -> rt.Services:
        return self._http.model(rt.Services, "GET", "/reseller/catalog/services")

    def owner_models(self, **filters: Unpack[rt.CatalogFilter]) -> rt.OwnerCatalog:
        return self._http.model(
            rt.OwnerCatalog, "GET", "/reseller/pricing/models", params=dict(filters)
        )

    def owner_services(self) -> rt.OwnerServices:
        return self._http.model(rt.OwnerServices, "GET", "/reseller/pricing/services")

    def pricing(self) -> rt.PricingPolicy:
        return self._http.model(rt.PricingPolicy, "GET", "/reseller/pricing")

    def update_pricing(self, *, markup_bps: int, idempotency_key: str) -> rt.PricingPolicy:
        return self._http.model(
            rt.PricingPolicy,
            "PUT",
            "/reseller/pricing",
            body={"markup_bps": markup_bps},
            headers=operation_headers(idempotency_key),
        )

    def balance(self) -> rt.ResellerBalance:
        return self._http.model(rt.ResellerBalance, "GET", "/reseller/balance")

    def earnings(self, **filters: Unpack[rt.EarningsFilter]) -> rt.Earnings:
        return self._http.model(rt.Earnings, "GET", "/reseller/earnings", params=_params(filters))

    def subaccounts(self, **filters: Unpack[rt.SubaccountFilter]) -> rt.Subaccounts:
        return self._http.model(
            rt.Subaccounts, "GET", "/reseller/subaccounts", params=_params(filters)
        )

    def create_subaccount(
        self, *, name: str, idempotency_key: str, external_id: str | None = None
    ) -> rt.Subaccount:
        return self._http.model(
            rt.Subaccount,
            "POST",
            "/reseller/subaccounts",
            body=_provided(name=name, external_id=external_id),
            headers=operation_headers(idempotency_key),
        )

    def subaccount(
        self, subaccount_id: str, **filters: Unpack[rt.PeriodFilter]
    ) -> rt.SubaccountDetail:
        return self._http.model(
            rt.SubaccountDetail, "GET", _subaccount_path(subaccount_id), params=_params(filters)
        )

    def update_subaccount(
        self, subaccount_id: str, *, idempotency_key: str, **changes: Unpack[rt.SubaccountUpdate]
    ) -> rt.Subaccount:
        """Pass None to clear a nullable control. Omitted fields retain their values."""
        return self._http.model(
            rt.Subaccount,
            "PATCH",
            _subaccount_path(subaccount_id),
            body=dict(changes),
            headers=operation_headers(idempotency_key),
        )

    def subaccount_usage(
        self, subaccount_id: str, **filters: Unpack[rt.PeriodFilter]
    ) -> rt.SubaccountUsage:
        return self._http.model(
            rt.SubaccountUsage,
            "GET",
            _subaccount_path(subaccount_id) + "/usage",
            params=_params(filters),
        )

    def deposits(
        self, subaccount_id: str, *, limit: int | None = None, before: str | None = None
    ) -> rt.SubaccountDeposits:
        return self._http.model(
            rt.SubaccountDeposits,
            "GET",
            _subaccount_path(subaccount_id) + "/deposits",
            params=_provided(limit=limit, before=before),
        )

    def deposit_addresses(self, subaccount_id: str) -> rt.DepositAddresses:
        return self._http.model(
            rt.DepositAddresses, "GET", _subaccount_path(subaccount_id) + "/deposit-addresses"
        )

    def create_deposit_addresses(
        self, subaccount_id: str, *, idempotency_key: str
    ) -> rt.DepositAddresses:
        return self._http.model(
            rt.DepositAddresses,
            "POST",
            _subaccount_path(subaccount_id) + "/deposit-addresses",
            body={},
            headers=operation_headers(idempotency_key),
        )

    def keys(self, subaccount_id: str) -> rt.Keys:
        return self._http.model(rt.Keys, "GET", _subaccount_path(subaccount_id) + "/api-keys")

    def create_key(self, subaccount_id: str, *, name: str, idempotency_key: str) -> rt.IssuedKey:
        return self._http.model(
            rt.IssuedKey,
            "POST",
            _subaccount_path(subaccount_id) + "/api-keys",
            body={"name": name},
            headers=operation_headers(idempotency_key),
        )

    def revoke_key(self, subaccount_id: str, key_id: str, *, idempotency_key: str) -> rt.KeyResult:
        path = _subaccount_path(subaccount_id) + "/api-keys/" + segment(key_id)
        return self._http.model(
            rt.KeyResult, "DELETE", path, headers=operation_headers(idempotency_key)
        )

    def withdrawal_policy(self) -> rt.WithdrawalPolicy:
        return self._http.model(rt.WithdrawalPolicy, "GET", "/reseller/withdrawal-policy")

    def withdrawal_destinations(self) -> rt.Destinations:
        return self._http.model(rt.Destinations, "GET", "/reseller/withdrawal-destinations")

    def withdrawals(self) -> rt.Withdrawals:
        return self._http.model(rt.Withdrawals, "GET", "/reseller/withdrawals")

    def withdrawal(self, withdrawal_id: str) -> rt.Withdrawal:
        return self._http.model(
            rt.Withdrawal, "GET", f"/reseller/withdrawals/{segment(withdrawal_id)}"
        )

    def create_withdrawal(
        self,
        *,
        destination_id: str,
        amount_usd: str,
        expected_fee_usd: str,
        idempotency_key: str,
    ) -> rt.Withdrawal:
        """Submit the reviewed terms. Reconcile an uncertain result using the same action key."""
        body = {
            "destination_id": destination_id,
            "amount_usd": amount_usd,
            "expected_fee_usd": expected_fee_usd,
        }
        return self._http.model(
            rt.Withdrawal,
            "POST",
            "/reseller/withdrawals",
            body=body,
            headers=operation_headers(idempotency_key),
        )


class Customer:
    """Account and quote operations using a scoped customer inference credential."""

    def __init__(self, transport: Transport):
        self._http = transport

    def quote(
        self,
        kind: rt.QuoteKind,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str,
        protocol: rt.QuoteProtocol | None = None,
        anthropic_version: str | None = None,
        anthropic_beta: str | None = None,
    ) -> rt.Quote:
        """Quote the exact inference payload. Send quote.id as X-Price-Quote before expiry."""
        body = _provided(kind=kind, payload=dict(payload), protocol=protocol)
        headers = operation_headers(idempotency_key)
        headers.update(
            _provided(**{"anthropic-version": anthropic_version, "anthropic-beta": anthropic_beta})
        )
        return self._http.model(rt.Quote, "POST", "/quotes", body=body, headers=headers)

    def services(self) -> rt.Services:
        return self._http.model(rt.Services, "GET", "/services")

    def balance(self) -> rt.CustomerBalance:
        return self._http.model(rt.CustomerBalance, "GET", "/account/balance")

    def receipt(self, request_id: str) -> rt.Receipt:
        return self._http.model(rt.Receipt, "GET", f"/account/receipts/{segment(request_id)}")

    def usage(self, **filters: Unpack[rt.UsageFilter]) -> rt.UsageReport:
        return self._http.model(rt.UsageReport, "GET", "/account/usage", params=_params(filters))

    def deposits(self, *, limit: int | None = None, before: str | None = None) -> rt.Deposits:
        return self._http.model(
            rt.Deposits, "GET", "/account/deposits", params=_provided(limit=limit, before=before)
        )

    def deposit_addresses(self) -> rt.DepositAddresses:
        return self._http.model(rt.DepositAddresses, "GET", "/account/deposit-addresses")

    def create_deposit_addresses(self, *, idempotency_key: str) -> rt.DepositAddresses:
        return self._http.model(
            rt.DepositAddresses,
            "POST",
            "/account/deposit-addresses",
            body={},
            headers=operation_headers(idempotency_key),
        )


class AsyncMedia:
    """Generate images and speech, and recover or download media jobs."""

    def __init__(self, transport: AsyncTransport):
        self._http = transport

    async def create_image(
        self,
        *,
        model: str,
        prompt: str,
        size: str | None = None,
        n: int | None = None,
        response_format: Literal["b64_json"] | None = None,
        idempotency_key: str | None = None,
        price_quote: str | None = None,
    ) -> rt.ImageResult:
        body = _provided(
            model=model, prompt=prompt, size=size, n=n, response_format=response_format
        )
        return await self._http.model(
            rt.ImageResult,
            "POST",
            "/images/generations",
            body=body,
            headers=operation_headers(idempotency_key, price_quote),
        )

    async def get_image(self, request_id: str) -> rt.ImageResult:
        return await self._http.model(
            rt.ImageResult, "GET", f"/images/requests/{segment(request_id)}"
        )

    async def create_speech(
        self,
        *,
        model: str,
        input: str,
        voice: str,
        response_format: rt.SpeechFormat | None = None,
        idempotency_key: str | None = None,
        price_quote: str | None = None,
    ) -> rt.MediaFile:
        body = _provided(model=model, input=input, voice=voice, response_format=response_format)
        response = await self._http.binary(
            "POST",
            "/audio/speech",
            body=body,
            headers=operation_headers(idempotency_key, price_quote),
        )
        return _file(response)

    async def recover_speech(self, job_id: str, *, timeout: float = 120.0) -> rt.MediaFile:
        """Wait for an existing owned speech job and download its verified artifact."""
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Speech recovery timeout must be finite and positive.")
        deadline = time.monotonic() + timeout
        pause = 1.0
        path = _job_path("speech", job_id)
        while True:
            budget = _read_timeout(self._http.http.timeout, _remaining(job_id, deadline))
            job = await self._http.model(rt.MediaJob, "GET", path, timeout=budget)
            artifact = _speech_artifact(job, job_id)
            if artifact is not None:
                budget = _read_timeout(self._http.http.timeout, _remaining(job_id, deadline))
                response = await self._http.binary(
                    "GET", _artifact_path("speech", job_id, artifact.artifact_index), timeout=budget
                )
                return _check_speech_file(response, artifact, job_id)
            await asyncio.sleep(min(pause, _remaining(job_id, deadline)))
            pause = min(5.0, 2 * pause)

    async def create_video(
        self,
        *,
        model: str,
        prompt: str,
        idempotency_key: str,
        duration_seconds: int | None = None,
        source_image: str | None = None,
        price_quote: str | None = None,
    ) -> rt.MediaJob:
        body = _provided(
            model=model, prompt=prompt, duration_seconds=duration_seconds, source_image=source_image
        )
        return await self._http.model(
            rt.MediaJob,
            "POST",
            "/video/generations",
            body=body,
            headers=operation_headers(idempotency_key, price_quote),
        )

    async def create_music(
        self,
        *,
        model: str,
        prompt: str,
        idempotency_key: str,
        duration_seconds: int | None = None,
        lyrics_prompt: str | None = None,
        price_quote: str | None = None,
    ) -> rt.MediaJob:
        body = _provided(
            model=model,
            prompt=prompt,
            duration_seconds=duration_seconds,
            lyrics_prompt=lyrics_prompt,
        )
        return await self._http.model(
            rt.MediaJob,
            "POST",
            "/music/generations",
            body=body,
            headers=operation_headers(idempotency_key, price_quote),
        )

    async def get_job(self, kind: rt.JobKind, job_id: str) -> rt.MediaJob:
        return await self._http.model(rt.MediaJob, "GET", _job_path(kind, job_id))

    async def cancel_job(self, kind: rt.CancellableKind, job_id: str) -> rt.MediaJob:
        return await self._http.model(rt.MediaJob, "DELETE", _cancel_path(kind, job_id))

    async def download(self, kind: rt.JobKind, job_id: str, index: int) -> rt.MediaFile:
        """Fetch an artifact by its job's result index through this client's API origin."""
        response = await self._http.binary("GET", _artifact_path(kind, job_id, index))
        return _file(response, job_id)


class AsyncReseller:
    """Workspace management using server-side reseller management credentials."""

    def __init__(self, transport: AsyncTransport):
        self._http = transport

    async def enrollment(self) -> rt.Enrollment:
        return await self._http.model(rt.Enrollment, "GET", "/reseller")

    async def catalog(self, **filters: Unpack[rt.CatalogFilter]) -> CustomerCatalogPage:
        """Return one page of final customer prices. Continue with after=page.next_cursor."""
        return await self._http.model(
            CustomerCatalogPage, "GET", "/reseller/catalog", params=dict(filters)
        )

    async def model(
        self, model_id: str, **filters: Unpack[rt.CatalogFilter]
    ) -> rt.CustomerModelDetail:
        return await self._http.model(
            rt.CustomerModelDetail,
            "GET",
            f"/reseller/catalog/{segment(model_id)}",
            params=dict(filters),
        )

    async def services(self) -> rt.Services:
        return await self._http.model(rt.Services, "GET", "/reseller/catalog/services")

    async def owner_models(self, **filters: Unpack[rt.CatalogFilter]) -> rt.OwnerCatalog:
        return await self._http.model(
            rt.OwnerCatalog, "GET", "/reseller/pricing/models", params=dict(filters)
        )

    async def owner_services(self) -> rt.OwnerServices:
        return await self._http.model(rt.OwnerServices, "GET", "/reseller/pricing/services")

    async def pricing(self) -> rt.PricingPolicy:
        return await self._http.model(rt.PricingPolicy, "GET", "/reseller/pricing")

    async def update_pricing(self, *, markup_bps: int, idempotency_key: str) -> rt.PricingPolicy:
        return await self._http.model(
            rt.PricingPolicy,
            "PUT",
            "/reseller/pricing",
            body={"markup_bps": markup_bps},
            headers=operation_headers(idempotency_key),
        )

    async def balance(self) -> rt.ResellerBalance:
        return await self._http.model(rt.ResellerBalance, "GET", "/reseller/balance")

    async def earnings(self, **filters: Unpack[rt.EarningsFilter]) -> rt.Earnings:
        return await self._http.model(
            rt.Earnings, "GET", "/reseller/earnings", params=_params(filters)
        )

    async def subaccounts(self, **filters: Unpack[rt.SubaccountFilter]) -> rt.Subaccounts:
        return await self._http.model(
            rt.Subaccounts, "GET", "/reseller/subaccounts", params=_params(filters)
        )

    async def create_subaccount(
        self, *, name: str, idempotency_key: str, external_id: str | None = None
    ) -> rt.Subaccount:
        return await self._http.model(
            rt.Subaccount,
            "POST",
            "/reseller/subaccounts",
            body=_provided(name=name, external_id=external_id),
            headers=operation_headers(idempotency_key),
        )

    async def subaccount(
        self, subaccount_id: str, **filters: Unpack[rt.PeriodFilter]
    ) -> rt.SubaccountDetail:
        return await self._http.model(
            rt.SubaccountDetail, "GET", _subaccount_path(subaccount_id), params=_params(filters)
        )

    async def update_subaccount(
        self, subaccount_id: str, *, idempotency_key: str, **changes: Unpack[rt.SubaccountUpdate]
    ) -> rt.Subaccount:
        """Pass None to clear a nullable control. Omitted fields retain their values."""
        return await self._http.model(
            rt.Subaccount,
            "PATCH",
            _subaccount_path(subaccount_id),
            body=dict(changes),
            headers=operation_headers(idempotency_key),
        )

    async def subaccount_usage(
        self, subaccount_id: str, **filters: Unpack[rt.PeriodFilter]
    ) -> rt.SubaccountUsage:
        return await self._http.model(
            rt.SubaccountUsage,
            "GET",
            _subaccount_path(subaccount_id) + "/usage",
            params=_params(filters),
        )

    async def deposits(
        self, subaccount_id: str, *, limit: int | None = None, before: str | None = None
    ) -> rt.SubaccountDeposits:
        return await self._http.model(
            rt.SubaccountDeposits,
            "GET",
            _subaccount_path(subaccount_id) + "/deposits",
            params=_provided(limit=limit, before=before),
        )

    async def deposit_addresses(self, subaccount_id: str) -> rt.DepositAddresses:
        return await self._http.model(
            rt.DepositAddresses, "GET", _subaccount_path(subaccount_id) + "/deposit-addresses"
        )

    async def create_deposit_addresses(
        self, subaccount_id: str, *, idempotency_key: str
    ) -> rt.DepositAddresses:
        return await self._http.model(
            rt.DepositAddresses,
            "POST",
            _subaccount_path(subaccount_id) + "/deposit-addresses",
            body={},
            headers=operation_headers(idempotency_key),
        )

    async def keys(self, subaccount_id: str) -> rt.Keys:
        return await self._http.model(rt.Keys, "GET", _subaccount_path(subaccount_id) + "/api-keys")

    async def create_key(
        self, subaccount_id: str, *, name: str, idempotency_key: str
    ) -> rt.IssuedKey:
        return await self._http.model(
            rt.IssuedKey,
            "POST",
            _subaccount_path(subaccount_id) + "/api-keys",
            body={"name": name},
            headers=operation_headers(idempotency_key),
        )

    async def revoke_key(
        self, subaccount_id: str, key_id: str, *, idempotency_key: str
    ) -> rt.KeyResult:
        path = _subaccount_path(subaccount_id) + "/api-keys/" + segment(key_id)
        return await self._http.model(
            rt.KeyResult, "DELETE", path, headers=operation_headers(idempotency_key)
        )

    async def withdrawal_policy(self) -> rt.WithdrawalPolicy:
        return await self._http.model(rt.WithdrawalPolicy, "GET", "/reseller/withdrawal-policy")

    async def withdrawal_destinations(self) -> rt.Destinations:
        return await self._http.model(rt.Destinations, "GET", "/reseller/withdrawal-destinations")

    async def withdrawals(self) -> rt.Withdrawals:
        return await self._http.model(rt.Withdrawals, "GET", "/reseller/withdrawals")

    async def withdrawal(self, withdrawal_id: str) -> rt.Withdrawal:
        return await self._http.model(
            rt.Withdrawal, "GET", f"/reseller/withdrawals/{segment(withdrawal_id)}"
        )

    async def create_withdrawal(
        self,
        *,
        destination_id: str,
        amount_usd: str,
        expected_fee_usd: str,
        idempotency_key: str,
    ) -> rt.Withdrawal:
        """Submit the reviewed terms. Reconcile an uncertain result using the same action key."""
        body = {
            "destination_id": destination_id,
            "amount_usd": amount_usd,
            "expected_fee_usd": expected_fee_usd,
        }
        return await self._http.model(
            rt.Withdrawal,
            "POST",
            "/reseller/withdrawals",
            body=body,
            headers=operation_headers(idempotency_key),
        )


class AsyncCustomer:
    """Account and quote operations using a scoped customer inference credential."""

    def __init__(self, transport: AsyncTransport):
        self._http = transport

    async def quote(
        self,
        kind: rt.QuoteKind,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str,
        protocol: rt.QuoteProtocol | None = None,
        anthropic_version: str | None = None,
        anthropic_beta: str | None = None,
    ) -> rt.Quote:
        """Quote the exact inference payload. Send quote.id as X-Price-Quote before expiry."""
        body = _provided(kind=kind, payload=dict(payload), protocol=protocol)
        headers = operation_headers(idempotency_key)
        headers.update(
            _provided(**{"anthropic-version": anthropic_version, "anthropic-beta": anthropic_beta})
        )
        return await self._http.model(rt.Quote, "POST", "/quotes", body=body, headers=headers)

    async def services(self) -> rt.Services:
        return await self._http.model(rt.Services, "GET", "/services")

    async def balance(self) -> rt.CustomerBalance:
        return await self._http.model(rt.CustomerBalance, "GET", "/account/balance")

    async def receipt(self, request_id: str) -> rt.Receipt:
        return await self._http.model(rt.Receipt, "GET", f"/account/receipts/{segment(request_id)}")

    async def usage(self, **filters: Unpack[rt.UsageFilter]) -> rt.UsageReport:
        return await self._http.model(
            rt.UsageReport, "GET", "/account/usage", params=_params(filters)
        )

    async def deposits(self, *, limit: int | None = None, before: str | None = None) -> rt.Deposits:
        return await self._http.model(
            rt.Deposits, "GET", "/account/deposits", params=_provided(limit=limit, before=before)
        )

    async def deposit_addresses(self) -> rt.DepositAddresses:
        return await self._http.model(rt.DepositAddresses, "GET", "/account/deposit-addresses")

    async def create_deposit_addresses(self, *, idempotency_key: str) -> rt.DepositAddresses:
        return await self._http.model(
            rt.DepositAddresses,
            "POST",
            "/account/deposit-addresses",
            body={},
            headers=operation_headers(idempotency_key),
        )
