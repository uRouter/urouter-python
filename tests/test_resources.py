import asyncio
import json
from pathlib import Path

import httpx
import pytest

from urouter_inference import AsyncURouter, URouter
from urouter_inference.resources import verify_webhook


def test_video_recovery_uses_the_accepted_job_through_settlement_and_delivery():
    scenarios = Path(__file__).resolve().parents[1] / "contract/v1/scenarios.json"
    steps = iter(json.loads(scenarios.read_text())["scenarios"]["media"])
    job_id = "job_00000000000040008000000000000003"
    video_bytes = b"\x00\x00\x00\x18ftypmp42" + bytes(65524)
    artifact = f"/v1/video/generations/{job_id}/artifacts/0"

    def gateway(request):
        assert request.headers["authorization"] == "Bearer customer-example"
        if request.url.path == artifact and request.method == "GET":
            return httpx.Response(200, content=video_bytes, headers={"Content-Type": "video/mp4"})
        step = next(steps)
        expected = step["request"]
        assert request.method == expected["method"]
        assert request.url.path == expected["path"]
        if request.method == "POST":
            assert json.loads(request.content) == expected["json"]
            assert request.headers["Idempotency-Key"] == expected["headers"]["Idempotency-Key"]
        response = step["response"]
        return httpx.Response(
            response["status"], headers=response["headers"], json=response["json"]
        )

    with URouter(api_key="customer-example", transport=httpx.MockTransport(gateway)) as client:
        submitted = client.media.create_video(
            model="example-video",
            prompt="A red kite drifts over the sea.",
            duration_seconds=5,
            idempotency_key="example-kite-video",
        )
        assert submitted.id == job_id
        pending = client.media.get_job(submitted.kind, submitted.id)
        assert pending.status == "succeeded" and pending.result_state == "awaiting_settlement"
        assert pending.financial_state == "held" and pending.settled_usd is None
        assert not pending.results

        ready = client.media.get_job(submitted.kind, submitted.id)
        assert ready.settled_usd == "0.0375"
        file = client.media.download(ready.kind, ready.id, ready.results[0].artifact_index)
        assert file.content == video_bytes
        assert file.content_type == "video/mp4"
        assert file.job_id == submitted.id


def test_customer_quote_and_speech_keep_the_reviewed_payload_and_binary_headers():
    async def round_trip():
        payload = {"model": "example-speech", "input": "Read that back.", "voice": "A"}
        recovery_id = "job_00000000000040008000000000000005"
        quote_id = "875fb918-79ec-43d8-b3fc-fe763aa4300b"
        audio = b"ID3\xff\xfb\xff"
        reviewed = None

        def gateway(request):
            nonlocal reviewed
            assert request.headers["authorization"] == "Bearer scoped-customer"
            if request.url.path == "/v1/quotes":
                assert request.headers["idempotency-key"] == "quote-speech"
                body = json.loads(request.content)
                assert body["kind"] == "speech"
                assert "protocol" not in body
                reviewed = body["payload"]
                return httpx.Response(
                    200,
                    json={
                        "id": quote_id,
                        "kind": "speech",
                        "model": payload["model"],
                        "maximum_authorization_usd": "0.000000000000000001",
                        "expires_at": "2026-01-01T00:01:00Z",
                        "currency": "USD",
                        "request_header": "x-price-quote",
                    },
                )
            assert request.url.path == "/v1/audio/speech" and request.method == "POST"
            assert request.headers["x-price-quote"] == quote_id
            assert request.headers["idempotency-key"] == "create-speech"
            assert json.loads(request.content) == reviewed == payload
            return httpx.Response(
                200,
                content=audio,
                headers={
                    "content-type": "audio/mpeg",
                    "X-Job-ID": recovery_id,
                    "location": "speech/jobs/" + recovery_id,
                },
            )

        async with AsyncURouter(
            api_key="scoped-customer", transport=httpx.MockTransport(gateway)
        ) as client:
            quote = await client.customer.quote("speech", payload, idempotency_key="quote-speech")
            assert quote.maximum_authorization_usd == "0.000000000000000001"
            result = await client.media.create_speech(
                **payload, idempotency_key="create-speech", price_quote=quote.id
            )
            assert result.content == audio and result.content_type == "audio/mpeg"
            assert result.job_id == recovery_id
            assert result.location.endswith(recovery_id)

    asyncio.run(round_trip())


def test_explicit_null_clears_a_subaccount_limit_and_leaves_the_other_controls_alone():
    subaccount = {
        "id": "614ca304-71fc-4b60-b9c8-d0c96df0afc7",
        "name": "Example",
        "external_id": None,
        "status": "active",
        "model_ids": ["example-model"],
        "created_at": "2026-01-01T00:00:00Z",
        "daily_limit_usd": "1.00",
        "lifetime_limit_usd": "20.00",
    }

    def gateway(request):
        assert request.method == "PATCH"
        assert request.url.path == "/v1/reseller/subaccounts/" + subaccount["id"]
        assert request.headers["idempotency-key"] == "remove-daily-limit"
        subaccount.update(json.loads(request.content))
        return httpx.Response(200, json=subaccount)

    with URouter(api_key="management-example", transport=httpx.MockTransport(gateway)) as client:
        updated = client.reseller.update_subaccount(
            subaccount["id"], daily_limit_usd=None, idempotency_key="remove-daily-limit"
        )
        assert updated.daily_limit_usd is None
        assert updated.lifetime_limit_usd == "20.00"
        assert updated.model_ids == ["example-model"]


def test_customer_key_replay_retains_the_key_identity_without_revealing_a_secret():
    one_time = "test-only-customer-secret"
    seen = set()

    def gateway(request):
        assert request.method == "POST" and request.url.path.endswith("/api-keys")
        metadata = {
            "id": "key-1",
            "name": "Gateway",
            "prefix": "sample",
            "createdAt": "2026-01-01T00:00:00Z",
        }
        action = request.headers["idempotency-key"]
        if action in seen:
            return httpx.Response(200, json={"key": metadata, "secret_available": False})
        seen.add(action)
        return httpx.Response(200, json={"key": metadata, "secret": one_time})

    with URouter(api_key="management-example", transport=httpx.MockTransport(gateway)) as client:
        first = client.reseller.create_key("sub-1", name="Gateway", idempotency_key="setup-key")
        assert first.secret.get_secret_value() == one_time
        assert one_time not in repr(first)
        replay = client.reseller.create_key("sub-1", name="Gateway", idempotency_key="setup-key")
        assert replay.key.id == first.key.id
        assert replay.secret is None and replay.secret_available is False


def test_webhook_authenticates_the_original_bytes_and_signed_identity_within_the_clock_window():
    body = b'{"id":"evt_1","type":"usage.settled","created_at":"2026-01-01T00:00:00Z","data":{"net_usd":"0.030000"}}'
    headers = {
        "X-Event-ID": "evt_1",
        "X-Event-Timestamp": "1767225600",
        "X-Event-Signature": "v1=2984a0d05f1a2a3b47853f47dec50eb91e1921d46e3beaeb848d2a65dd345016",
    }
    secret = "example-signing-secret"
    event = verify_webhook(body, headers, secret=secret, now=1767225610)
    assert event.id == "evt_1"
    with pytest.raises(ValueError, match="signature"):
        verify_webhook(body.replace(b"0.03", b"1000"), headers, secret=secret, now=1767225610)
    with pytest.raises(ValueError, match="expired"):
        verify_webhook(body, headers, secret=secret, now=1767226500)
    with pytest.raises(ValueError, match="event ID"):
        verify_webhook(body, {**headers, "X-Event-ID": "evt_2"}, secret=secret, now=1767225610)
