"""Recover a paid speech submission that completed after its synchronous response deadline."""

import asyncio
import io
import json
import time
import wave

import httpx
import pytest

from urouter_inference import APIError, AsyncURouter, ProtocolError, URouter, URouterError

JOB_ID = "job_" + "1" * 32
REQUEST_ID = "req_" + "2" * 32
BASE_URL = "https://speech.example/v1"
SPEECH_PATH = "/v1/audio/speech"
JOB_PATH = f"{SPEECH_PATH}/jobs/{JOB_ID}"
ARTIFACT_PATH = f"{JOB_PATH}/artifacts/0"
SPEECH = {
    "model": "example-voice",
    "voice": "A",
    "input": "A short sample.",
    "response_format": "wav",
}


def wave_sample() -> bytes:
    data = io.BytesIO()
    with wave.open(data, "wb") as audio:
        audio.setparams((1, 2, 8000, 8, "NONE", "not compressed"))
        audio.writeframes(bytes(16))
    return data.getvalue()


def accepted_error(headers, *, status=409, code="outcome_unknown"):
    return httpx.Response(
        status,
        headers={"X-Request-ID": REQUEST_ID, "X-Should-Retry": "false", **headers},
        json={
            "error": {
                "type": "invalid_request_error",
                "code": code,
                "message": "Original operation under review.",
                "request_id": REQUEST_ID,
            }
        },
    )


def job(*, status="succeeded", result_state="awaiting_settlement", results=None):
    settled = result_state in {"ready", "expired"}
    return {
        "id": JOB_ID,
        "object": "media.job",
        "kind": "speech",
        "model": SPEECH["model"],
        "status": status,
        "cancel_requested": False,
        "financial_state": "settled" if settled else "held",
        "reserved_usd": "0" if settled else "0.005",
        "settled_usd": "0.002" if settled else None,
        "result_state": result_state,
        "result_expires_at": "2099-01-01T00:00:00Z" if settled else None,
        "results": [] if results is None else results,
    }


def descriptor(content: bytes):
    return {
        "artifact_index": 0,
        "content_type": "audio/wav",
        "bytes": len(content),
        "duration_seconds": 0.001,
        "download_path": ARTIFACT_PATH,
    }


@pytest.mark.parametrize(
    "async_client", [False, True], ids=["sync-relative-location", "async-job-header"]
)
def test_accepted_speech_recovers_original_audio_after_settlement(async_client):
    audio = wave_sample()
    exchanges = []

    def gateway(request):
        assert request.url.host == "speech.example"
        assert request.headers["authorization"] == "Bearer example-owner-key"
        exchanges.append((request.method, request.url.path))
        if exchanges == [("POST", SPEECH_PATH)]:
            assert request.headers["Idempotency-Key"] == "reviewed-speech-action"
            assert json.loads(request.content) == SPEECH
            hints = {"X-Job-ID": JOB_ID} if async_client else {"Location": f"speech/jobs/{JOB_ID}"}
            return accepted_error(hints)
        if request.method != "GET":
            pytest.fail("Recovery dispatched another generation")
        if request.url.path == JOB_PATH:
            if exchanges.count(("GET", JOB_PATH)) == 1:
                return httpx.Response(200, json=job())
            return httpx.Response(200, json=job(result_state="ready", results=[descriptor(audio)]))
        assert request.url.path == ARTIFACT_PATH
        return httpx.Response(200, headers={"Content-Type": "audio/wav"}, content=audio)

    options = {
        "api_key": "example-owner-key",
        "base_url": BASE_URL,
        "transport": httpx.MockTransport(gateway),
    }
    if async_client:

        async def run():
            async with AsyncURouter(**options) as client:
                with pytest.raises(APIError) as error:
                    await client.media.create_speech(
                        **SPEECH, idempotency_key="reviewed-speech-action"
                    )
                assert error.value.request_id == REQUEST_ID
                assert error.value.speech_job_id == JOB_ID
                return await client.media.recover_speech(error.value.speech_job_id)

        result = asyncio.run(run())
    else:
        with URouter(**options) as client:
            with pytest.raises(APIError) as error:
                client.media.create_speech(**SPEECH, idempotency_key="reviewed-speech-action")
            assert error.value.request_id == REQUEST_ID
            assert error.value.speech_job_id == JOB_ID
            result = client.media.recover_speech(error.value.speech_job_id)

    assert exchanges == [
        ("POST", SPEECH_PATH),
        ("GET", JOB_PATH),
        ("GET", JOB_PATH),
        ("GET", ARTIFACT_PATH),
    ]
    assert result.content == audio and result.content_type == "audio/wav"
    assert result.job_id == JOB_ID


@pytest.mark.parametrize(
    "status,code,headers",
    [
        (409, "outcome_unknown", {"Location": f"https://elsewhere.example{JOB_PATH}"}),
        (409, "outcome_unknown", {"Location": f"//elsewhere.example{JOB_PATH}"}),
        (409, "invalid_request", {"X-uRouter-Job-ID": JOB_ID}),
        (503, "outcome_unknown", {"X-uRouter-Job-ID": JOB_ID}),
    ],
)
def test_error_exposes_only_owned_speech_recovery_hints(status, code, headers):
    def gateway(request):
        assert request.url.host == "speech.example"
        return accepted_error(headers, status=status, code=code)

    with URouter(
        api_key="example-owner-key", base_url=BASE_URL, transport=httpx.MockTransport(gateway)
    ) as client:
        with pytest.raises(APIError) as error:
            client.media.create_speech(**SPEECH, idempotency_key="synthetic-speech")
        assert error.value.speech_job_id is None


@pytest.mark.parametrize(
    "state,delivery,terminal",
    [
        ("failed", "unavailable", "failed"),
        ("succeeded", "expired", "expired"),
    ],
)
def test_terminal_state_stops_recovery_without_fetching_an_artifact(state, delivery, terminal):
    calls = []

    def gateway(request):
        calls.append((request.method, request.url.path))
        assert calls == [("GET", JOB_PATH)]
        return httpx.Response(200, json=job(status=state, result_state=delivery))

    with URouter(base_url=BASE_URL, transport=httpx.MockTransport(gateway)) as client:
        with pytest.raises(URouterError, match=terminal):
            client.media.recover_speech(JOB_ID)


def test_pending_job_reaches_bounded_recovery_deadline(monkeypatch):
    elapsed = 0.0

    def sleep(seconds):
        nonlocal elapsed
        assert seconds > 0
        elapsed += seconds

    monkeypatch.setattr(time, "monotonic", lambda: elapsed)
    monkeypatch.setattr(time, "sleep", sleep)
    count = 0

    def gateway(request):
        nonlocal count
        assert (request.method, request.url.path) == ("GET", JOB_PATH)
        count += 1
        assert count < 20, "Recovery kept polling past its deadline"
        return httpx.Response(200, json=job(status="running", result_state="unavailable"))

    with URouter(base_url=BASE_URL, transport=httpx.MockTransport(gateway)) as client:
        with pytest.raises(TimeoutError):
            client.media.recover_speech(JOB_ID, timeout=1.75)
    assert count >= 1
    assert elapsed == pytest.approx(1.75)


@pytest.mark.parametrize("mismatch", ["content-type", "length"])
def test_mismatched_artifact_is_never_returned_as_recovered_audio(mismatch):
    audio = wave_sample()

    def gateway(request):
        assert request.method == "GET"
        if request.url.path == JOB_PATH:
            return httpx.Response(200, json=job(result_state="ready", results=[descriptor(audio)]))
        assert request.url.path == ARTIFACT_PATH
        if mismatch == "content-type":
            return httpx.Response(200, headers={"Content-Type": "image/png"}, content=audio)
        return httpx.Response(200, headers={"Content-Type": "audio/wav"}, content=audio[:4])

    with URouter(base_url=BASE_URL, transport=httpx.MockTransport(gateway)) as client:
        with pytest.raises(ProtocolError):
            client.media.recover_speech(JOB_ID)
