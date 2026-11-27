"""Opt in with UROUTER_LIVE=1, UROUTER_API_KEY and UROUTER_MODEL.

A successful run submits three text generations, each capped at 64 output
tokens. Use a personal key and a text model that supports function tools.
The optional reseller, customer and existing media job checks submit zero
generations. Run pytest -s tests/live to see recovery IDs as they arrive.
"""

from __future__ import annotations

import asyncio
import os
import re
from contextlib import contextmanager
from decimal import Decimal
from uuid import uuid4

import pytest

from urouter_inference import AsyncURouter, ToolDecision, URouter, resolve_tool_call
from urouter_inference.errors import APIError, URouterError
from urouter_inference.types import FunctionTool, Model

pytestmark = pytest.mark.skipif(
    os.environ.get("UROUTER_LIVE") != "1",
    reason="Set UROUTER_LIVE=1 to run paid live checks.",
)

TOKEN_LIMIT = 64
LOOKUP: FunctionTool = {
    "type": "function",
    "name": "lookup_sample",
    "description": "Return the sample code from this test application's local table.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}


@pytest.fixture(scope="module", autouse=True)
def configured_model() -> str:
    if not os.environ.get("UROUTER_API_KEY") or not os.environ.get("UROUTER_MODEL"):
        pytest.fail("Live checks require UROUTER_API_KEY and UROUTER_MODEL.")
    return os.environ["UROUTER_MODEL"]


@pytest.fixture(scope="module")
def run_id() -> str:
    return os.environ.get("UROUTER_LIVE_RUN_ID") or uuid4().hex


def log_request(request_id: str | None) -> None:
    if request_id and re.fullmatch(r"req_[a-fA-F0-9]{32}", request_id):
        print(f"request_id={request_id}", flush=True)


@contextmanager
def generation(run_id: str, step: str):
    # One key for each operation in this run, including a test-runner rerun.
    key = f"python-live-{run_id}-{step}"
    print(f"operation={step} idempotency_key={key}", flush=True)
    try:
        yield key
    except URouterError as error:
        log_request(error.request_id)
        raise


def test_responses_round_trip(configured_model: str, run_id: str) -> None:
    with URouter() as client:
        identity = client.key.retrieve()
        if not identity.prefix:
            pytest.fail("The key inspection endpoint returned no public key prefix.")

        page = client.models.list(max_tokens=TOKEN_LIMIT)
        assert not page.catalog.stale
        entry = next((m for m in page.data if m.id == configured_model), None)
        if not isinstance(entry, Model):
            pytest.fail("Set UROUTER_MODEL to a model in the personal catalog.")
        assert entry.urouter.availability == "available" and entry.urouter.text_available
        assert entry.urouter.required_credit is not None
        assert entry.urouter.required_credit.output_tokens == TOKEN_LIMIT
        assert Decimal(entry.urouter.required_credit.usd) >= 0
        assert any(rate.unit for rate in entry.urouter.rates.values())

        with generation(run_id, "tool") as key:
            first = client.responses.create(
                model=configured_model,
                input="Use lookup_sample once and tell me the exact code it returns.",
                tools=[LOOKUP],
                tool_choice={"type": "function", "name": "lookup_sample"},
                max_output_tokens=TOKEN_LIMIT,
                store=True,
                idempotency_key=key,
            )
        try:
            log_request(first.http_request_id)
            assert first.status == "completed"
            assert first.http_request_id
            status = client.requests.retrieve(first.http_request_id)
            assert status.model == configured_model
            assert status.state == "succeeded"
            assert status.financial_state in ("none", "held", "settled", "released")
            if status.financial_state == "settled":
                assert status.settled_usd is not None and Decimal(status.settled_usd) >= 0

            saved = client.responses.retrieve(first.id)
            assert len(saved.function_calls) == 1
            call = saved.function_calls[0]
            assert call.call_id == first.function_calls[0].call_id
            assert call.name == "lookup_sample"

            # An explicit local policy approves this fixture's read-only, no-argument lookup.
            token = "RIVER" + run_id[:6].upper()

            def review(proposed, arguments):
                if proposed.name == "lookup_sample" and not arguments:
                    return ToolDecision.approve()
                return ToolDecision.cancel()

            result = resolve_tool_call(
                call, handlers={"lookup_sample": lambda args: token}, review=review
            )
            assert result["call_id"] == call.call_id and result["output"] == token
            with generation(run_id, "followup") as key:
                reply = client.responses.create(
                    model=configured_model,
                    previous_response_id=saved.id,
                    input=[result],
                    tools=[LOOKUP],
                    tool_choice="none",
                    instructions="Reply with only the exact sample code from the tool result.",
                    max_output_tokens=TOKEN_LIMIT,
                    idempotency_key=key,
                )
            log_request(reply.http_request_id)
            assert reply.status == "completed"
            assert token in reply.output_text.upper()
        finally:
            deleted = client.responses.delete(first.id)
            assert deleted.id == first.id and deleted.deleted
        with pytest.raises(APIError) as missing:
            client.responses.retrieve(first.id)
        assert missing.value.status_code == 404

    asyncio.run(stream_one_response(configured_model, run_id))


async def stream_one_response(model: str, run_id: str) -> None:
    chunks: list[str] = []
    completed = None
    async with AsyncURouter() as client:
        with generation(run_id, "stream") as key:
            async with client.responses.stream(
                model=model,
                input="Reply with just the word HELLO.",
                max_output_tokens=TOKEN_LIMIT,
                idempotency_key=key,
            ) as events:
                async for event in events:
                    if event.type == "response.created":
                        log_request(event.http_request_id)
                    elif event.type == "response.output_text.delta" and event.delta is not None:
                        chunks.append(event.delta)
                    elif event.type == "response.completed":
                        completed = event.response
    assert completed is not None and completed.status == "completed"
    assert completed.output_text.strip()
    assert "".join(chunks) == completed.output_text


def test_customer_quote(configured_model: str, run_id: str) -> None:
    if not os.environ.get("UROUTER_CUSTOMER_KEY"):
        pytest.skip("Set UROUTER_CUSTOMER_KEY for a scoped customer quote.")
    payload = {"model": configured_model, "input": "Hello", "max_output_tokens": TOKEN_LIMIT}
    with URouter(api_key=os.environ["UROUTER_CUSTOMER_KEY"]) as client:
        quote = client.customer.quote(
            "text", payload, protocol="responses", idempotency_key=f"python-live-{run_id}-quote"
        )
        assert quote.model == configured_model and quote.kind == "text"
        assert quote.currency == "USD"
        assert Decimal(quote.maximum_authorization_usd) >= 0
        assert quote.id and quote.expires_at and quote.request_header.lower() == "x-price-quote"


def test_reseller_catalog() -> None:
    if not os.environ.get("UROUTER_RESELLER_KEY"):
        pytest.skip("Set UROUTER_RESELLER_KEY for read-only reseller discovery.")
    with URouter(api_key=os.environ["UROUTER_RESELLER_KEY"]) as client:
        enrollment = client.reseller.enrollment()
        assert enrollment.status == "active"
        page = client.reseller.catalog(kind="text", limit=1)
        assert not page.catalog.stale
        assert len(page.data) == 1
        assert page.data[0].rates


@pytest.mark.parametrize(
    ("kind", "variable"),
    [("video", "UROUTER_VIDEO_JOB_ID"), ("music", "UROUTER_TEST_MUSIC_JOB_ID")],
)
def test_existing_media_job(kind: str, variable: str) -> None:
    job_id = os.environ.get(variable)
    if not job_id:
        pytest.skip(f"Set {variable} to inspect an existing owned {kind} job.")
    with URouter() as client:
        job = client.media.get_job(kind, job_id)
        assert job.id == job_id and job.kind == kind
        if job.result_state != "ready":
            pytest.fail(
                f"Expected a retained ready artifact, got result_state={job.result_state!r}."
            )
        assert job.results
        artifact = job.results[0]
        file = client.media.download(kind, job.id, artifact.artifact_index)
        media_type = file.content_type.partition(";")[0]
        # Failures report sizes only; keep downloaded bytes out of test output.
        if (
            media_type != artifact.content_type
            or len(file.content) != artifact.bytes
            or not artifact.bytes
        ):
            pytest.fail("Artifact length or content type differs from the job description.")
        print(f"artifact_bytes={len(file.content)} content_type={media_type}", flush=True)


def test_create_speech(run_id: str) -> None:
    """Submit one opt-in speech operation after checking its parameter-specific hold."""
    model_id = os.environ.get("UROUTER_TEST_SPEECH_MODEL")
    if not model_id:
        pytest.skip("Set UROUTER_TEST_SPEECH_MODEL to generate one short WAV clip.")
    phrase = "Hello from uRouter."
    voice = "Alex"
    with URouter(timeout=180.0) as client:
        page = client.models.list(
            kind="audio", characters=len(phrase), voice=voice, response_format="wav"
        )
        entry = next((m for m in page.data if m.id == model_id), None)
        if (
            page.catalog.stale
            or not isinstance(entry, Model)
            or entry.urouter.availability != "available"
        ):
            pytest.fail("Speech requires a fresh personal catalog entry for the selected model.")
        hold = entry.urouter.required_credit
        if (
            hold is None
            or hold.parameters is None
            or hold.parameters.voice != voice
            or hold.parameters.response_format != "wav"
            or not Decimal("0") <= Decimal(hold.usd) <= Decimal("0.02")
        ):
            pytest.fail(
                "The selected voice and WAV format require a verified hold at or below USD 0.02."
            )
        with generation(run_id, "speech") as key:
            try:
                speech = client.media.create_speech(
                    model=model_id,
                    input=phrase,
                    voice=voice,
                    response_format="wav",
                    idempotency_key=key,
                )
            except APIError as error:
                job_id = error.speech_job_id
                if job_id is None:
                    raise
                log_request(error.request_id)
                print(f"recovering_speech_job={job_id}", flush=True)
                speech = client.media.recover_speech(job_id, timeout=150.0)
        log_request(speech.request_id)
        if not (
            speech.content_type.partition(";")[0] in {"audio/wav", "audio/wave", "audio/x-wav"}
            and len(speech.content) > 44
            and speech.content[:4] == b"RIFF"
            and speech.content[8:12] == b"WAVE"
        ):
            pytest.fail("Speech returned an invalid WAV artifact or content type.")
        assert speech.job_id
        job = client.media.get_job("speech", speech.job_id)
        assert job.id == speech.job_id and job.result_state == "ready"
        print(f"speech_bytes={len(speech.content)} content_type={speech.content_type}", flush=True)


def test_chat_completions_stream(configured_model: str, run_id: str) -> None:
    if os.environ.get("UROUTER_TEST_CHAT_STREAM") != "1":
        pytest.skip("Set UROUTER_TEST_CHAT_STREAM=1 for one live Chat Completions stream.")
    fragments: list[str] = []
    usage = None
    finish_reason = None
    with URouter() as client:
        with generation(run_id, "chat-stream") as key:
            with client.chat.completions.stream(
                model=configured_model,
                messages=[{"role": "user", "content": "Reply with just the word HELLO."}],
                max_tokens=TOKEN_LIMIT,
                stream_options={"include_usage": True},
                idempotency_key=key,
            ) as chunks:
                for index, chunk in enumerate(chunks):
                    if index == 0:
                        log_request(chunk.http_request_id)
                    if chunk.usage:
                        usage = chunk.usage
                    for choice in chunk.choices:
                        if choice.delta.content:
                            fragments.append(choice.delta.content)
                        if choice.finish_reason:
                            finish_reason = choice.finish_reason
    assert "".join(fragments).strip()
    assert finish_reason == "stop"
    assert usage is not None and usage.total_tokens > 0
