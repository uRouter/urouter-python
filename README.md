# uRouter for Python

Typed synchronous and asynchronous access to uRouter. Discover model prices, stream Responses, review function calls in your application, and recover accepted requests and media jobs by ID.

[SDK guide](https://urouter.net/developer/sdk/python) · [API reference](https://urouter.net/assets/docs/openapi.json) · [Examples](examples/)

## Install

Requires Python 3.10 or later and Git. Install the tagged source release in a virtual environment. The Python distribution is `urouter-inference` and its import is `urouter_inference`.

```sh
python -m pip install "urouter-inference @ git+https://github.com/uRouter/urouter-python.git@v0.1.0"
```

## First request

Create a server-side API key and add paid credit in the [uRouter developer dashboard](https://urouter.net/developer/api-keys). Set `UROUTER_API_KEY` in your environment. Run `python examples/catalog.py` from a source checkout to list available text models and current credit requirements. Set `UROUTER_MODEL` to an exact model ID from that list.

```python
import os
from uuid import uuid4

from urouter_inference import URouter

with URouter() as client:
    key = str(uuid4())
    print(f"Idempotency-Key {key}", flush=True)
    response = client.responses.create(
        model=os.environ["UROUTER_MODEL"],
        input="Explain DNS in one sentence.",
        max_output_tokens=128,
        idempotency_key=key,
    )
    print(response.output_text)
    print(response.status, response.http_request_id)
```

`URouter` and `AsyncURouter` use `https://api.urouter.net/v1`. Override with `base_url=` or `UROUTER_BASE_URL` for a verified compatible endpoint. Accept the default 120-second HTTP timeout or supply `timeout=` with a number or an `httpx.Timeout`. Context managers release connections. Applications with long-lived clients can call `close()` or `await aclose()` on shutdown.

## Live prices and credit

`client.models.list(max_tokens=128)` returns a typed catalog. Personal model records expose rates, units, limits, feature flags and availability under `model.urouter`. Dollar amounts retain their exact decimal strings. Convert them with `decimal.Decimal` for calculations. Read each rate's unit before applying it to usage. The selected `required_credit.usd` is an authorization hold, and a missing value means a hold is unavailable. Check `page.catalog.stale` before selecting a model.

Managed customer keys receive flat `CustomerModel` records with final customer rates and a pagination cursor. Customer quote requests use the exact payload and protocol. Pass the quote ID as `price_quote=` when submitting the identical request before expiry. [Model discovery](https://urouter.net/assets/docs/models.md) · [Customer quotes](https://urouter.net/assets/docs/resellers.md)

## Stream text and tools

```python
import asyncio
import os
from urouter_inference import AsyncURouter


async def main():
    async with AsyncURouter() as client:
        async with client.responses.stream(
            model=os.environ["UROUTER_MODEL"], input="What is refraction?", max_output_tokens=128
        ) as events:
            async for event in events:
                if event.type == "response.output_text.delta":
                    print(event.delta, end="", flush=True)
                elif event.response and event.type in {
                    "response.completed",
                    "response.incomplete",
                    "response.failed",
                }:
                    print(f"\n{event.response.status}  request {event.http_request_id}")


asyncio.run(main())
```

`with client.responses.stream(...) as events` provides the same event types for synchronous callers. A terminal event includes the final response and completed tool arguments. `APIError` carries service-reported stream errors, `TransportError` covers broken connections, and `ProtocolError` covers a stream that ends before its terminal event.

For a tool turn, provide a function definition and inspect `response.function_calls`. `resolve_tool_call` accepts an allowlist of local handlers and a review callback. The callback returns `ToolDecision.approve()`, `ToolDecision.edit(arguments)`, or `ToolDecision.cancel()`. A cancellation produces a result with the original call ID and skips handler execution. Validate the reviewed arguments in your handler. Namespaced tools use a `(namespace, name)` handler key.

With `store=True`, a completed or incomplete response can be continued for 24 hours from acceptance. Send the results with `previous_response_id=first.id` and a fresh idempotency key for the new turn. For stateless continuations, replay the original conversation and output items in order, followed by the tool results. Each generation is billed separately. [Interactive approval example](examples/review_tools.py) · [Responses reference](https://urouter.net/assets/docs/responses.md)

Chat Completions has a separate `client.chat.completions.stream(...)` context manager. Read text from `chunk.choices[].delta.content` and tool arguments from the corresponding indexed tool-call deltas. Set `stream_options={"include_usage": True}` to request the final usage chunk. The iterator finishes at the protocol's `[DONE]` marker.

For legacy Completions and the Messages API, point a compatible OpenAI or Anthropic client at the published API base. The first-party Python client exposes the resources listed below. [Text protocols](https://urouter.net/assets/docs/chat.md) · [Messages setup](https://urouter.net/assets/docs/messages.md)

## Recover requests and media

Save an idempotency key per logical operation before submission. Successful responses expose `http_request_id` and exceptions carry `request_id` when available. The SDK issues each generation once. After a timeout or unknown outcome, inspect the existing request or job. Keep the original key and payload together.

```python
import os
from urouter_inference import URouter

with URouter() as client:
    status = client.requests.retrieve(os.environ["UROUTER_REQUEST_ID"])
    print(status.state, status.financial_state, status.reserved_usd, status.settled_usd)
```

Execution, payment and artifact delivery have separate states. A null `settled_usd` means the charge is unknown. Read a job with `client.media.get_job("video", job_id)` and download an artifact once `result_state == "ready"`. Use the artifact's `artifact_index`. `cancel_job` requests cancellation and returns the updated job. [Recovery guide](https://urouter.net/assets/docs/errors.md) · [Job download example](examples/media_job.py)

### Recover speech

Use the inference key that owns the job. From a source checkout, this command makes read-only requests until the audio is ready and saves it to a new file.

```sh
python examples/recover_speech.py --job-id "$UROUTER_SPEECH_JOB_ID" --output speech.wav
```

To generate a WAV saying “Hello from uRouter,” choose a model and voice from the speech catalog. Save a unique idempotency key with the model, voice and input before submitting. The example sends one paid request. If the API returns `409 outcome_unknown` with a job ID, it prints the IDs and calls `client.media.recover_speech(job_id, timeout=120)`. Use the printed job ID to resume a timed-out download.

```sh
export UROUTER_SPEECH_IDEMPOTENCY_KEY="my-welcome-message-v1"
python examples/recover_speech.py --model "$UROUTER_SPEECH_MODEL" \
  --voice "$UROUTER_SPEECH_VOICE" --output welcome.wav
```

In your own application, `APIError.speech_job_id` exposes a verified job ID from the response headers. If only a request ID is available, look up that request and retain the original key and payload while its outcome is unresolved. [Speech reference](https://urouter.net/assets/docs/speech.md)

## Resources

| Resource | Operations |
| --- | --- |
| `client.models`, `client.key` | Discover current models and inspect the bearer key |
| `client.responses` | Create, stream, retrieve and delete Responses |
| `client.chat.completions` | Create JSON chat completions and stream typed text, usage and tool-call chunks |
| `client.requests` | Recover an owned request's execution and financial state |
| `client.media` | Generate images and speech, create and recover video/music jobs, request cancellation and download owned results |
| `client.customer` | Managed customer quotes, balances, usage, receipts, services and deposits |
| `client.reseller` | Enrolled reseller catalog, pricing, customers, scoped keys, balances, earnings and approved withdrawal operations |

Keep the management key on the server. A reseller's `catalog()` returns the final customer price with markup already included. `owner_models()` returns owner-only price comparisons. Bind managed subaccounts to your authenticated customer identity. Signing integrations can call `verify_webhook(raw_body, headers, secret=...)` on the original bytes and deduplicate accepted events by ID. [Reseller reference](https://urouter.net/assets/docs/resellers.md) · [Catalog pagination example](examples/reseller_catalog.py)

## Verification

```sh
python -m pip install -e '.[dev]'
python -m pytest -q --ignore=tests/live
ruff check .
```

The offline suite runs without credentials. It replays shared API exchanges, including a split UTF-8 function-call stream, an ambiguous charge, an artifact waiting on settlement and a one-time key replay.

From a source checkout, use a funded server-side test key and a tool-capable text model to verify a release against the live API. The required live test submits three text generations capped at 64 output tokens each. It reads and deletes the stored tool turn, checks billing recovery and validates async SSE delivery. It prints the idempotency key for each submission. Set `UROUTER_LIVE_RUN_ID` to a stable unique identifier when tracking a verification run.

```sh
UROUTER_LIVE=1 python -m pytest -q -s tests/live
```

`UROUTER_CUSTOMER_KEY` enables the customer quote test. `UROUTER_RESELLER_KEY` enables read-only enrollment and catalog checks. `UROUTER_TEST_MUSIC_JOB_ID` and `UROUTER_VIDEO_JOB_ID` enable recovery of existing owned jobs and content verification for retained ready artifacts. Set `UROUTER_TEST_SPEECH_MODEL` to enable one additional paid three-word WAV generation using voice Alex. That test requires a matching fresh catalog hold at or below USD 0.02. Configure these with the matching credentials in the release verification environment.

Set `UROUTER_TEST_CHAT_STREAM=1` to verify an additional live Chat Completions stream with usage. For a release, run **Live release verification** on the candidate branch commit, then tag that exact commit after the workflow succeeds. Reusable workflows can invoke `.github/workflows/release-check.yml` before creating the release tag.

## License

[MIT](LICENSE)
