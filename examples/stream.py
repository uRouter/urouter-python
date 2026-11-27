"""Stream one generation using UROUTER_MODEL and UROUTER_API_KEY."""

import asyncio
import os
import sys
from uuid import uuid4

from urouter_inference import AsyncURouter, URouterError


async def main() -> None:
    key = str(uuid4())
    print(f"Idempotency-Key {key}", file=sys.stderr, flush=True)
    async with AsyncURouter() as client:
        async with client.responses.stream(
            model=os.environ["UROUTER_MODEL"],
            input="Explain a rainbow in one sentence.",
            max_output_tokens=128,
            idempotency_key=key,
        ) as events:
            async for event in events:
                if event.type == "response.created":
                    print(f"Request {event.http_request_id}", file=sys.stderr)
                elif event.type == "response.output_text.delta":
                    print(event.delta or "", end="", flush=True)
                elif event.response and event.type in {
                    "response.completed",
                    "response.incomplete",
                    "response.failed",
                }:
                    print(f"\n{event.response.status}", file=sys.stderr)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except URouterError as error:
        raise SystemExit(f"{error}. Request {error.request_id}") from None
