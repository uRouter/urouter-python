"""Download an existing speech job or submit one short WAV generation."""

import argparse
import os
import sys
from pathlib import Path

from urouter_inference import APIError, URouter, URouterError
from urouter_inference.resource_types import MediaFile

PHRASE = "Hello from uRouter."


def recover(client: URouter, job_id: str) -> MediaFile:
    print(f"Recovering speech job {job_id}", flush=True)
    return client.media.recover_speech(job_id, timeout=120)


def submit(client: URouter, model: str, voice: str, key: str) -> MediaFile:
    print(f"Submitting one WAV request with Idempotency-Key {key}", flush=True)
    try:
        return client.media.create_speech(
            model=model, voice=voice, input=PHRASE, response_format="wav", idempotency_key=key
        )
    except APIError as error:
        if error.status_code != 409 or error.code != "outcome_unknown" or not error.speech_job_id:
            raise
        print(
            f"Speech outcome pending. Request ID {error.request_id or 'unavailable'}.", flush=True
        )
        return recover(client, error.speech_job_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--job-id", help="Read a previously accepted speech job")
    action.add_argument("--model", help="Submit one paid request with this speech model")
    parser.add_argument("--voice", help="A voice supported by the selected model")
    parser.add_argument("--output", type=Path, required=True, help="New file for the audio bytes")
    args = parser.parse_args()
    if not os.environ.get("UROUTER_API_KEY"):
        parser.error("Set UROUTER_API_KEY to the inference key that owns the operation.")
    key = os.environ.get("UROUTER_SPEECH_IDEMPOTENCY_KEY", "")
    if args.model and (not args.voice or not key.strip()):
        parser.error("--model requires --voice and a saved UROUTER_SPEECH_IDEMPOTENCY_KEY.")
    if args.job_id and args.voice:
        parser.error("--voice applies only when submitting a new request.")

    try:
        destination = args.output.open("xb")
    except OSError as error:
        parser.error(f"Choose a writable new output path ({error.strerror}).")
    try:
        with destination, URouter() as client:
            if args.job_id:
                file = recover(client, args.job_id)
            else:
                file = submit(client, args.model, args.voice, key)
            print(
                f"Request ID {file.request_id or 'unavailable'}, "
                f"job ID {file.job_id or args.job_id or 'unavailable'}",
                flush=True,
            )
            destination.write(file.content)
    except BaseException:
        # A later read by job ID can reuse this filename after an interrupted download.
        args.output.unlink(missing_ok=True)
        raise
    print(f"Saved {len(file.content)} bytes ({file.content_type}) to {args.output}")


if __name__ == "__main__":
    try:
        main()
    except URouterError as error:
        print(f"{error} (request ID {error.request_id or 'unavailable'})", file=sys.stderr)
        raise SystemExit(1)
    except TimeoutError as error:
        raise SystemExit(str(error))
