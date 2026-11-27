"""Inspect an existing job, optionally downloading one ready artifact.

Set UROUTER_API_KEY to the inference credential that owns the job.

    python examples/media_job.py video JOB_ID
    python examples/media_job.py video JOB_ID --index 0 --output kite.mp4
"""

import argparse
import json
import os
from pathlib import Path

from urouter_inference import URouter


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("kind", choices=["speech", "music", "video"])
    parser.add_argument("job_id")
    parser.add_argument("--index", type=int, default=0, help="Artifact index to download")
    parser.add_argument("--output", type=Path, help="New local file for the selected artifact")
    args = parser.parse_args()
    if not os.environ.get("UROUTER_API_KEY"):
        parser.error("Set UROUTER_API_KEY to the credential that owns this job.")

    with URouter() as client:
        job = client.media.get_job(args.kind, args.job_id)
        print(
            json.dumps(
                {
                    "job_id": job.id,
                    "execution": job.status,
                    "financial_state": job.financial_state,
                    "reserved_usd": job.reserved_usd,
                    "settled_usd": job.settled_usd,
                    "result_state": job.result_state,
                    "result_expires_at": job.result_expires_at,
                    "artifact_indices": [item.artifact_index for item in job.results],
                },
                indent=2,
            )
        )
        if args.output is None:
            return
        if job.result_state != "ready":
            raise SystemExit(f"Artifact delivery state is {job.result_state}.")
        if not any(item.artifact_index == args.index for item in job.results):
            raise SystemExit(f"Job {job.id} has no artifact at index {args.index}.")
        file = client.media.download(job.kind, job.id, args.index)
        with args.output.open("xb") as destination:
            destination.write(file.content)
        print(f"Saved {len(file.content)} bytes ({file.content_type}) to {args.output}")


if __name__ == "__main__":
    main()
