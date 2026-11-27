"""Read final customer prices using an enrolled reseller's management credential.

Set UROUTER_RESELLER_KEY in the server environment.

    python examples/reseller_catalog.py --kind text --limit 30 --page-size 10
"""

import argparse
import json
import os

from urouter_inference import URouter
from urouter_inference.resource_types import CatalogFilter


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--kind", choices=["text", "image", "video", "audio"], default="text")
    parser.add_argument("--limit", type=int, default=10, help="Maximum total models to print")
    parser.add_argument("--page-size", type=int, default=25, help="Models per request (1 to 100)")
    args = parser.parse_args()
    if args.limit < 1 or not 1 <= args.page_size <= 100:
        parser.error("Choose a positive limit and a page size between 1 and 100.")
    key = os.environ.get("UROUTER_RESELLER_KEY")
    if not key:
        parser.error("Set UROUTER_RESELLER_KEY to an enrolled reseller management credential.")

    with URouter(api_key=key) as client:
        remaining = args.limit
        cursor = None
        while remaining > 0:
            filters: CatalogFilter = {"kind": args.kind, "limit": min(remaining, args.page_size)}
            if cursor is not None:
                filters["after"] = cursor
            page = client.reseller.catalog(**filters)
            for model in page.data:
                print(
                    json.dumps(
                        {
                            "model": model.id,
                            "availability": model.availability,
                            "rates": {
                                name: rate.model_dump() for name, rate in model.rates.items()
                            },
                            "quote_required": model.quote_required,
                            "minimum_credit_usd": model.minimum_credit.usd
                            if model.minimum_credit
                            else None,
                            "catalog_version": page.catalog.version,
                            "catalog_stale": page.catalog.stale,
                        }
                    )
                )
            remaining -= len(page.data)
            if page.next_cursor is None:
                break
            if page.next_cursor == cursor or not page.data:
                raise SystemExit("The catalog returned a cursor without advancing the page.")
            cursor = page.next_cursor


if __name__ == "__main__":
    main()
