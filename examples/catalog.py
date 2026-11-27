"""List available text models and the credit needed for 64 output tokens."""

from decimal import Decimal

from urouter_inference import Model, URouter

with URouter() as client:
    page = client.models.list(max_tokens=64)

if page.catalog.stale:
    raise SystemExit("The catalog is stale. Check again before selecting a model.")

for model in page.data:
    if isinstance(model, Model) and model.urouter.text_available:
        hold = model.urouter.required_credit
        rate = model.urouter.rates.get("input_token")
        if hold and rate:
            print(f"{model.id}  input USD {Decimal(rate.usd)}/{rate.unit}  hold USD {hold.usd}")
