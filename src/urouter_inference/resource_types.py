"""Media, customer-account and reseller types. Monetary amounts retain wire precision."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import Field, SecretStr
from typing_extensions import TypedDict

from .types import APIModel, CatalogMetadata, CustomerModel, Rate

JobKind = Literal["video", "music", "speech"]
CancellableKind = Literal["video", "music"]
QuoteKind = Literal["text", "image", "video", "music", "speech"]
QuoteProtocol = Literal["chat_completions", "responses", "messages", "completions"]
SpeechFormat = Literal["mp3", "wav", "flac", "opus", "aac"]


class CatalogFilter(TypedDict, total=False):
    kind: Literal["text", "image", "video", "audio"]
    search: str
    creator: str
    limit: int
    after: str
    max_tokens: int
    n: int
    size: str
    duration_seconds: int
    characters: int
    source_image: bool
    voice: str
    response_format: str


class PeriodFilter(TypedDict, total=False):
    range: Literal["day", "week", "month", "lifetime"]
    from_: str
    to: str


class EarningsFilter(PeriodFilter, total=False):
    bucket: Literal["day", "model", "none", "hour"]


class UsageFilter(PeriodFilter, total=False):
    bucket: Literal["hour", "day", "week", "month", "model", "key", "channel", "outcome", "none"]
    key_id: str
    model: str
    channel: Literal["chat", "api"]


class SubaccountFilter(PeriodFilter, total=False):
    status: Literal["active", "paused", "archived", "all"]
    search: str
    after: str
    limit: int


class SubaccountUpdate(TypedDict, total=False):
    name: str
    external_id: str | None
    status: Literal["active", "paused", "archived"]
    model_ids: list[str] | None
    daily_limit_usd: str | None
    lifetime_limit_usd: str | None


class Image(APIModel):
    b64_json: str = Field(repr=False)


class ImageResult(APIModel):
    created: int
    data: list[Image]


@dataclass(frozen=True)
class MediaFile:
    content: bytes = field(repr=False)
    content_type: str
    request_id: str | None
    job_id: str | None
    location: str | None


class Artifact(APIModel):
    artifact_index: int
    content_type: str
    bytes: int
    duration_seconds: float | None = None
    width: int | None = None
    height: int | None = None
    download_path: str


class JobError(APIModel):
    code: str
    message: str
    retryable: bool | None = None


class MediaJob(APIModel):
    id: str
    object: str
    kind: JobKind
    model: str
    status: str
    cancel_requested: bool
    financial_state: str
    reserved_usd: str
    settled_usd: str | None
    result_state: str
    result_expires_at: str | None
    results: list[Artifact]
    error: JobError | None = None
    result_error: JobError | None = None


class Quote(APIModel):
    id: str
    model: str
    kind: QuoteKind
    maximum_authorization_usd: str
    expires_at: str
    currency: str
    request_header: str


class CustomerBalance(APIModel):
    balance_usd: str
    reserved_usd: str
    available_usd: str
    currency: str


class Deposit(APIModel):
    id: str
    status: str
    credited_usd: str | None
    detected_at: str
    credited_at: str | None
    asset_id: str | None


class Deposits(APIModel):
    data: list[Deposit]
    next_cursor: str | None


class DepositAsset(APIModel):
    asset_id: str = Field(alias="assetId")
    symbol: str
    decimals: int
    minimum: str | None = None
    minimum_usd: str | None = Field(default=None, alias="minimumUsd")


class DepositInstruction(APIModel):
    network_id: str = Field(alias="networkId")
    network_name: str = Field(alias="networkName")
    address: str
    memo: str | None = None
    assets: list[DepositAsset]


class DepositAddresses(APIModel):
    state: str
    instructions: list[DepositInstruction]


class ReceiptIssuer(APIModel):
    name: str
    support_url: str | None = None


class Receipt(APIModel):
    id: str
    request_id: str
    created_at: str
    model: str
    currency: str
    charged_usd: str
    refunded_usd: str
    net_usd: str
    issuer: ReceiptIssuer


class Service(APIModel):
    id: str
    name: str
    kind: str
    availability: str
    execution: str
    rate: Rate | None
    quote_required: bool


class Services(APIModel):
    data: list[Service]
    catalog: CatalogMetadata


class OwnerService(Service):
    wholesale_rate: Rate | None


class OwnerServices(APIModel):
    data: list[OwnerService]
    catalog: CatalogMetadata


class Branding(APIModel):
    name: str | None = None
    api_origin: str | None = Field(default=None, alias="apiOrigin")
    asset_origin: str | None = Field(default=None, alias="assetOrigin")
    support_url: str | None = Field(default=None, alias="supportUrl")


class Enrollment(APIModel):
    id: str
    status: str
    branding: Branding
    permissions: list[str]


class ResellerBalance(APIModel):
    available_usd: str
    pending_usd: str
    reserved_withdrawals_usd: str
    deficit_usd: str
    payout_enabled: bool
    transfer_limit_usd: str
    daily_limit_usd: str
    chain_id: int
    asset: str


class PricingPolicy(APIModel):
    id: str
    version: int
    markup_bps: int
    maximum_markup_bps: int | None = None
    created_at: str


class ReportRange(APIModel):
    from_: str = Field(alias="from")
    to: str
    bucket: str


class EarningsTotals(APIModel):
    customer_charge_usd: str
    wholesale_usd: str
    earnings_usd: str


class EarningsBucket(EarningsTotals):
    bucket: str | None
    requests: str


class Earnings(APIModel):
    as_of: str
    range: ReportRange
    totals: EarningsTotals
    series: list[EarningsBucket]


class RequestCounts(APIModel):
    total: str
    settled: str
    pending: str
    released: str
    rejected: str


class Spend(APIModel):
    confirmed_usd: str
    pending_reserved_usd: str
    refunded_usd: str
    net_usd: str


class TokenCounts(APIModel):
    observed_requests: str
    prompt_tokens: str | None
    completion_tokens: str | None
    total_tokens: str | None


class UsageTotals(APIModel):
    requests: RequestCounts
    spend: Spend
    usage: TokenCounts


class UsageBucket(UsageTotals):
    bucket: str | None


class UsageReport(APIModel):
    as_of: str
    range: ReportRange
    totals: UsageTotals
    series: list[UsageBucket]


class SubaccountUsage(APIModel):
    usage: UsageReport
    earnings: Earnings | None = None
    models: Earnings | None = None


class CustomerModelDetail(APIModel):
    data: CustomerModel
    catalog: CatalogMetadata


class OwnerModel(CustomerModel):
    wholesale_rates: dict[str, Rate]
    projected_margin_rates: dict[str, Rate]


class OwnerCatalog(APIModel):
    data: list[OwnerModel]
    catalog: CatalogMetadata
    next_cursor: str | None


class Subaccount(APIModel):
    id: str
    external_id: str | None
    name: str
    status: str
    model_ids: list[str] | None
    daily_limit_usd: str | None
    lifetime_limit_usd: str | None
    created_at: str


class SubaccountSummary(Subaccount):
    balance_usd: str
    reserved_usd: str
    available_usd: str
    spend_usd: str | None = None
    earnings_usd: str | None = None
    last_active: str | None = None


class Subaccounts(APIModel):
    data: list[SubaccountSummary]
    next_cursor: str | None


class Credit(APIModel):
    paid_balance: str = Field(alias="paidBalance")
    reserved_paid: str = Field(alias="reservedPaid")
    available_paid: str = Field(alias="availablePaid")


class SubaccountDetail(APIModel):
    customer: Subaccount
    credit: Credit
    summary: SubaccountSummary


class SubaccountDeposit(APIModel):
    id: str
    state: str
    amount_usd: str | None = Field(alias="amountUsd")
    detected_at: str = Field(alias="detectedAt")
    credited_at: str | None = Field(alias="creditedAt")
    attention_code: str | None = Field(alias="attentionCode")
    source_asset_id: str | None = Field(alias="sourceAssetId")


class SubaccountDeposits(APIModel):
    items: list[SubaccountDeposit]
    next_cursor: str | None = Field(alias="nextCursor")


class InferenceKey(APIModel):
    id: str
    name: str
    prefix: str
    created_at: str = Field(alias="createdAt")
    revoked_at: str | None = Field(default=None, alias="revokedAt")
    archived_at: str | None = Field(default=None, alias="archivedAt")


class Keys(APIModel):
    keys: list[InferenceKey]


class KeyResult(APIModel):
    key: InferenceKey


class IssuedKey(KeyResult):
    """A successful replay contains metadata only. Access a new secret using get_secret_value()."""

    secret: SecretStr | None = Field(default=None, repr=False)
    secret_available: bool | None = None


class Destination(APIModel):
    id: str
    address: str
    label: str
    approved_at: str
    revoked_at: str | None


class Destinations(APIModel):
    data: list[Destination]


class WithdrawalPolicy(ResellerBalance):
    execution_configured: bool
    fee_usd: str | None
    destinations: list[Destination]


class Withdrawal(APIModel):
    id: str
    amount_usd: str
    fee_usd: str
    net_usd: str
    state: str
    destination: str
    asset: str
    chain_id: int
    transaction_hash: str | None
    transaction_url: str | None
    created_at: str


class Withdrawals(APIModel):
    data: list[Withdrawal]


class WebhookEvent(APIModel):
    id: str
    type: str
    created_at: str
    data: dict[str, Any]
