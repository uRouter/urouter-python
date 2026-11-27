"""Public wire models for discovery, inference and request recovery.

Money and timestamps retain their original wire representation. New response
fields remain available as attributes and through Pydantic's model_dump().
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Discriminator, Field, PrivateAttr, Tag
from typing_extensions import Required, TypedDict


class APIModel(BaseModel):
    model_config = ConfigDict(extra="allow", protected_namespaces=())
    _request_id: str | None = PrivateAttr(default=None)

    @property
    def http_request_id(self) -> str | None:
        """Correlation ID from the HTTP response headers, when supplied."""
        return self._request_id


class Rate(APIModel):
    """Exact price for one published unit, e.g. a token, second or image."""

    usd: str
    unit: str


class CreditParameters(APIModel):
    n: int | None = None
    size: str | None = None
    voice: str | None = None
    response_format: str | None = None
    duration_seconds: int | None = None


class RequiredCredit(APIModel):
    """Credit needed to authorize the selected parameters."""

    usd: str
    output_tokens: int | None = None
    parameters: CreditParameters | None = None


class MinimumCredit(APIModel):
    usd: str
    basis: str


class ModelOptions(APIModel):
    durations_seconds: list[int] | None = None
    resolutions: list[str] | None = None
    sizes: list[str] | None = None
    aspect_ratios: list[str] | None = None
    voices: list[str] | None = None
    response_formats: list[str] | None = None
    qualities: list[str] | None = None
    metering: str | None = None
    provider_default_duration: bool | None = None
    lyrics_required: bool | None = None
    prompt_character_limit: int | None = None
    lyrics_character_limit: int | None = None
    min_prompt_length: int | None = None
    speech: bool | None = None
    default_voice: str | None = None
    default_response_format: str | None = None


class ModelPerformance(APIModel):
    tps_p50: float | None = None
    ttft_p50_ms: float | None = None


class ModelPopularity(APIModel):
    requests_7d: int | None = None


class ModelCapabilities(APIModel):
    id: str
    name: str
    availability: str
    context_length: int | None = None
    max_output_tokens: int | None = None
    input_modalities: list[str] | None = None
    output_modalities: list[str] | None = None
    supported_parameters: list[str] | None = None
    supported_features: list[str] | None = None
    text_image_available: bool | None = None
    image_input: bool | None = None
    uncensored: bool | None = None
    rates: dict[str, Rate] = Field(default_factory=dict)
    options: ModelOptions | None = None
    performance: ModelPerformance | None = None
    popularity: ModelPopularity | None = None
    deprecated_at: str | None = None
    sunset_at: str | None = None
    replacement: str | None = None


class ReferencePrice(APIModel):
    id: str
    provider: str
    model_id: str | None = None
    rates: dict[str, Rate]


class CatalogDiscounts(APIModel):
    best_live: str | None = None
    median_live: str | None = None
    best_trusted_live: str | None = None
    historical_best_90d: str | None = None


class ModelDetails(ModelCapabilities):
    creator: str | None = None
    created: int | None = None
    last_known_availability: str | None = None
    text_available: bool | None = None
    image_reference_available: bool | None = None
    image_requires_reference: bool | None = None
    live_rates: dict[str, Rate] | None = None
    references: list[ReferencePrice] | None = None
    direct_reference: str | None = None
    media_reference: dict[str, Rate] | None = None
    discounts: CatalogDiscounts | None = None
    discount_history: list[str | None] | None = None
    required_credit: RequiredCredit | None = None


class Model(APIModel):
    """A personal catalog entry; current pricing and capabilities are in urouter."""

    id: str
    object: Literal["model"] = "model"
    created: int | None = None
    owned_by: str | None = None
    urouter: ModelDetails
    updated_at: str | None = None
    stale: bool | None = None


class PriceComparison(APIModel):
    reference_usd: str
    discount_percent: str | None = None


class CustomerModel(ModelCapabilities):
    """A customer catalog entry with final prices for the authenticated customer."""

    object: Literal["model"] = "model"
    created: int | None = None
    owned_by: str | None = None
    icon_path: str | None = None
    comparisons: dict[str, PriceComparison] = Field(default_factory=dict)
    minimum_credit: MinimumCredit | None = None
    quote_required: bool | None = None


class CatalogMetadata(APIModel):
    version: str
    as_of: str
    stale: bool
    reference_as_of: str | None = None


class CatalogPage(APIModel):
    object: Literal["list"] = "list"
    data: list[Model | CustomerModel]
    catalog: CatalogMetadata
    next_cursor: str | None = None


class CustomerCatalogPage(APIModel):
    object: Literal["list"] = "list"
    data: list[CustomerModel]
    catalog: CatalogMetadata
    next_cursor: str | None = None


class ErrorDetail(APIModel):
    """Public error fields. Individual endpoints can omit optional details."""

    message: str
    code: str | None = None
    type: str | None = None
    param: str | None = None
    request_id: str | None = None


class RequestStatus(APIModel):
    """Execution, settlement and retained image availability are independent."""

    id: str
    state: str
    model: str
    created_at: str
    financial_state: str | None = None
    failure_code: str | None = None
    reserved_usd: str | None = None
    settled_usd: str | None = None
    result_state: str | None = None
    result_failure_code: str | None = None
    result_expires_at: str | None = None

    # Historical receipts can report these fields instead of a financial state.
    operation: str | None = None
    maximum_usd: str | None = None
    cost_usd: str | None = None
    settled_at: str | None = None
    input_tokens: str | None = None
    output_tokens: str | None = None


class InputTokenDetails(APIModel):
    cached_tokens: int | None = None


class OutputTokenDetails(APIModel):
    reasoning_tokens: int | None = None


class ResponseUsage(APIModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    input_tokens_details: InputTokenDetails | None = None
    output_tokens_details: OutputTokenDetails | None = None


class OutputText(APIModel):
    type: Literal["output_text"]
    text: str
    annotations: list[Any] = Field(default_factory=list)
    logprobs: list[Any] | None = None


class Refusal(APIModel):
    type: Literal["refusal"]
    refusal: str


class UnknownItem(APIModel):
    """New item types preserve their original fields for inspection."""

    type: str


def _type_name(item: Any) -> Any:
    return item.get("type") if isinstance(item, Mapping) else getattr(item, "type", None)


def _content_tag(item: Any) -> str:
    tag = _type_name(item)
    return tag if tag in ("output_text", "refusal") else "unknown"


ResponseContent = Annotated[
    Annotated[OutputText, Tag("output_text")]
    | Annotated[Refusal, Tag("refusal")]
    | Annotated[UnknownItem, Tag("unknown")],
    Discriminator(_content_tag),
]


class OutputMessage(APIModel):
    type: Literal["message"]
    id: str | None = None
    role: str = "assistant"
    status: str | None = None
    phase: str | None = None
    content: list[ResponseContent]


class FunctionCall(APIModel):
    type: Literal["function_call"]
    call_id: str
    name: str
    arguments: str
    id: str | None = None
    status: str | None = None
    namespace: str | None = None


class CustomToolCall(APIModel):
    type: Literal["custom_tool_call"]
    call_id: str
    name: str
    input: str
    id: str | None = None
    status: str | None = None
    namespace: str | None = None


def _output_tag(item: Any) -> str:
    tag = _type_name(item)
    return tag if tag in ("message", "function_call", "custom_tool_call") else "unknown"


ResponseItem = Annotated[
    Annotated[OutputMessage, Tag("message")]
    | Annotated[FunctionCall, Tag("function_call")]
    | Annotated[CustomToolCall, Tag("custom_tool_call")]
    | Annotated[UnknownItem, Tag("unknown")],
    Discriminator(_output_tag),
]


class IncompleteDetails(APIModel):
    reason: str


class ResponseReasoning(APIModel):
    effort: str | None = None


class Response(APIModel):
    id: str
    object: Literal["response"] = "response"
    status: str
    model: str
    output: list[ResponseItem]
    error: ErrorDetail | None = None
    incomplete_details: IncompleteDetails | None = None
    usage: ResponseUsage | None = None
    created_at: int | None = None
    completed_at: int | None = None
    previous_response_id: str | None = None
    instructions: str | None = None
    parallel_tool_calls: bool | None = None
    tool_choice: str | dict[str, Any] | None = None
    tools: list[dict[str, Any]] = Field(default_factory=list)
    text: dict[str, Any] | None = None
    reasoning: ResponseReasoning | None = None
    temperature: float | None = None
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    service_tier: str | None = None
    max_output_tokens: int | None = None
    max_tool_calls: int | None = None
    store: bool | None = None
    background: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    truncation: str | None = None
    top_logprobs: int | None = None
    safety_identifier: str | None = None
    prompt_cache_key: str | None = None

    @property
    def output_text(self) -> str:
        """Concatenate output_text parts in message and content order."""
        return "".join(
            part.text
            for item in self.output
            if isinstance(item, OutputMessage)
            for part in item.content
            if isinstance(part, OutputText)
        )

    @property
    def function_calls(self) -> list[FunctionCall]:
        return [item for item in self.output if isinstance(item, FunctionCall)]


class ResponseDeletion(APIModel):
    id: str
    object: Literal["response"] = "response"
    deleted: bool


class StreamEvent(APIModel):
    type: str
    sequence_number: int | None = None
    response: Response | None = None
    item: ResponseItem | None = None
    part: ResponseContent | None = None
    item_id: str | None = None
    output_index: int | None = None
    content_index: int | None = None
    delta: str | None = None
    text: str | None = None
    refusal: str | None = None
    name: str | None = None
    arguments: str | None = None
    input: str | None = None
    code: str | None = None
    message: str | None = None
    param: str | None = None


class FunctionTool(TypedDict, total=False):
    type: Required[Literal["function"]]
    name: Required[str]
    description: str
    parameters: dict[str, Any]
    strict: bool | None


class CustomTool(TypedDict, total=False):
    type: Required[Literal["custom"]]
    name: Required[str]
    description: str
    format: dict[str, Literal["text"]]


class NamespaceTool(TypedDict, total=False):
    type: Required[Literal["namespace"]]
    name: Required[str]
    description: str
    tools: Sequence[FunctionTool | CustomTool]


class FunctionCallOutput(TypedDict, total=False):
    type: Required[Literal["function_call_output"]]
    call_id: Required[str]
    output: Required[str | Sequence[dict[str, Any]]]
    status: Literal["completed"]


# Mapping items allow stateless callers to replay unmodified wire items from a response.
ResponseInput = str | Sequence[FunctionCallOutput | Mapping[str, Any]]


class ResponseParams(TypedDict, total=False):
    model: Required[str]
    input: Required[ResponseInput]
    instructions: str
    previous_response_id: str | None
    store: bool
    tools: Sequence[FunctionTool | CustomTool | NamespaceTool]
    tool_choice: Literal["none", "auto", "required"] | dict[str, Any]
    parallel_tool_calls: bool
    max_output_tokens: int
    temperature: float
    top_p: float
    frequency_penalty: float
    presence_penalty: float
    text: dict[str, Any]
    reasoning: dict[str, Any]
    include: Sequence[Literal["reasoning.encrypted_content"]]
    prompt_cache_key: str
    client_metadata: dict[str, str]
