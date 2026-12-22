"""Pydantic request and response schemas for the e-commerce support API.

The models cover chat and sessions, e-commerce CRM actions, knowledge and web
search, cache management, customer memory, and knowledge-base crawling.
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# Chat

class ChatRequest(BaseModel):
    """Request for a customer-support conversation turn."""

    user_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1, description="Customer's message")


class ChatResponse(BaseModel):
    """Final answer and routing metadata for a chat request."""

    answer: str
    route: Literal[
        "cag_hit", "crm", "rag", "web_search", "direct", "multi", "out_of_scope"
    ]
    routes: List[str] = Field(default_factory=list)
    cached: bool = False
    latency_ms: int = 0
    trace_id: Optional[str] = None
    timings: Dict[str, int] = Field(
        default_factory=dict,
        description="Per-stage latency in milliseconds.",
    )
    model_used: Optional[str] = None


class ChatResetRequest(BaseModel):
    """Request to clear short-term memory for one chat session."""

    user_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)


class ChatResetResponse(BaseModel):
    cleared: bool = True
    user_id: str
    session_id: str


class TurnItem(BaseModel):
    role: Literal["user", "assistant", "system", "tool"]
    content: str
    ts: float


class SessionTurnsResponse(BaseModel):
    user_id: str
    session_id: str
    turn_count: int
    turns: List[TurnItem] = Field(default_factory=list)


class SessionWarmupRequest(BaseModel):
    """Request to load customer and conversation context into a session."""

    user_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)


class SessionWarmupResponse(BaseModel):
    warmed: bool = True
    customer_loaded: bool = False
    st_turn_count: int = 0
    latency_ms: int = 0


# Chat sessions

class ChatSessionMeta(BaseModel):
    """Metadata for one customer-support chat session."""

    session_id: str
    user_id: str
    title: str
    last_message_at: Optional[int] = None
    created_at: int
    updated_at: int
    archived: int = 0


class ChatSessionListResponse(BaseModel):
    sessions: List[ChatSessionMeta] = Field(default_factory=list)


class ChatSessionCreateRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    title: Optional[str] = None
    session_id: Optional[str] = None


class ChatSessionUpdateRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    title: Optional[str] = None
    archived: Optional[int] = Field(default=None, ge=0, le=1)


# Health and configuration

class HealthResponse(BaseModel):
    status: Literal["ok", "starting", "degraded"] = "ok"


class ReadinessCheck(BaseModel):
    name: str
    ok: bool
    detail: Optional[str] = None


class ReadinessResponse(BaseModel):
    ready: bool
    checks: List[ReadinessCheck] = Field(default_factory=list)


class ConfigResponse(BaseModel):
    chat_model: str
    router_model: str
    extractor_model: str
    embedding_model: str
    provider: str
    tools_enabled: Dict[str, bool]


# E-commerce CRM

class CRMLookupCustomerRequest(BaseModel):
    """Find a customer using one of the supported identity fields."""

    email: Optional[str] = None
    phone: Optional[str] = None
    customer_id: Optional[str] = None
    external_user_id: Optional[str] = None
    name: Optional[str] = None


class CRMSearchProductsRequest(BaseModel):
    query_text: Optional[str] = None
    sku: Optional[str] = None
    category: Optional[str] = None


class CRMGetOrderStatusRequest(BaseModel):
    order_number: Optional[str] = None
    order_id: Optional[str] = None


class CRMCreateSupportTicketRequest(BaseModel):
    customer_id: str = Field(..., min_length=1)
    subject: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    order_id: Optional[str] = None
    category: Optional[str] = None
    priority: Literal["LOW", "NORMAL", "HIGH", "URGENT"] = "NORMAL"


class CRMCreateReturnRequest(BaseModel):
    customer_id: str = Field(..., min_length=1)
    order_id: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)
    order_item_id: Optional[str] = None
    quantity: int = Field(default=1, ge=1)
    description: Optional[str] = None


class CRMResponse(BaseModel):
    result: str
    latency_ms: int = 0


# Knowledge-base search

class RAGSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    use_cache: bool = True


class RAGResponse(BaseModel):
    result: str
    latency_ms: int = 0


class RAGStatsResponse(BaseModel):
    stats: Dict[str, Any] = Field(default_factory=dict)


# Public web search

class WebSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    max_results: int = Field(default=5, ge=1)


class WebSearchResponse(BaseModel):
    result: str
    latency_ms: int = 0


# CAG cache

class CAGGetRequest(BaseModel):
    query: str = Field(..., min_length=1)


class CAGGetResponse(BaseModel):
    hit: bool
    query: str = ""
    answer: str = ""
    evidence_urls: List[str] = Field(default_factory=list)
    score: float = 0.0
    ts: float = 0.0


class CAGSetRequest(BaseModel):
    query: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    evidence_urls: List[str] = Field(default_factory=list)


class CAGSetResponse(BaseModel):
    cached: bool = True
    query: str


class CAGStatsResponse(BaseModel):
    stats: Dict[str, Any] = Field(default_factory=dict)


class CAGClearResponse(BaseModel):
    cleared: bool = True


# Customer memory

class MemoryRecallRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)


class FactItem(BaseModel):
    id: Optional[str] = None
    text: str
    tags: List[str] = Field(default_factory=list)
    score: float = 0.0


class MemoryRecallResponse(BaseModel):
    st_turns: List[TurnItem] = Field(default_factory=list)
    lt_facts: List[FactItem] = Field(default_factory=list)


class MemoryFactsResponse(BaseModel):
    user_id: str
    fact_count: int
    facts: List[FactItem] = Field(default_factory=list)


class MemoryStoreFactRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    tags: List[str] = Field(default_factory=list)


class MemoryStoreFactResponse(BaseModel):
    stored: bool = True
    fact_id: Optional[str] = None


class MemoryDistillRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)


class MemoryDistillResponse(BaseModel):
    distilled_count: int = 0
    triggered: bool


# Knowledge-base crawling

class CrawlRequest(BaseModel):
    start_urls: List[str] = Field(..., min_length=1)
    base_url: str = Field(..., min_length=1)
    max_depth: int = Field(default=2, ge=0)
    exclude_patterns: List[str] = Field(default_factory=list)
    request_delay: float = Field(default=2.0, ge=0.0)


class CrawledDoc(BaseModel):
    url: str
    title: str = ""
    headings: List[str] = Field(default_factory=list)
    content: str = ""
    depth_level: int = 0


class CrawlResponse(BaseModel):
    doc_count: int
    docs: List[CrawledDoc] = Field(default_factory=list)
    latency_ms: int = 0


# Customer profiles

class CustomerLookupRequest(BaseModel):
    """Identify a customer with exactly one unique CRM identifier."""

    customer_id: Optional[str] = Field(default=None, min_length=1)
    external_user_id: Optional[str] = Field(default=None, min_length=1)
    email: Optional[str] = Field(default=None, min_length=3, max_length=200)
    phone: Optional[str] = Field(default=None, min_length=4)


class CustomerRegisterRequest(BaseModel):
    """Customer contact information submitted during account registration."""

    full_name: str = Field(..., min_length=1, max_length=200)
    email: str = Field(..., min_length=3, max_length=200)
    phone: Optional[str] = Field(default=None, min_length=4)
    external_user_id: Optional[str] = Field(default=None, min_length=1)


class CustomerUpdateRequest(BaseModel):
    """Editable customer profile contact fields."""

    full_name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    email: Optional[str] = Field(default=None, min_length=3, max_length=200)
    phone: Optional[str] = Field(default=None, min_length=4)


class CustomerResponse(BaseModel):
    """Customer record returned by a customer-profile endpoint."""

    customer_id: str
    full_name: str
    email: Optional[str] = None
    phone: Optional[str] = None
    status: Literal["ACTIVE", "INACTIVE", "BLOCKED"] = "ACTIVE"
    created_at: int = 0
    updated_at: int = 0


# Errors

class ErrorResponse(BaseModel):
    detail: str
    request_id: Optional[str] = None
