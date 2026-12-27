from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


Message = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Question(Input):
    question: Message
    language: Literal["ru", "en"] | None = None


class Turn(Input):
    role: Literal["user", "assistant"]
    content: Message


class ChatRequest(Question):
    history: list[Turn] = Field(default_factory=list, max_length=12)


class Problem(BaseModel):
    type: str = "about:blank"
    title: str
    status: int
    correlation_id: UUID


class Health(BaseModel):
    status: Literal["ok", "ready"]


class Settings(BaseModel):
    generation_model: str = "qwen3:4b-instruct"
    embedding_model: str = "bge-m3"
    embedding_dimensions: int = 1024
    chunk_tokens: int = 400
    overlap_tokens: int = 60
    top_k: int = 5
    relevance_threshold: float | None = None


class Timings(BaseModel):
    queue_ms: float | None = None
    embedding_ms: float | None = None
    search_ms: float | None = None
    generation_ms: float | None = None
    total_ms: float


class Usage(BaseModel):
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    tokens_per_second: float | None = None


class Source(BaseModel):
    document_id: UUID
    revision_id: UUID
    chunk_id: UUID
    title: str
    score: float | None = None
    page: int | None = None
    section: str | None = None
    position: int | None = None
    url: str | None = None
    evidence: list[str] = Field(default_factory=list)


class ChatResult(BaseModel):
    answer: str
    timings: Timings
    usage: Usage


class RagResult(ChatResult):
    status: Literal["answered", "insufficient_context"]
    sources: list[Source]


class LlmBranch(BaseModel):
    status: Literal["answered", "failed"]
    result: ChatResult | None = None
    error: Problem | None = None


class RagBranch(BaseModel):
    status: Literal["answered", "insufficient_context", "failed"]
    result: RagResult | None = None
    error: Problem | None = None


class Comparison(BaseModel):
    llm: LlmBranch
    rag: RagBranch
    total_ms: float | None = None


class Fragment(Source):
    text: str
    used_in_context: bool = False


class ProgressStatus(BaseModel):
    progress_id: UUID
    phase: Literal["queued", "retrieving", "generating", "completed", "failed"]


class DiagnosticResult(BaseModel):
    result: RagResult
    fragments: list[Fragment]


class Document(BaseModel):
    document_id: UUID
    title: str
    status: Literal["queued", "indexing", "ready", "failed"]
    active_chunk_count: int
    media_type: str
    size_bytes: int


class DocumentPage(BaseModel):
    items: list[Document]
    offset: int
    limit: int
    total: int


class Preview(BaseModel):
    text: str
    truncated: bool


class AcceptedJob(BaseModel):
    job_id: UUID
    status_url: str


class Job(BaseModel):
    job_id: UUID
    status: Literal["queued", "running", "succeeded", "failed"]
    document_id: UUID | None = None
    error_code: str | None = None
