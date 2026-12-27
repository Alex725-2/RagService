import asyncio
from time import perf_counter
from contextlib import asynccontextmanager
from uuid import UUID, uuid4

from fastapi import APIRouter, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import models as api
from .config import Config
from .documents import router as document_routes
from .generation import MODEL, Failure, Generation, elapsed, failure
from .storage import Conflict, Missing, QueueFull, Storage
from .vectors import UpstreamError, Vectors
from .worker import Worker, worker_lock


HEADER = "X-Correlation-ID"


@asynccontextmanager
async def lifespan(app):
    config = Config.from_env()
    with worker_lock(config.root):
        storage = Storage(config.root)
        owner = storage.bind(config.collection, config.embedding_model)
        storage.recover()
        vectors = Vectors(config)
        worker = Worker(config, storage, vectors, owner)
        app.state.generation = Generation(config, storage, vectors)
        app.state.config = config
        app.state.storage = storage
        app.state.worker = worker
        worker.thread.start()
        try:
            yield
        finally:
            worker.stop_event.set()
            await asyncio.to_thread(worker.thread.join)


app = FastAPI(title="RagService", version="1.0.0", lifespan=lifespan)


def errors(*statuses: int) -> dict:
    return {
        status: {"content": {"application/problem+json": {"schema": api.Problem.model_json_schema()}}}
        for status in statuses
    }


router = APIRouter(prefix="/api/v1", responses=errors(422, 500))


@app.middleware("http")
async def correlate(request: Request, call_next):
    try:
        request.state.correlation_id = UUID(request.headers.get(HEADER, ""))
    except ValueError:
        request.state.correlation_id = uuid4()
    try:
        response = await call_next(request)
    except Exception:
        response = problem(request, 500, "Internal service error")
    if request.url.path.startswith("/api/v1/"):
        response.headers["Cache-Control"] = "no-store"
    response.headers[HEADER] = str(request.state.correlation_id)
    return response


def problem(request: Request, status: int, title: str, headers=None) -> JSONResponse:
    payload = api.Problem(title=title, status=status, correlation_id=request.state.correlation_id)
    return JSONResponse(payload.model_dump(mode="json"), status, headers, "application/problem+json")


@app.exception_handler(StarletteHTTPException)
async def http_problem(request: Request, error: StarletteHTTPException):
    return problem(request, error.status_code, str(error.detail), error.headers)


@app.exception_handler(RequestValidationError)
async def validation_problem(request: Request, error: RequestValidationError):
    return problem(request, 422, "Invalid request")


@app.exception_handler(Missing)
async def not_found(request: Request, error: Missing):
    return problem(request, 404, "Document or job not found")


@app.exception_handler(Conflict)
async def conflict(request: Request, error: Conflict):
    return problem(request, 409, "Document operation already scheduled")


@app.exception_handler(QueueFull)
async def capacity(request: Request, error: QueueFull):
    return problem(request, 429, "Storage or queue limit reached", {"Retry-After": "5"})


@app.exception_handler(Failure)
@app.exception_handler(UpstreamError)
async def generation_problem(request: Request, error):
    mapped = failure(error)
    headers = {"Retry-After": "5"} if mapped.status == 429 else None
    return problem(request, mapped.status, mapped.message, headers)


@app.get("/health")
async def health() -> api.Health:
    return api.Health(status="ok")


@app.get("/ready")
async def ready(request: Request) -> api.Health:
    if not request.app.state.worker.thread.is_alive():
        raise HTTPException(503, "Indexing worker unavailable")
    return api.Health(status="ready")



@router.post("/chat", responses=errors(409, 429, 502, 504))
def chat(body: api.ChatRequest, request: Request, progress_id: UUID | None = None) -> api.ChatResult:
    engine = request.app.state.generation
    with engine.intake(progress_id) as session:
        return engine.chat(body, session)


def link_prefix(request):
    if request.headers.get("X-Rag-Link-Base") == "/api/v1/rag":
        return "/api/v1/rag"
    return "/api/v1"


@router.post("/ask", responses=errors(409, 429, 502, 504))
def ask(body: api.Question, request: Request, progress_id: UUID | None = None) -> api.RagResult:
    engine = request.app.state.generation
    with engine.intake(progress_id) as session:
        return engine.rag(body, session, link_prefix(request)).result


@router.post("/compare", responses=errors(409, 429, 502, 504))
def compare(body: api.Question, request: Request, progress_id: UUID | None = None) -> api.Comparison:
    engine = request.app.state.generation

    def branch_error(exc):
        error = failure(exc)
        return api.Problem(title=error.message, status=error.status, correlation_id=request.state.correlation_id)

    with engine.intake(progress_id) as (started, queued, phase, deadline):
        try:
            plain = engine.chat(api.ChatRequest(**body.model_dump()), (started, queued, phase, deadline))
            llm = api.LlmBranch(status="answered", result=plain)
        except (Failure, UpstreamError) as exc:
            llm = api.LlmBranch(status="failed", error=branch_error(exc))
        try:
            grounded = engine.rag(body, (perf_counter(), 0, phase, deadline), link_prefix(request)).result
            rag = api.RagBranch(status=grounded.status, result=grounded)
        except (Failure, UpstreamError) as exc:
            rag = api.RagBranch(status="failed", error=branch_error(exc))
        return api.Comparison(llm=llm, rag=rag, total_ms=elapsed(started))


@router.post("/diagnostics/query", responses=errors(409, 429, 502, 504))
def diagnose(body: api.Question, request: Request, progress_id: UUID | None = None) -> api.DiagnosticResult:
    engine = request.app.state.generation
    with engine.intake(progress_id) as session:
        return engine.rag(body, session, link_prefix(request))


@router.get("/documents/{document_id}/chunks/{chunk_id}", responses=errors(404, 502, 504))
def source_chunk(document_id: UUID, chunk_id: UUID, request: Request) -> api.Fragment:
    engine = request.app.state.generation
    engine.storage.document(str(document_id))
    try:
        point = engine.vectors.point(str(chunk_id))
    except UpstreamError as exc:
        if exc.status == 404:
            raise Missing() from None
        raise
    payload = point["payload"]
    current = engine.storage.document(str(document_id))
    if payload["document_id"] != str(document_id) or payload["revision_id"] != current["active_revision"]:
        raise Missing()
    return engine.fragment(point, link_prefix(request))


@router.get("/progress/{progress_id}", responses=errors(404))
def progress(progress_id: UUID, request: Request) -> api.ProgressStatus:
    return api.ProgressStatus(progress_id=progress_id, phase=request.app.state.generation.progress.get(progress_id))


@router.get("/diagnostics/settings")
async def get_settings(response: Response, request: Request) -> api.Settings:
    response.headers["Cache-Control"] = "no-store"
    config = request.app.state.config
    return api.Settings(
        generation_model=MODEL,
        relevance_threshold=config.relevance_threshold,
        embedding_model=config.embedding_model,
        chunk_tokens=config.chunk_tokens,
        overlap_tokens=config.overlap_tokens,
    )


router.include_router(document_routes, responses=errors(403, 404, 408, 409, 413, 415, 429, 503))
app.include_router(router)
