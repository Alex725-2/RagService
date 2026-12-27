import asyncio
import os
import secrets
from typing import Annotated
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from . import models as api
from .config import FILE_LIMIT
from .extraction import InvalidDocument, validate


router = APIRouter()


def internal(request):
    token = request.app.state.config.token
    scheme, _, supplied = request.headers.get("Authorization", "").partition(" ")
    return (bool(token) and scheme.lower() == "bearer" and supplied.isascii()
            and secrets.compare_digest(supplied, token))


def writable(request):
    if not internal(request):
        raise HTTPException(403, "Document mutations require internal authorization")
    if not request.app.state.worker.thread.is_alive():
        raise HTTPException(503, "Indexing worker unavailable")
    return request.app.state.storage


def metadata(doc):
    return api.Document(
        document_id=doc["id"], title=doc["title"], status=doc["status"],
        active_chunk_count=doc["chunk_count"], media_type=doc["media_type"], size_bytes=doc["size_bytes"],
    )


@router.get("/documents")
def documents(
    request: Request,
    offset: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> api.DocumentPage:
    rows, total = request.app.state.storage.documents(offset, limit, internal(request))
    return api.DocumentPage(items=[metadata(row) for row in rows], offset=offset, limit=limit, total=total)


@router.get("/documents/{document_id}")
def document(document_id: UUID, request: Request) -> api.Document:
    return metadata(request.app.state.storage.document(str(document_id), internal(request)))


@router.get("/documents/{document_id}/text")
def preview(document_id: UUID, request: Request) -> api.Preview:
    row = request.app.state.storage.document(str(document_id), internal(request))
    if row["preview"] is None:
        raise HTTPException(404, "Text is not published")
    return api.Preview(text=row["preview"], truncated=bool(row["truncated"]))


@router.get(
    "/documents/{document_id}/original",
    response_class=Response,
    responses={200: {
        "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
        "headers": {"Content-Disposition": {"schema": {"type": "string"}}},
    }},
)
def original(document_id: UUID, request: Request):
    storage = request.app.state.storage
    row = storage.document(str(document_id), internal(request))
    try:
        stream = storage.original(str(document_id)).open("rb")
    except FileNotFoundError:
        raise HTTPException(404, "Original not found") from None
    try:
        if os.fstat(stream.fileno()).st_size != row["size_bytes"]:
            raise HTTPException(500, "Original integrity check failed")
        return OriginalStream(stream, row)
    except BaseException:
        stream.close()
        raise


class OriginalStream(StreamingResponse):
    def __init__(self, stream, row):
        self.stream = stream
        super().__init__(iter(lambda: stream.read(64 * 1024), b""), media_type="application/octet-stream",
                         headers={
                             "Content-Disposition": "attachment; filename*=UTF-8''" + quote(row["title"], safe=""),
                             "Content-Length": str(row["size_bytes"]),
                             "X-Content-Type-Options": "nosniff",
                         })

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.stream.close()


def accepted(job_id, response):
    url = f"/api/v1/jobs/{job_id}"
    response.headers["Location"] = url
    return api.AcceptedJob(job_id=job_id, status_url=url)


@router.post(
    "/documents", status_code=202,
    openapi_extra={"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": ["file"],
        "properties": {"file": {"type": "string", "format": "binary"}},
    }}}}},
)
async def upload(request: Request, response: Response) -> api.AcceptedJob:
    storage = writable(request)
    media = request.headers.get("Content-Type", "").partition(";")[0].strip().lower()
    if media != "multipart/form-data":
        raise HTTPException(415, "Expected multipart/form-data")
    maximum = FILE_LIMIT + 16 * 1024
    length = request.headers.get("Content-Length")
    if length is not None and int(length) > maximum:
        raise HTTPException(413, "Request too large")

    async def limited_stream():
        received = 0
        async for part in request.stream():
            received += len(part)
            if received > maximum:
                raise HTTPException(413, "Request too large")
            yield part

    try:
        async with asyncio.timeout(20):
            form = await MultiPartParser(request.headers, limited_stream(), max_files=1, max_fields=0).parse()
    except MultiPartException:
        raise HTTPException(422, "Invalid multipart upload") from None
    except TimeoutError:
        raise HTTPException(408, "Upload timed out") from None
    try:
        file = form.get("file")
        if not isinstance(file, UploadFile) or not file.filename:
            raise HTTPException(422, "An upload named file is required")
        data = await file.read(FILE_LIMIT + 1)
        if len(data) > FILE_LIMIT:
            raise HTTPException(413, "File too large")
        if not data:
            raise HTTPException(422, "Empty file")
        try:
            media = await run_in_threadpool(validate, file.filename, file.content_type, data)
        except InvalidDocument:
            raise HTTPException(415, "Unsupported file or file name") from None
        job_id = await run_in_threadpool(storage.upload, file.filename, media, data)
    finally:
        await form.close()
    return accepted(job_id, response)


@router.post("/documents/{document_id}/reindex", status_code=202)
def reindex(document_id: UUID, request: Request, response: Response) -> api.AcceptedJob:
    return accepted(writable(request).mutate(str(document_id), "index"), response)


@router.delete("/documents/{document_id}", status_code=202)
def delete(document_id: UUID, request: Request, response: Response) -> api.AcceptedJob:
    return accepted(writable(request).mutate(str(document_id), "delete"), response)


@router.get("/jobs/{job_id}")
def job(job_id: UUID, request: Request) -> api.Job:
    authorized = internal(request)
    row = request.app.state.storage.job(str(job_id), authorized)
    return api.Job(job_id=job_id, status=row["status"], document_id=row["document_id"] if authorized else None,
                   error_code=row["error_code"] if authorized else None)
