import logging
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from threading import Event, Thread
from uuid import UUID, uuid5

from .config import FILE_LIMIT, PREVIEW_LIMIT, Config
from .extraction import InvalidDocument, extract, split
from .storage import Missing, Storage
from .vectors import UpstreamError, Vectors


logger = logging.getLogger(__name__)
BATCH_SIZE = 8


@contextmanager
def worker_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / ".worker.lock"
    if path.resolve() != path:
        raise ValueError("Invalid worker lock")
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Worker:
    def __init__(self, config: Config, storage: Storage, vectors: Vectors, owner: str):
        self.config = config
        self.storage = storage
        self.vectors = vectors
        self.owner = owner
        self.stop_event = Event()
        self.thread = Thread(target=self.run, name="rag-indexer")

    def index(self, job):
        doc = self.storage.start_index(job)
        path = self.storage.original(doc["id"])
        with path.open("rb") as stream:
            data = stream.read(FILE_LIMIT + 1)
        if len(data) != doc["size_bytes"] or sha256(data).hexdigest() != doc["sha256"]:
            raise InvalidDocument("Original integrity check failed")
        segments = extract(path, doc["media_type"])
        chunks = split(segments, self.config.chunk_tokens, self.config.overlap_tokens)
        revision = job["id"]
        self.vectors.delete("revision_id", revision)
        for start in range(0, len(chunks), BATCH_SIZE):
            if self.stop_event.is_set():
                return
            # Остановка публикации для задания, во время которого поступило удаление.
            self.storage.document(doc["id"], internal=True)
            batch = chunks[start:start + BATCH_SIZE]
            vectors = self.vectors.embed([chunk.text for chunk in batch])
            points = [{
                "id": str(uuid5(UUID(revision), str(index))),
                "vector": vector,
                "payload": {
                    **asdict(chunk), "document_id": doc["id"], "revision_id": revision,
                    "title": doc["title"], "chunk_index": index,
                },
            } for index, (chunk, vector) in enumerate(zip(batch, vectors, strict=True), start)]
            self.vectors.write(points)
        if self.vectors.count("revision_id", revision) != len(chunks):
            raise UpstreamError("qdrant_count")
        text = "\n\n".join(segment.text for segment in segments)
        self.storage.publish(job, text[:PREVIEW_LIMIT], len(text) > PREVIEW_LIMIT, len(chunks))

    def process(self, job):
        try:
            self.vectors.ensure(self.owner, allow_create=not self.storage.has_published())
            if job["kind"] == "delete":
                self.vectors.delete("document_id", job["document_id"])
                if self.vectors.count("document_id", job["document_id"]):
                    raise UpstreamError("qdrant_count")
                self.storage.finish_delete(job)
            else:
                self.index(job)
        except Missing:
            self.storage.fail(job, "document_deleted")
        except InvalidDocument:
            self.storage.fail(job, "invalid_document")
        except UpstreamError as exc:
            self.storage.fail(job, exc.dependency, retry=True)
        except OSError:
            self.storage.fail(job, "storage_failure", retry=True)
        except sqlite3.OperationalError:
            raise
        except Exception as exc:
            logger.error("Unexpected indexing failure (%s)", type(exc).__name__)
            self.storage.fail(job, "indexing_failure")

    def clean_stale(self):
        stale = self.storage.stale_revision()
        if stale is None:
            return
        try:
            self.vectors.ensure(self.owner, allow_create=not self.storage.has_published())
            self.vectors.delete("revision_id", stale["id"])
            if self.vectors.count("revision_id", stale["id"]) != 0:
                raise UpstreamError("qdrant_count")
            self.storage.forget_revision(stale["id"])
        except UpstreamError:
            self.stop_event.wait(1)

    def run(self):
        interrupted = None
        while not self.stop_event.is_set():
            job = None
            try:
                if interrupted is not None:
                    self.storage.requeue_interrupted(interrupted)
                    interrupted = None
                job = self.storage.claim()
                if job:
                    self.process(job)
                if not self.stop_event.is_set():
                    self.clean_stale()
            except sqlite3.OperationalError as exc:
                if (getattr(exc, "sqlite_errorcode", 0) & 255) not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise
                if job:
                    interrupted = job["id"]
                self.stop_event.wait(.5)
            if job is None:
                self.stop_event.wait(.2)
