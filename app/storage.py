import hashlib
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID, uuid4

from .config import DOCUMENT_LIMIT, JOB_LIMIT, ORIGINALS_LIMIT


class Missing(Exception):
    pass


class Conflict(Exception):
    pass


class QueueFull(Exception):
    pass


SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, media_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL, sha256 TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('queued','indexing','ready','failed','deleted')),
    active_revision TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS revisions (
    id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    state TEXT NOT NULL CHECK(state IN ('building','active','stale')),
    preview TEXT NOT NULL DEFAULT '', truncated INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, document_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('index','delete')),
    status TEXT NOT NULL CHECK(status IN ('queued','running','succeeded','failed')),
    attempts INTEGER NOT NULL DEFAULT 0, error_code TEXT,
    available_at INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(status, available_at);
CREATE INDEX IF NOT EXISTS jobs_document ON jobs(document_id, status);
CREATE INDEX IF NOT EXISTS revisions_document ON revisions(document_id, state);
"""


class Storage:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.originals = self.root / "originals"
        self.database = self.root / "rag.sqlite3"
        if not self.database.exists() and self.originals.is_dir() and any(self.originals.iterdir()):
            raise ValueError("Existing originals require their SQLite database")
        self.originals.mkdir(parents=True, exist_ok=True)
        if self.originals.resolve() != self.originals:
            raise ValueError("Original storage must be a physical directory")
        if self.database.resolve() != self.database:
            raise ValueError("Invalid SQLite file")
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self, write=False):
        db = sqlite3.connect(self.database, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            with db:
                yield db
        finally:
            db.close()

    def bind(self, collection, model):
        with self.connect(write=True) as db:
            for key, value in {"collection": collection, "model": model, "owner": str(uuid4())}.items():
                db.execute("INSERT OR IGNORE INTO metadata(key,value) VALUES (?,?)", (key, value))
            stored = {row["key"]: row["value"] for row in db.execute("SELECT * FROM metadata")}
            if stored["collection"] != collection or stored["model"] != model:
                raise ValueError("The collection and embedding model are bound to this storage")
            return stored["owner"]

    def original(self, document_id: str) -> Path:
        path = self.originals / str(UUID(document_id))
        if path.resolve() != path:
            raise ValueError("Invalid original path")
        return path

    def recover(self):
        with self.connect(write=True) as db:
            db.execute("""UPDATE jobs SET status='queued', attempts=MAX(0, attempts-1), available_at=0
                          WHERE status='running'""")
            db.execute("""UPDATE documents SET status='queued' WHERE status='indexing'""")
            existing = {row["id"] for row in db.execute("SELECT id FROM documents")}
        # Файлы с зарезервированными именами могли остаться между записью и commit.
        for path in self.originals.iterdir():
            try:
                document_id = str(UUID(path.name.removesuffix(".upload")))
            except ValueError:
                continue
            if (path.name.endswith(".upload") or document_id not in existing) and path.is_file():
                path.unlink()

    @staticmethod
    def enqueue(db, document_id, kind):
        count = db.execute("SELECT count(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
        if count >= JOB_LIMIT:
            raise QueueFull()
        job_id = str(uuid4())
        db.execute("INSERT INTO jobs(id,document_id,kind,status) VALUES (?,?,?,'queued')",
                   (job_id, document_id, kind))
        return job_id

    def upload(self, title: str, media: str, data: bytes):
        document_id = str(uuid4())
        path = self.original(document_id)
        staged = path.with_suffix(".upload")
        try:
            with self.connect(write=True) as db:
                count, used = db.execute("SELECT count(*), COALESCE(sum(size_bytes),0) FROM documents").fetchone()
                if count >= DOCUMENT_LIMIT or used + len(data) > ORIGINALS_LIMIT:
                    raise QueueFull()
                job_id = self.enqueue(db, document_id, "index")
                with staged.open("xb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(staged, path)
                db.execute("""INSERT INTO documents(id,title,media_type,size_bytes,sha256,status)
                              VALUES (?,?,?,?,?,'queued')""",
                           (document_id, title, media, len(data), hashlib.sha256(data).hexdigest()))
            return job_id
        except BaseException:
            staged.unlink(missing_ok=True)
            # Если commit фактически состоялся, восстановление сохранит оригинал.
            raise

    def mutate(self, document_id, kind):
        with self.connect(write=True) as db:
            doc = db.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
            if doc is None or (doc["status"] == "deleted" and kind != "delete"):
                raise Missing()
            if kind == "index":
                if db.execute("""SELECT 1 FROM jobs WHERE document_id=?
                                 AND status IN ('queued','running')""", (document_id,)).fetchone():
                    raise Conflict()
                job_id = self.enqueue(db, document_id, kind)
                db.execute("UPDATE documents SET status='queued' WHERE id=?", (document_id,))
                return job_id

            queued = db.execute("""SELECT id FROM jobs WHERE document_id=? AND kind='delete'
                                   AND status IN ('queued','running')""", (document_id,)).fetchone()
            if queued:
                return queued["id"]
            db.execute("""UPDATE jobs SET status='failed', error_code='document_deleted'
                          WHERE document_id=? AND kind='index' AND status='queued'""", (document_id,))
            job_id = self.enqueue(db, document_id, kind)
            db.execute("UPDATE documents SET status='deleted' WHERE id=?", (document_id,))
            return job_id

    def claim(self):
        with self.connect(write=True) as db:
            row = db.execute("""SELECT * FROM jobs WHERE status='queued'
                                AND available_at<=unixepoch() ORDER BY rowid LIMIT 1""").fetchone()
            if row is None:
                return None
            db.execute("UPDATE jobs SET status='running', attempts=attempts+1 WHERE id=?", (row["id"],))
            return dict(row, attempts=row["attempts"] + 1)

    def requeue_interrupted(self, job_id):
        with self.connect(write=True) as db:
            db.execute("""UPDATE jobs SET status='queued', attempts=MAX(0,attempts-1), available_at=0
                          WHERE id=? AND status='running'""", (job_id,))

    def has_published(self):
        with self.connect() as db:
            return db.execute("SELECT 1 FROM documents WHERE active_revision IS NOT NULL LIMIT 1").fetchone() is not None

    def start_index(self, job):
        with self.connect(write=True) as db:
            row = db.execute("SELECT * FROM documents WHERE id=? AND status!='deleted'",
                             (job["document_id"],)).fetchone()
            if row is None:
                raise Missing()
            db.execute("UPDATE documents SET status='indexing' WHERE id=?", (row["id"],))
            db.execute("INSERT OR IGNORE INTO revisions(id,document_id,state) VALUES (?,?,'building')",
                       (job["id"], row["id"]))
            return row

    def publish(self, job, preview, truncated, count):
        with self.connect(write=True) as db:
            doc = db.execute("""UPDATE documents SET status='ready',active_revision=?
                                WHERE id=? AND status!='deleted'""", (job["id"], job["document_id"]))
            if doc.rowcount != 1:
                raise Missing()
            db.execute("""UPDATE revisions SET state='stale' WHERE document_id=? AND state='active'""",
                       (job["document_id"],))
            db.execute("""UPDATE revisions SET state='active',preview=?,truncated=?,chunk_count=?
                          WHERE id=? AND state='building'""", (preview, truncated, count, job["id"]))
            db.execute("UPDATE jobs SET status='succeeded',error_code=NULL WHERE id=?", (job["id"],))

    def fail(self, job, code, retry=False):
        with self.connect(write=True) as db:
            doc = db.execute("SELECT status FROM documents WHERE id=?", (job["document_id"],)).fetchone()
            deleted = doc is None or doc["status"] == "deleted"
            retry = retry and (not deleted or job["kind"] == "delete") and job["attempts"] < 3
            db.execute("""UPDATE jobs SET status=?,error_code=?,available_at=unixepoch()+? WHERE id=?""",
                       ("queued" if retry else "failed", code, 2 ** job["attempts"], job["id"]))
            if job["kind"] == "index":
                if not retry:
                    db.execute("UPDATE revisions SET state='stale' WHERE id=? AND state='building'", (job["id"],))
                db.execute("""UPDATE documents SET status=CASE WHEN ? THEN 'queued'
                              WHEN active_revision IS NOT NULL THEN 'ready' ELSE 'failed' END
                              WHERE id=? AND status!='deleted'""", (retry, job["document_id"]))

    def finish_delete(self, job):
        self.original(job["document_id"]).unlink(missing_ok=True)
        with self.connect(write=True) as db:
            db.execute("DELETE FROM documents WHERE id=? AND status='deleted'", (job["document_id"],))
            db.execute("UPDATE jobs SET status='succeeded',error_code=NULL WHERE id=?", (job["id"],))

    def stale_revision(self):
        with self.connect() as db:
            return db.execute("""SELECT id FROM revisions WHERE state='stale' ORDER BY rowid LIMIT 1""").fetchone()

    def forget_revision(self, revision_id):
        with self.connect(write=True) as db:
            db.execute("DELETE FROM revisions WHERE id=? AND state='stale'", (revision_id,))

    def active_revisions(self):
        with self.connect() as db:
            return {row[0] for row in db.execute("""SELECT active_revision FROM documents
                           WHERE status!='deleted' AND active_revision IS NOT NULL""")}

    def document(self, document_id, internal=False):
        with self.connect() as db:
            row = db.execute("""SELECT d.*, r.preview, r.truncated, COALESCE(r.chunk_count,0) AS chunk_count
                                FROM documents d LEFT JOIN revisions r ON r.id=d.active_revision
                                WHERE d.id=? AND d.status!='deleted'
                                AND (? OR d.active_revision IS NOT NULL)""", (document_id, internal)).fetchone()
            if row is None:
                raise Missing()
            return row

    def documents(self, offset, limit, internal=False):
        with self.connect() as db:
            db.execute("BEGIN")
            condition = "WHERE d.status!='deleted' AND (? OR d.active_revision IS NOT NULL)"
            count = db.execute(f"SELECT count(*) FROM documents d {condition}", (internal,)).fetchone()[0]
            rows = db.execute(f"""SELECT d.*, COALESCE(r.chunk_count,0) AS chunk_count
                                  FROM documents d LEFT JOIN revisions r ON r.id=d.active_revision
                                  {condition} ORDER BY d.rowid LIMIT ? OFFSET ?""",
                              (internal, limit, offset)).fetchall()
            return rows, count

    def job(self, job_id, internal=False):
        with self.connect() as db:
            row = db.execute("""SELECT j.* FROM jobs j LEFT JOIN documents d ON j.document_id=d.id
                                WHERE j.id=? AND (? OR (d.status!='deleted' AND d.active_revision IS NOT NULL))""",
                             (job_id, internal)).fetchone()
            if row is None:
                raise Missing()
            return row
