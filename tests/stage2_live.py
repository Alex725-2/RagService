"""Интеграционный тест с реальными Ollama, Qdrant и HTTP RagService."""
import contextlib
import io
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.config import Config, DIMENSIONS, FILE_LIMIT
from app.extraction import InvalidDocument
from app.storage import Storage
from app.vectors import UpstreamError, Vectors
from app.worker import Worker, worker_lock


HTTP = build_opener(ProxyHandler({}))
QUESTION = "Какова гарантия на тяговую батарею дилера Северный вектор?"
MARKDOWN = ("# Гарантия\n\nТяговая батарея дилера Северный вектор имеет гарантию 8 лет.\n"
            "\n## Исключения\n\nГарантия не покрывает повреждения при затоплении.\n").encode()
TEXT = "Филиал отвечает на вопросы о графике мойки кузова по будням.".encode()
PORT = 18002
PREFIX = f"http://127.0.0.1:{PORT}/api/v1"


def check_http(path, code=200, token=None, method="GET", data=None, media=None):
    correlation = str(uuid4())
    headers = {"X-Correlation-ID": correlation}
    if token:
        headers["Authorization"] = "Bearer " + token
    if media:
        headers["Content-Type"] = media
    url = PREFIX + path if path.startswith("/") else path
    try:
        response = HTTP.open(Request(url, data, headers, method=method), timeout=10)
    except HTTPError as error:
        response = error
    with response:
        payload = response.read()
        assert response.status == code, (path, response.status, payload[:500])
        assert response.headers["X-Correlation-ID"] == correlation
        if response.headers.get_content_type() == "application/octet-stream":
            assert response.headers["Content-Disposition"].startswith("attachment; ")
            assert response.headers["X-Content-Type-Options"] == "nosniff"
            return payload
        result = json.loads(payload)
        if code >= 400:
            assert response.headers.get_content_type() == "application/problem+json"
            assert result["status"] == code and result["correlation_id"] == correlation
        return result


def upload(name, kind, body, token, code=202):
    boundary = "Stage2" + uuid4().hex
    start = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
             f"Content-Type: {kind}\r\n\r\n").encode()
    return check_http("/documents", code, token, "POST", start + body + f"\r\n--{boundary}--\r\n".encode(),
                      "multipart/form-data; boundary=" + boundary)


def until(action, matches, timeout=160):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            result = action()
            if matches(result):
                return result
        except URLError:
            pass
        time.sleep(.25)
    raise AssertionError(f"Timed out: {action}")


def job_done(job_id, token, expected="succeeded"):
    result = until(lambda: check_http("/jobs/" + job_id, token=token),
                   lambda value: value["status"] in ("failed", "succeeded"))
    assert result["status"] == expected, result
    return result


def terminate(process):
    if process.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                           check=True, capture_output=True)
        else:
            process.kill()
        process.wait(timeout=10)


@contextlib.contextmanager
def process(command, env, log, app=False):
    with log.open("wb") as stream:
        child = subprocess.Popen([sys.executable, "-u", *command], env=env, stdout=stream, stderr=stream)
        try:
            if app:
                until(lambda: check_http(f"http://127.0.0.1:{PORT}/ready"),
                      lambda result: result["status"] == "ready", timeout=15)
            yield child
        except BaseException:
            print(log.read_text(encoding="utf-8", errors="replace")[-3500:])
            raise
        finally:
            terminate(child)


def pdf():
    document = PdfWriter()
    document.add_blank_page(350, 350)
    page = document.add_blank_page(350, 350)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): document._add_object(font)}),
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 14 Tf 40 270 Td (Battery warranty for eight years) Tj ET")
    page[NameObject("/Contents")] = document._add_object(stream)
    output = io.BytesIO()
    document.write(output)
    return output.getvalue()


def interrupt():
    config = Config.from_env()

    class InterruptedStorage(Storage):
        def publish(self, job, preview, truncated, count):
            (self.root / "vectors-written").write_text(job["id"], encoding="ascii")
            time.sleep(120)

    with worker_lock(config.root):
        storage = InterruptedStorage(config.root)
        vectors = Vectors(config)
        owner = storage.bind(config.collection, config.embedding_model)
        Worker(config, storage, vectors, owner).process(storage.claim())


def run():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", PORT))

    env = os.environ.copy()
    token = secrets.token_hex(32)
    collection = "mlpricepredictor_rag_it_" + uuid4().hex[:12]
    with tempfile.TemporaryDirectory(prefix="rag-stage2-") as temp:
        root = Path(temp)
        env.update(RAG_DATA_DIR=str(root), RAG_COLLECTION=collection, RAG_INTERNAL_TOKEN=token,
                   RAG_CHUNK_TOKENS="30", RAG_OVERLAP_TOKENS="6", RAG_EMBEDDING_MODEL="bge-m3",
                   RAG_OLLAMA_URL="http://127.0.0.1:11434", RAG_QDRANT_URL="http://127.0.0.1:6333")
        config = Config(root, collection=collection, chunk_tokens=30, overlap_tokens=6, token=token)
        storage = Storage(root)
        owner = storage.bind(collection, config.embedding_model)
        vectors = Vectors(config)
        ready_cmd = ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(PORT)]
        rag_test = config.qdrant_url + "/collections/rag_test"

        def baseline():
            result = vectors.request("qdrant", "GET", rag_test)["result"]
            return result["config"], result["points_count"]

        before = baseline()
        try:
            with process(ready_cmd, env, root / "rag.log", app=True):
                upload("unauthorized.txt", "text/plain", TEXT, None, 403)
                upload("../outside.txt", "text/plain", TEXT, token, 415)
                upload("binary.txt", "text/plain", b"x\x00y", token, 415)
                upload("bad.pdf", "application/pdf", b"not a pdf", token, 415)
                upload("large.txt", "text/plain", b"a" * (FILE_LIMIT + 1), token, 413)
                markdown_job = upload("warranty.md", "text/markdown", MARKDOWN, token)["job_id"]
                markdown_doc = job_done(markdown_job, token)["document_id"]
                text_doc = job_done(upload("wash.txt", "text/plain", TEXT, token)["job_id"], token)["document_id"]
                original_pdf = pdf()
                pdf_doc = job_done(upload("warranty.pdf", "application/pdf", original_pdf, token)["job_id"],
                                   token)["document_id"]
                bad_pdf_job = upload("broken.pdf", "application/pdf", b"%PDF-1.7\nmalformed\n", token)["job_id"]
                bad = job_done(bad_pdf_job, token, "failed")
                assert bad["error_code"] == "invalid_document"
                check_http("/documents/" + bad["document_id"], 404)
                check_http("/jobs/" + bad_pdf_job, 404)
                assert check_http("/documents")["total"] == 3
                assert check_http("/documents/" + markdown_doc)["active_chunk_count"] > 1
                assert "8 лет" in check_http("/documents/" + markdown_doc + "/text")["text"]
                assert "eight years" in check_http("/documents/" + pdf_doc + "/text")["text"]
                assert check_http("/documents/" + pdf_doc + "/original") == original_pdf
                assert check_http("/documents/" + markdown_doc + "/original") == MARKDOWN

                vectors.ensure(owner)
                result = vectors.search(QUESTION, storage, limit=12)
                assert len(vectors.embed([QUESTION])[0]) == DIMENSIONS
                assert result and result[0]["payload"]["document_id"] == markdown_doc, result
                assert any(hit["payload"]["section"] == "Гарантия / Исключения" for hit in result)
                assert any(hit["payload"]["document_id"] == pdf_doc and hit["payload"]["page"] == 2
                           for hit in result)
                print("TXT, Markdown, PDF, 1024 dimensions, Qdrant Cosine, relevant search, security: OK")

                # Worker должен пережить блокировку длиннее busy_timeout SQLite.
                with storage.connect(write=True):
                    time.sleep(5.5)
                check_http(f"http://127.0.0.1:{PORT}/ready")
                check_http("/documents/" + markdown_doc + "/reindex", 403, method="POST")
                reindex = check_http("/documents/" + markdown_doc + "/reindex", 202, token, "POST")["job_id"]
                job_done(reindex, token)
                assert storage.document(markdown_doc)["active_revision"] == reindex
                assert until(lambda: vectors.count("revision_id", markdown_job), lambda count: count == 0) == 0

            worker = Worker(config, storage, vectors, owner)
            failed_revision = storage.mutate(markdown_doc, "index")
            injected = storage.claim()
            with patch.object(storage, "publish", side_effect=InvalidDocument("test fault after write")):
                worker.process(injected)
            assert storage.job(failed_revision, True)["status"] == "failed"
            assert vectors.count("revision_id", failed_revision) > 0
            assert storage.document(markdown_doc)["active_revision"] == reindex
            assert all(hit["payload"]["revision_id"] != failed_revision
                       for hit in vectors.search(QUESTION, storage, limit=12))

            retried = storage.mutate(markdown_doc, "index")
            with patch.object(storage, "publish", side_effect=UpstreamError("qdrant_count")):
                worker.process(storage.claim())
            assert storage.job(retried, True)["status"] == "queued"
            assert storage.document(markdown_doc)["active_revision"] == reindex
            again = until(storage.claim, bool, timeout=10)
            assert again["id"] == retried and again["attempts"] == 2
            worker.process(again)
            assert storage.job(retried, True)["status"] == "succeeded"
            assert vectors.count("revision_id", retried) == storage.document(markdown_doc)["chunk_count"]
            print("Failure after real vector write, prior revision stays searchable, retry without duplicates: OK")

            race_revision = storage.mutate(text_doc, "index")
            real_publish = storage.publish

            def remove_then_publish(job, preview, truncated, count):
                storage.mutate(text_doc, "delete")
                assert not any(hit["payload"]["document_id"] == text_doc
                               for hit in vectors.search(QUESTION, storage, limit=12))
                real_publish(job, preview, truncated, count)

            with patch.object(storage, "publish", side_effect=remove_then_publish):
                worker.process(storage.claim())
            assert storage.job(race_revision, True)["error_code"] == "document_deleted"
            worker.process(storage.claim())
            assert vectors.count("document_id", text_doc) == 0 and not storage.original(text_doc).exists()
            print("SQLite contention and delete during indexing: OK")

            to_recover = storage.mutate(markdown_doc, "index")
            with process(["-m", "tests.stage2_live", "--interrupt"], env, root / "interrupt.log"):
                marker = root / "vectors-written"
                until(marker.exists, bool)
                assert marker.read_text() == to_recover
                assert storage.job(to_recover, True)["status"] == "running"
                assert vectors.count("revision_id", to_recover) > 0
            assert storage.document(markdown_doc)["active_revision"] == retried
            with process(ready_cmd, env, root / "restart.log", app=True):
                job_done(to_recover, token)
                assert storage.document(markdown_doc)["active_revision"] == to_recover
                assert vectors.count("revision_id", to_recover) == storage.document(markdown_doc)["chunk_count"]
                for doc in (markdown_doc, pdf_doc, bad["document_id"]):
                    check_http("/documents/" + doc, 403, method="DELETE")
                    delete = check_http("/documents/" + doc, 202, token, "DELETE")["job_id"]
                    check_http("/documents/" + doc, 404)
                    job_done(delete, token)
                    assert not storage.original(doc).exists()
                    assert vectors.count("document_id", doc) == 0
                assert vectors.search(QUESTION, storage) == []
                assert check_http("/documents")["total"] == 0
            assert baseline() == before
            print("Process kill after write, restart, revision recovery, physical delete and no stale hits: OK")
            print("rag_test profile and point count unchanged.")
        finally:
            try:
                info = vectors.qdrant("GET")
            except UpstreamError as error:
                if error.status != 404:
                    raise
            else:
                if info["config"].get("metadata", {}).get("rag_storage_id") == owner:
                    vectors.qdrant("DELETE")


if __name__ == "__main__":
    interrupt() if "--interrupt" in sys.argv else run()
