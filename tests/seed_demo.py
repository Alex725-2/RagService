"""Загрузка вымышленного корпуса через штатный API с проверкой повторного запуска."""
import json
import os
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

HTTP = build_opener(ProxyHandler({}))
DEMO = Path(__file__).resolve().parents[1] / "demo"


def seed(base, token):
    headers = {"Authorization": f"Bearer {token}"}

    def call(path, *, data=None, media=None):
        request = Request(base + "/api/v1" + path, data=data,
                          headers=headers | ({"Content-Type": media} if media else {}))
        with HTTP.open(request, timeout=30) as response:
            payload = response.read()
            return json.loads(payload) if response.headers.get_content_type() == "application/json" else payload

    known = {}
    offset = 0
    while True:
        page = call(f"/documents?limit=100&offset={offset}")
        for doc in page["items"]:
            known.setdefault(doc["title"], []).append(doc)
        offset += len(page["items"])
        if offset >= page["total"]:
            break

    results = {}
    for path in sorted(DEMO.glob("*.md")):
        body = path.read_bytes()
        matches = known.get(path.name, [])
        if matches:
            if len(matches) != 1 or call(f"/documents/{matches[0]['document_id']}/original") != body:
                raise RuntimeError(f"Existing document differs or name is ambiguous: {path.name}")
            if matches[0]["status"] != "ready":
                raise RuntimeError(f"Existing document is not ready: {path.name}")
            results[path.name] = matches[0]["document_id"]
            continue

        boundary = "RagDemo" + uuid4().hex
        prefix = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"'
                  f"\r\nContent-Type: text/markdown\r\n\r\n").encode()
        accepted = call("/documents", data=prefix + body + f"\r\n--{boundary}--\r\n".encode(),
                        media=f"multipart/form-data; boundary={boundary}")
        until = time.monotonic() + 180
        while time.monotonic() < until:
            job = call("/jobs/" + accepted["job_id"])
            if job["status"] == "succeeded":
                results[path.name] = job["document_id"]
                print(path.name, "indexed", flush=True)
                break
            if job["status"] == "failed":
                raise RuntimeError(f"Indexing failed for {path.name}: {job['error_code']}")
            time.sleep(.4)
        else:
            raise TimeoutError(path.name)
    if len(results) != 10:
        raise RuntimeError("The demo corpus must contain ten documents")
    return results


if __name__ == "__main__":
    print(json.dumps(seed(os.getenv("RAG_TEST_BASE", "http://127.0.0.1:8001"),
                          os.environ["RAG_INTERNAL_TOKEN"]), indent=2))
