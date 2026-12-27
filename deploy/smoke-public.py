"""Проверка публичного релиза. Пароль читается только из окружения процесса."""

import json
import os
import sys
import time
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


ORIGIN = "https://ml.investment-tracker.ru"
RAG = "/api/v1/rag"
HTTP = build_opener(NoRedirect())
CAR = dict(year=2015, odometer=145400, manufacturer="toyota", model="camry", paint_color="black")


def request(path, status=200, method="GET", body=None, cookie=None, timeout=15):
    headers = {"Origin": ORIGIN}
    if cookie:
        headers["Cookie"] = cookie
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    try:
        response = HTTP.open(Request(ORIGIN + path, data=data, method=method, headers=headers), timeout=timeout)
    except HTTPError as error:
        response = error
    with response:
        assert response.status == status, (method, path, status, response.status)
        raw = response.read()
        payload = json.loads(raw) if raw and response.headers.get_content_type() == "application/json" else raw
        return payload, response.headers


def smoke():
    for path in ("/", "/rag", "/llm", "/knowledge", "/rag-compare", "/rag-diagnostics"):
        page, headers = request(path)
        assert headers.get_content_type() == "text/html" and b'id="root"' in page, path
    request("/history", 302)
    request("/api/v1/history", 403)
    request("/ready")
    forecast, _ = request("/api/v1/predict", method="POST", body=CAR)
    assert forecast["predictions"]
    request("/api/v1/predict/batch", method="POST", body={"vehicles": [CAR, CAR]})
    page, _ = request(RAG + "/documents")
    assert page["total"] == 10, page["total"]
    document = RAG + "/documents/" + page["items"][0]["document_id"]
    request(document + "/text")
    request(document + "/original")
    request(RAG + "/documents", 403, method="POST", body={})
    request(RAG + "/admin/session", 401)
    _, headers = request(
        RAG + "/admin/session", 204, "POST", {"password": os.environ["RAG_ADMIN_PASSWORD"]}
    )
    cookie = headers["Set-Cookie"]
    assert all(flag in cookie.lower() for flag in ("__secure-rag-admin=", "secure", "httponly", "samesite=strict"))
    request(RAG + "/admin/session", cookie=cookie.split(";", 1)[0])
    print("pages=6 documents=10 original=200 preview=200 login=204 authenticated=200 write_without_login=403")
    print("ml_ready=200 ml_predict=200 ml_batch=200 history_page=302 history_api=403")


def generate():
    started = time.monotonic()
    result, _ = request(
        RAG + "/ask",
        method="POST",
        body={"question": "Сколько месяцев действует гарантия на новый автомобиль?", "language": "ru"},
        timeout=580,
    )
    assert result["status"] == "answered" and "36" in result["answer"] and result["sources"], result["status"]
    for source in result["sources"]:
        prefix = RAG + f"/documents/{source['document_id']}/chunks/"
        request(prefix + source["chunk_id"])
    print(json.dumps({
        "answer": result["answer"],
        "sources": len(result["sources"]),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "timings": result["timings"],
        "usage": result["usage"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    {"smoke": smoke, "generate": generate}[sys.argv[1]]()
