"""Живая проверка корпуса, модели, метрик, отказа и ссылок."""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from app.config import Config
from app.vectors import Vectors
from tests.stage2_live import process
from tests.stage3_calibrate import cases


HTTP = build_opener(ProxyHandler({}))
BASE = "http://127.0.0.1:18002"
NEGATIVE_DECISION = {"01-warranty", "04-returns", "05-trade-in", "06-finance", "09-loyalty"}
AFFIRMATIVE_DECISION = {"02-maintenance", "08-service"}


def contradicts_expected_decision(case, answer):
    family = case["id"].rsplit("-", 1)[0]
    starts_yes = bool(re.match(r"^(?:yes|да)\b", answer, re.IGNORECASE))
    starts_no = bool(re.match(r"^(?:no|нет)\b", answer, re.IGNORECASE))
    return (family in NEGATIVE_DECISION and starts_yes) or (family in AFFIRMATIVE_DECISION and starts_no)


EXAMPLE = {"question": "Какая франшиза КАСКО применяется при замене стекла?", "language": "ru"}


def call(path, body=None, expected=200):
    token = str(uuid4())
    data = None if body is None else json.dumps(body).encode()
    request = Request(BASE + path, data=data, headers={
        "Content-Type": "application/json", "X-Correlation-ID": token,
    })
    try:
        response = HTTP.open(request, timeout=555)
    except HTTPError as exc:
        response = exc
    with response:
        payload = json.load(response)
        allowed = (expected,) if isinstance(expected, int) else expected
        assert response.status in allowed, (path, response.status, payload)
        assert response.headers["X-Correlation-ID"] == token
        assert response.headers["Cache-Control"] == "no-store"
        return payload


def link(source):
    metadata = call("/api/v1/documents/" + source["document_id"])
    excerpt = call(source["url"])
    assert metadata["title"] == source["title"] and excerpt["chunk_id"] == source["chunk_id"]
    assert excerpt["revision_id"] == source["revision_id"]
    assert source["evidence"] and all(line in excerpt["text"] for line in source["evidence"])


def control(on_record, records):
    questions = cases("control")
    first = ("07-insurance-ru", "07-insurance-en", "negative-1", "negative-4", "03-sales-ru", "03-sales-en")
    priorities = {key: position for position, key in enumerate(first)}
    questions.sort(key=lambda case: priorities.get(case["id"], len(first)))
    requested = os.getenv("RAG_QUALITY_CASE_IDS")
    if requested:
        order = requested.split(",")
        catalog = {case["id"]: case for case in questions}
        questions = [catalog[key] for key in order]
    if len(records) > len(questions) or any(entry["case"] != case for entry, case in zip(records, questions)):
        raise ValueError("Saved cases do not match the current control set")
    for case in questions[len(records):]:
        began = monotonic()
        response = call("/api/v1/diagnostics/query", {key: case[key] for key in ("question", "language")},
                        expected=(200, 502, 504))
        if "result" not in response:
            result = {"status": "failed", "answer": response["title"], "sources": [], "usage": {},
                      "timings": {"total_ms": (monotonic() - began) * 1000, "generation_ms": None}}
            records.append(dict(case=case, result=result, hit=False, correct=False, checks=[],
                                top_score=None, error=response["status"]))
            on_record(records)
            print(case["id"], "ERROR", response["status"], response["title"], flush=True)
            continue
        result = response["result"]
        hits = response["fragments"]
        titles = {hit["title"] for hit in hits}
        citations = {item["title"] for item in result["sources"]}
        expected = set(case["sources"])
        for source in result["sources"]:
            link(source)
            assert any(hit["chunk_id"] == source["chunk_id"] and hit["used_in_context"] for hit in hits)
        checks = [bool(re.search(pattern, result["answer"])) for pattern in case.get("checks", [])]
        correct = (result["status"] == "answered" and expected <= citations and all(checks)
                   and not contradicts_expected_decision(case, result["answer"])
                   if expected else result["status"] == "insufficient_context" and not citations)
        used = result["usage"]
        if used["input_tokens"] is not None:
            assert 0 < used["input_tokens"] + used["output_tokens"] <= 4096
            assert used["output_tokens"] <= 160
        records.append(dict(case=case, result=result, hit=bool(titles & expected),
                            correct=correct, checks=checks, top_score=hits[0]["score"] if hits else None))
        on_record(records)
        print(case["id"], "OK" if correct else "FAIL", result["status"],
              result["timings"]["total_ms"], result["answer"], flush=True)
    return records


def examples():
    trace = str(uuid4())
    with ThreadPoolExecutor(max_workers=1) as work:
        request = work.submit(call, f"/api/v1/compare?progress_id={trace}", EXAMPLE)
        phases = []
        end = monotonic() + 555
        while not request.done() and monotonic() < end:
            try:
                phase = call(f"/api/v1/progress/{trace}")["phase"]
            except AssertionError as exc:
                if exc.args[0][1] != 404:
                    raise
            else:
                if not phases or phase != phases[-1]:
                    phases.append(phase)
            sleep(.8)
        compared = request.result(timeout=1)
    phases.append(call(f"/api/v1/progress/{trace}")["phase"])
    assert "generating" in phases and phases[-1] == "completed", phases
    assert compared["llm"]["status"] == compared["rag"]["status"] == "answered", compared
    for source in compared["rag"]["result"]["sources"]:
        link(source)
    plain = call("/api/v1/chat", {"question": "Reply in English: what did I name the car?",
                                  "language": "en", "history": [{"role": "user", "content": "My car is Nimbus."}]})
    assert "nimbus" in plain["answer"].lower(), plain
    ask = call("/api/v1/ask", EXAMPLE)
    assert ask["status"] == "answered" and ask["sources"], ask
    call("/api/v1/chat", {"question": "界" * 1400}, expected=422)
    call("/api/v1/ask", {"question": "界" * 1400}, expected=422)
    print("Compare, Chat history, Ask, progress and input budget passed:", phases)
    return dict(compare=compared, progress=phases, chat_history=plain, ask=ask)


def main():
    before_config = Config.from_env()
    vectors = Vectors(before_config)
    url = before_config.qdrant_url + "/collections/rag_test"

    def baseline():
        result = vectors.request("qdrant", "GET", url)["result"]
        return result["config"], result["points_count"]

    before = baseline()
    folder = Path(".tmp")
    folder.mkdir(exist_ok=True)
    with process(["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "18002"],
                 os.environ.copy(), folder / "stage3-live.log", app=True):
        settings = call("/api/v1/diagnostics/settings")
        assert settings["relevance_threshold"] == 0.5273
        assert call("/api/v1/documents")["total"] == 10
        output = Path(os.getenv("RAG_QUALITY_OUTPUT", folder / "stage3-quality.json"))
        result = {"settings": settings, "examples": {}, "records": []}
        if os.getenv("RAG_QUALITY_CONTROL_ONLY") == "1":
            result["examples"] = {"reference": "STAGE3_PILOT_RESULTS.json"}
        if os.getenv("RAG_QUALITY_RESUME") == "1" and output.exists():
            result = json.loads(output.read_text(encoding="utf-8-sig"))
            if result["settings"] != settings:
                raise ValueError("Saved settings do not match the current profile")

        def save(records):
            result["records"] = records
            output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        if not result["examples"]:
            save([])
            result["examples"] = examples()
            save([])
        save(result["records"])
        control(save, result["records"])
    assert before == baseline()
    items = result["records"]
    answerable = [item for item in items if item["case"]["answerable"]]
    negative = [item for item in items if not item["case"]["answerable"]]
    gen = [item["result"]["timings"]["generation_ms"] for item in items
           if item["result"]["timings"]["generation_ms"] is not None]
    result["summary"] = {
        "hit_at_5": [sum(item["hit"] for item in answerable), len(answerable)],
        "correct_ru": [sum(item["correct"] for item in answerable if item["case"]["language"] == "ru"),
                       sum(item["case"]["language"] == "ru" for item in answerable)],
        "correct_en": [sum(item["correct"] for item in answerable if item["case"]["language"] == "en"),
                       sum(item["case"]["language"] == "en" for item in answerable)],
        "abstention": [sum(item["correct"] for item in negative), len(negative)],
        "resolvable_sources": sum(len(item["result"]["sources"]) for item in items),
        "median_generation_ms": median(gen),
    }
    output = Path(os.getenv("RAG_QUALITY_OUTPUT", folder / "stage3-quality.json"))
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
