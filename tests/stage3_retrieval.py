"""Проверка поиска для всех контрольных вопросов, без генерации."""
import json
import os
from pathlib import Path
from time import perf_counter

from app.config import Config
from app.storage import Storage
from app.vectors import Vectors
from tests.stage3_calibrate import cases


def main():
    config = Config.from_env()
    storage = Storage(config.root)
    vectors = Vectors(config)
    questions = cases("control")
    active = storage.active_revisions()
    records = []
    started = perf_counter()
    for start in range(0, len(questions), 6):
        group = questions[start:start + 6]
        embeddings = vectors.embed([item["question"] for item in group])
        for item, embedding in zip(group, embeddings, strict=True):
            hits = vectors.lookup(embedding, storage, 5, active)
            matches = [hit for hit in hits if hit["payload"]["title"] in item["sources"]]
            records.append({
                "id": item["id"], "language": item["language"], "answerable": item["answerable"],
                "hit": bool(matches), "kept": any(hit["score"] >= config.relevance_threshold for hit in matches),
                "top_score": hits[0]["score"] if hits else None,
                "best_expected_score": max((hit["score"] for hit in matches), default=None),
            })
    summary = {}
    for language in ("ru", "en"):
        positives = [item for item in records if item["answerable"] and item["language"] == language]
        summary[language] = {
            "hit": sum(item["hit"] for item in positives),
            "kept": sum(item["kept"] for item in positives),
            "total": len(positives),
        }
    duration = perf_counter() - started
    report = {"threshold": config.relevance_threshold, "elapsed_s": duration, "summary": summary, "records": records}
    output = Path(os.getenv("RAG_RETRIEVAL_OUTPUT", ".tmp/stage3-retrieval.json"))
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(summary, "elapsed_s:", round(duration, 2), flush=True)


if __name__ == "__main__":
    main()
