import json
from pathlib import Path

from app.config import Config
from app.storage import Storage
from app.vectors import Vectors

CASES = Path(__file__).resolve().parents[1] / "demo" / "questions.jsonl"


def cases(split):
    return [case for line in CASES.read_text(encoding="utf-8-sig").splitlines()
            if (case := json.loads(line))["split"] == split]


def calibrate():
    config = Config.from_env()
    storage = Storage(config.root)
    vectors = Vectors(config)
    questions = cases("calibration")
    embeddings = vectors.embed([case["question"] for case in questions])
    active = storage.active_revisions()
    positives, negatives = [], []
    for case, embedding in zip(questions, embeddings, strict=True):
        hits = vectors.lookup(embedding, storage, 5, active)
        if case["answerable"]:
            score = max((hit["score"] for hit in hits if hit["payload"]["title"] in case["sources"]), default=0)
            positives.append(score)
        else:
            score = max((hit["score"] for hit in hits), default=0)
            negatives.append(score)
        print(case["id"], "target" if case["answerable"] else "false match", round(score, 4))
    # При пересечении распределений сохраняем все эталоны калибровки.
    low = min(positives)
    high = max(negatives)
    threshold = round((low + high) / 2, 4) if high < low else int(low * 10_000) / 10_000
    print(json.dumps({"threshold": threshold, "min_positive": low, "max_negative": high,
                      "positive_kept": sum(score >= threshold for score in positives),
                      "negative_filtered": sum(score < threshold for score in negatives)}))


if __name__ == "__main__":
    calibrate()
