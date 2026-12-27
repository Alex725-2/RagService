#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
backup="backups/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p backups
mkdir "$backup"

rag_python() {
    docker compose -f compose.rag.yaml exec -T rag python -
}

# Перед копированием приостановите операции управления документами.
rag_python >"$backup/rag.sqlite3" <<'PY'
import sqlite3
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as root:
    target = Path(root) / "rag.sqlite3"
    with sqlite3.connect("file:/data/rag.sqlite3?mode=ro", uri=True) as source:
        with sqlite3.connect(target) as copy:
            source.backup(copy)
            assert copy.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    sys.stdout.buffer.write(target.read_bytes())
PY
docker compose -f compose.rag.yaml exec -T rag tar -C /data -czf - originals >"$backup/originals.tar.gz"
rag_python >"$backup/qdrant.snapshot" <<'PY'
import json
import os
import shutil
import sys
from urllib.parse import quote
from urllib.request import Request, urlopen

collection = os.getenv("RAG_COLLECTION", "mlpricepredictor_rag_bge_m3_v1")
endpoint = os.environ["RAG_QDRANT_URL"] + f"/collections/{quote(collection, safe='')}/snapshots"
with urlopen(Request(endpoint + "?wait=true", method="POST"), timeout=60) as response:
    snapshot = json.load(response)["result"]["name"]
with urlopen(endpoint + "/" + quote(snapshot, safe=""), timeout=60) as response:
    shutil.copyfileobj(response, sys.stdout.buffer)
PY
(
    cd "$backup"
    test -s rag.sqlite3 && test -s originals.tar.gz && test -s qdrant.snapshot
    tar -tzf originals.tar.gz >/dev/null
    sha256sum rag.sqlite3 originals.tar.gz qdrant.snapshot > SHA256SUMS
    sha256sum -c SHA256SUMS
)
printf '%s\n' "$backup"
