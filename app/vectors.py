import json
import math
from uuid import UUID
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .config import Config, DIMENSIONS


class UpstreamError(Exception):
    def __init__(self, dependency, status=None, timed_out=False):
        super().__init__(dependency)
        self.dependency = dependency
        self.status = status
        self.timed_out = timed_out


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Vectors:
    def __init__(self, config: Config):
        self.config = config
        self.collection = f"{config.qdrant_url}/collections/{config.collection}"
        self.http = build_opener(ProxyHandler({}), NoRedirect())

    def request(self, dependency, method, url, body=None, *, timeout=None, ceiling=None):
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        request = Request(url, data, {"Content-Type": "application/json"}, method=method)
        ceiling = self.config.timeout if ceiling is None else ceiling
        wait = ceiling if timeout is None else min(ceiling, timeout)
        try:
            with self.http.open(request, timeout=wait) as response:
                raw = response.read(16 * 1024 * 1024 + 1)
                if len(raw) > 16 * 1024 * 1024:
                    raise UpstreamError(dependency)
                value = json.loads(raw)
        except HTTPError as exc:
            exc.close()
            raise UpstreamError(dependency, exc.code) from None
        except TimeoutError:
            raise UpstreamError(dependency, timed_out=True) from None
        except URLError as exc:
            raise UpstreamError(dependency, timed_out=isinstance(exc.reason, TimeoutError)) from None
        except (OSError, UnicodeError, ValueError):
            raise UpstreamError(dependency) from None
        if not isinstance(value, dict):
            raise UpstreamError(dependency)
        return value

    def embed(self, texts, *, timeout=None):
        payload = self.request("ollama", "POST", f"{self.config.ollama_url}/api/embed", {
            "model": self.config.embedding_model, "input": texts, "truncate": False,
        }, timeout=timeout)
        vectors = payload.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise UpstreamError("ollama")
        for vector in vectors:
            if (not isinstance(vector, list) or len(vector) != DIMENSIONS
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in vector)
                    or not any(vector)):
                raise UpstreamError("ollama")
        return vectors

    def qdrant(self, method, tail="", body=None, *, timeout=None):
        payload = self.request("qdrant", method, self.collection + tail, body, timeout=timeout)
        if payload.get("status") != "ok":
            raise UpstreamError("qdrant")
        return payload.get("result")

    def ensure(self, owner, *, allow_create=True):
        try:
            info = self.qdrant("GET")
        except UpstreamError as exc:
            if exc.status != 404:
                raise
            if not allow_create:
                raise UpstreamError("qdrant_collection_missing", 404) from None
            try:
                self.qdrant("PUT", body={
                    "vectors": {"size": DIMENSIONS, "distance": "Cosine"},
                    "metadata": {"rag_storage_id": owner, "embedding_model": self.config.embedding_model},
                })
            except UpstreamError as create_error:
                if create_error.status != 409:
                    raise
            info = self.qdrant("GET")
        try:
            config = info["config"]
            vector = config["params"]["vectors"]
            metadata = config["metadata"]
            if (vector["size"] == DIMENSIONS and vector["distance"] == "Cosine"
                    and metadata["rag_storage_id"] == owner
                    and metadata["embedding_model"] == self.config.embedding_model):
                return
        except (KeyError, TypeError):
            pass
        raise UpstreamError("qdrant_collection_profile")

    @staticmethod
    def where(field, value):
        return {"must": [{"key": field, "match": {"value": value}}]}

    def write(self, points):
        result = self.qdrant("PUT", "/points?wait=true&ordering=strong", {"points": points})
        if not isinstance(result, dict) or result.get("status") != "completed":
            raise UpstreamError("qdrant")

    def delete(self, field, value):
        result = self.qdrant("POST", "/points/delete?wait=true&ordering=strong", {"filter": self.where(field, value)})
        if not isinstance(result, dict) or result.get("status") != "completed":
            raise UpstreamError("qdrant")

    def count(self, field, value):
        result = self.qdrant("POST", "/points/count", {"filter": self.where(field, value), "exact": True})
        if not isinstance(result, dict) or type(result.get("count")) is not int:
            raise UpstreamError("qdrant")
        return result["count"]

    def search(self, text, storage, limit=5):
        snapshot = storage.active_revisions()
        if not snapshot:
            return []
        return self.lookup(self.embed([text])[0], storage, limit, snapshot)

    def lookup(self, query, storage, limit, snapshot, *, timeout=None):
        result = self.qdrant("POST", "/points/query", {
            "query": query, "limit": limit, "with_payload": True,
            "filter": {"must": [{"key": "revision_id", "match": {"any": sorted(snapshot)}}]},
        }, timeout=timeout)
        if not isinstance(result, dict) or not isinstance(result.get("points"), list):
            raise UpstreamError("qdrant")
        current = storage.active_revisions()
        points = [self.valid_point(raw) for raw in result["points"]]
        if any(point["score"] is None for point in points):
            raise UpstreamError("qdrant")
        return [point for point in points if point["payload"]["revision_id"] in current]

    def point(self, point_id):
        result = self.qdrant("GET", f"/points/{UUID(point_id)}")
        if not isinstance(result, dict):
            raise UpstreamError("qdrant")
        return self.valid_point({**result, "score": None})

    @staticmethod
    def valid_point(point):
        try:
            payload = point["payload"]
            for guid in (point["id"], payload["revision_id"], payload["document_id"]):
                if str(UUID(guid)) != guid:
                    raise ValueError()
            for field in ("title", "text"):
                if not isinstance(payload[field], str):
                    raise ValueError()
            for key, kind in (("position", int), ("page", int), ("section", str)):
                if payload.get(key) is not None and type(payload[key]) is not kind:
                    raise ValueError()
            score = point["score"]
            if score is not None and (type(score) not in (int, float) or not math.isfinite(score)):
                raise ValueError()
            return point
        except (TypeError, KeyError, ValueError, AttributeError, OverflowError):
            raise UpstreamError("qdrant") from None
