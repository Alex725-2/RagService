import os
import re
from dataclasses import dataclass
from pathlib import Path


DIMENSIONS = 1024
FILE_LIMIT = 5 * 1024 * 1024
TEXT_LIMIT = 500_000
CHUNK_LIMIT = 2000
PAGE_LIMIT = 150
PREVIEW_LIMIT = 20_000
JOB_LIMIT = 32
ORIGINALS_LIMIT = 256 * 1024 * 1024
DOCUMENT_LIMIT = 2000


@dataclass(frozen=True)
class Config:
    root: Path
    ollama_url: str = "http://127.0.0.1:11434"
    qdrant_url: str = "http://127.0.0.1:6333"
    collection: str = "mlpricepredictor_rag_bge_m3_v1"
    embedding_model: str = "bge-m3"
    chunk_tokens: int = 400
    overlap_tokens: int = 60
    timeout: int = 120
    token: str = ""
    relevance_threshold: float = 0.5273
    generation_timeout: int = 240
    generation_threads: int = 4

    def __post_init__(self):
        if not re.fullmatch(r"mlpricepredictor_rag_[a-z0-9_]{1,60}", self.collection):
            raise ValueError("Invalid project collection name")
        if not 0 <= self.overlap_tokens < self.chunk_tokens <= 1000:
            raise ValueError("Invalid chunk size or overlap")
        if not 0 <= self.relevance_threshold <= 1:
            raise ValueError("Invalid relevance threshold")
        if not 1 <= self.generation_threads <= 32 or not 1 <= self.generation_timeout <= 300:
            raise ValueError("Invalid local generation options")
        if not 1 <= self.timeout <= 300:
            raise ValueError("Invalid upstream timeout")
        if self.token and (len(self.token) < 32 or not self.token.isascii()):
            raise ValueError("The internal token must contain at least 32 ASCII characters")

    @classmethod
    def from_env(cls):
        return cls(
            root=Path(os.getenv("RAG_DATA_DIR", Path(__file__).resolve().parents[1] / "data")).resolve(),
            ollama_url=os.getenv("RAG_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
            qdrant_url=os.getenv("RAG_QDRANT_URL", "http://127.0.0.1:6333").rstrip("/"),
            collection=os.getenv("RAG_COLLECTION", "mlpricepredictor_rag_bge_m3_v1"),
            embedding_model=os.getenv("RAG_EMBEDDING_MODEL", "bge-m3"),
            chunk_tokens=int(os.getenv("RAG_CHUNK_TOKENS", "400")),
            overlap_tokens=int(os.getenv("RAG_OVERLAP_TOKENS", "60")),
            timeout=int(os.getenv("RAG_UPSTREAM_TIMEOUT", "120")),
            token=os.getenv("RAG_INTERNAL_TOKEN", ""),
            relevance_threshold=float(os.getenv("RAG_RELEVANCE_THRESHOLD", "0.5273")),
            generation_timeout=int(os.getenv("RAG_GENERATION_TIMEOUT", "240")),
            generation_threads=int(os.getenv("RAG_GENERATION_THREADS", "4")),
        )
