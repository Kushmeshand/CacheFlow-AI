"""Domain models shared across cache, storage, and analytics services."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(slots=True)
class CacheEntry:
    """Represents a cached semantic query/response entry stored in Redis."""

    entry_id: str
    faiss_id: int
    original_query: str
    normalized_query: str
    response: str
    model_id: str
    namespace: str
    context: dict[str, str] | None
    context_hash: str
    embedding: list[float]
    embedding_model: str
    embedding_dim: int
    created_at: str
    expires_at: str | None
    ttl_seconds: int
    embedding_provider: str = ""
    hit_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize entry to a JSON-compatible dictionary."""
        return {
            "entry_id": self.entry_id,
            "faiss_id": self.faiss_id,
            "original_query": self.original_query,
            "normalized_query": self.normalized_query,
            "response": self.response,
            "model_id": self.model_id,
            "namespace": self.namespace,
            "context": self.context,
            "context_hash": self.context_hash,
            "embedding": self.embedding,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "ttl_seconds": self.ttl_seconds,
            "hit_count": self.hit_count,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CacheEntry:
        """Deserialize entry from a Redis JSON dictionary."""
        return cls(
            entry_id=str(data["entry_id"]),
            faiss_id=int(data["faiss_id"]),
            original_query=str(data["original_query"]),
            normalized_query=str(data["normalized_query"]),
            response=str(data["response"]),
            model_id=str(data["model_id"]),
            namespace=str(data.get("namespace", "default")),
            context=data.get("context"),
            context_hash=str(data.get("context_hash", "none")),
            embedding=[float(x) for x in data.get("embedding", [])],
            embedding_provider=str(data.get("embedding_provider", "")),
            embedding_model=str(data.get("embedding_model", "")),
            embedding_dim=int(data.get("embedding_dim", 0)),
            created_at=str(data["created_at"]),
            expires_at=data.get("expires_at"),
            ttl_seconds=int(data.get("ttl_seconds", 0)),
            hit_count=int(data.get("hit_count", 0)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(slots=True)
class FaissSearchCandidate:
    """Single candidate returned by FAISS nearest-neighbor search."""

    faiss_id: int
    entry_id: str | None
    similarity_score: float


@dataclass(slots=True)
class GeminiResult:
    """Response and optional token usage returned by the Gemini service."""

    text: str
    model_id: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(slots=True)
class QueryOutcome:
    """Result produced by the semantic cache pipeline for a query request."""

    answer: str
    cache_status: Literal["HIT", "MISS"]
    similarity_score: float | None
    matched_query: str | None
    response_latency_ms: float
    llm_model: str
    estimated_tokens_saved: int | None
    entry_id: str
    namespace: str
    normalized_query: str
    cache_lookup_latency_ms: float | None = None
    embedding_reused: bool = False
