"""Redis storage service for cached responses, metadata, and TTL management."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

import redis
from redis.exceptions import RedisError

from app.models.cache import CacheEntry
from app.services.exceptions import RedisServiceError

logger = logging.getLogger(__name__)
_REDIS_URL_CRED_RE = re.compile(r"(rediss?://[^:@/\s]*:)([^@/\s]+)(@)")


def _redact_redis_credentials(text: str) -> str:
    return _REDIS_URL_CRED_RE.sub(r"\1[REDACTED]\3", text)


class RedisService:
    """Manages cache entries and TTL lifecycle in Redis (local or Upstash TLS)."""

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        key_prefix: str = "cacheflow",
        client: redis.Redis | None = None,
    ) -> None:
        self.redis_url = redis_url
        self.key_prefix = key_prefix.rstrip(":")
        self._client: redis.Redis = (
            client
            if client is not None
            else redis.Redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=5.0,
                socket_timeout=5.0,
                health_check_interval=30,
                retry_on_timeout=True,
                socket_keepalive=True,
            )
        )

    @property
    def is_tls(self) -> bool:
        """Return True when configured with a rediss:// TLS connection URL."""
        return self.redis_url.strip().lower().startswith("rediss://")

    def _entry_key(self, entry_id: str) -> str:
        return f"{self.key_prefix}:entry:{entry_id}"

    def _entry_pattern(self) -> str:
        return f"{self.key_prefix}:entry:*"

    def _index_meta_key(self) -> str:
        return f"{self.key_prefix}:index_meta"

    def get_index_metadata(self) -> dict[str, Any] | None:
        """Retrieve stored embedding vector-space metadata from Redis."""
        key = self._index_meta_key()
        try:
            raw = self._client.get(key)
        except RedisError as exc:
            raise RedisServiceError(
                f"Failed to read index metadata: {_redact_redis_credentials(str(exc))}"
            ) from exc
        if raw is None:
            return None
        try:
            data = json.loads(raw)
            return dict(data) if isinstance(data, dict) else None
        except (json.JSONDecodeError, TypeError, ValueError):
            return None

    def set_index_metadata(
        self,
        embedding_provider: str,
        embedding_model: str,
        embedding_dimension: int,
    ) -> None:
        """Persist active embedding provider, model, and dimension metadata in Redis."""
        payload = json.dumps(
            {
                "embedding_provider": embedding_provider,
                "embedding_model": embedding_model,
                "embedding_dim": int(embedding_dimension),
                "updated_at": datetime.now(UTC).isoformat(),
            }
        )
        try:
            self._client.set(self._index_meta_key(), payload)
        except RedisError as exc:
            raise RedisServiceError(
                f"Failed to persist index metadata: {_redact_redis_credentials(str(exc))}"
            ) from exc

    def ping(self) -> bool:
        """Check Redis connectivity."""
        try:
            return bool(self._client.ping())
        except RedisError as exc:
            raise RedisServiceError(
                f"Redis ping failed: {_redact_redis_credentials(str(exc))}"
            ) from exc

    def save_entry(self, entry: CacheEntry) -> None:
        """Persist a CacheEntry JSON payload in Redis with configured TTL."""
        key = self._entry_key(entry.entry_id)
        payload = json.dumps(entry.to_dict(), ensure_ascii=False)
        try:
            if entry.ttl_seconds > 0:
                self._client.set(key, payload, ex=entry.ttl_seconds)
            else:
                self._client.set(key, payload)
        except RedisError as exc:
            raise RedisServiceError(
                f"Failed to save cache entry '{entry.entry_id}': {exc}"
            ) from exc

    def get_entry(self, entry_id: str) -> CacheEntry | None:
        """Retrieve a single CacheEntry by ID, or None if missing/expired."""
        key = self._entry_key(entry_id)
        try:
            raw = self._client.get(key)
        except RedisError as exc:
            raise RedisServiceError(f"Failed to read cache entry '{entry_id}': {exc}") from exc

        if raw is None:
            return None
        try:
            data = json.loads(raw)
            return CacheEntry.from_dict(data)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Corrupted Redis cache payload for key '%s': %s", key, exc)
            return None

    def increment_hit_count(self, entry_id: str) -> None:
        """Increment hit_count on an existing entry while preserving its remaining TTL."""
        key = self._entry_key(entry_id)
        try:
            pipe = self._client.pipeline()
            pipe.get(key)
            pipe.ttl(key)
            raw, remaining_ttl = pipe.execute()
            if raw is None:
                return
            data = json.loads(raw)
            data["hit_count"] = int(data.get("hit_count", 0)) + 1
            updated_payload = json.dumps(data, ensure_ascii=False)
            if isinstance(remaining_ttl, int) and remaining_ttl > 0:
                self._client.set(key, updated_payload, ex=remaining_ttl)
            elif remaining_ttl == -1:
                self._client.set(key, updated_payload)
        except RedisError as exc:
            raise RedisServiceError(
                f"Failed to update hit count for entry '{entry_id}': {exc}"
            ) from exc
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning("Skipping hit_count update for corrupted key '%s': %s", key, exc)

    def delete_entry(self, entry_id: str) -> bool:
        """Delete a single CacheEntry from Redis. Returns True if it existed."""
        key = self._entry_key(entry_id)
        try:
            deleted = int(self._client.delete(key))
            return deleted > 0
        except RedisError as exc:
            raise RedisServiceError(f"Failed to delete cache entry '{entry_id}': {exc}") from exc

    def list_entries(self, namespace: str | None = None) -> list[tuple[CacheEntry, int | None]]:
        """List all valid entries in Redis along with their remaining TTL in seconds."""
        pattern = self._entry_pattern()
        results: list[tuple[CacheEntry, int | None]] = []
        try:
            keys = list(self._client.scan_iter(match=pattern, count=200))
            if not keys:
                return []

            pipe = self._client.pipeline()
            for key in keys:
                pipe.get(key)
                pipe.ttl(key)
            responses = pipe.execute()

            for i in range(0, len(responses), 2):
                raw = responses[i]
                ttl_val = responses[i + 1]
                if raw is None:
                    continue
                try:
                    entry = CacheEntry.from_dict(json.loads(raw))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    logger.warning("Skipping malformed Redis entry: %s", exc)
                    continue

                if namespace is not None and entry.namespace != namespace:
                    continue
                remaining = int(ttl_val) if isinstance(ttl_val, int) and ttl_val >= 0 else None
                results.append((entry, remaining))

            results.sort(key=lambda item: item[0].created_at, reverse=True)
            return results
        except RedisError as exc:
            raise RedisServiceError(f"Failed to list Redis cache entries: {exc}") from exc

    def count_entries(self) -> int:
        """Count active CacheFlow entries currently stored in Redis."""
        pattern = self._entry_pattern()
        try:
            return sum(1 for _ in self._client.scan_iter(match=pattern, count=200))
        except RedisError as exc:
            raise RedisServiceError(f"Failed to count Redis cache entries: {exc}") from exc

    def clear_entries(self) -> int:
        """Delete all CacheFlow entry keys from Redis and return deleted count."""
        pattern = self._entry_pattern()
        deleted_total = 0
        try:
            batch: list[str] = []
            for key in self._client.scan_iter(match=pattern, count=200):
                batch.append(key)
                if len(batch) >= 200:
                    deleted_total += int(self._client.delete(*batch))
                    batch.clear()
            if batch:
                deleted_total += int(self._client.delete(*batch))
            return deleted_total
        except RedisError as exc:
            raise RedisServiceError(f"Failed to clear Redis cache entries: {exc}") from exc
