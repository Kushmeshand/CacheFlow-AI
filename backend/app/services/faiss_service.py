"""Thread-safe FAISS vector index management using cosine similarity (IndexFlatIP)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable

import faiss
import numpy as np

from app.models.cache import CacheEntry, FaissSearchCandidate

logger = logging.getLogger(__name__)


class FaissService:
    """Manages an in-memory FAISS IndexIDMap2(IndexFlatIP) synchronized with Redis."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self._lock = threading.RLock()
        self._index = self._create_empty_index(dimension)
        self._faiss_to_entry: dict[int, str] = {}
        self._entry_to_faiss: dict[str, int] = {}
        self._next_id: int = 1

    @staticmethod
    def _create_empty_index(dimension: int) -> faiss.IndexIDMap2:
        flat_ip = faiss.IndexFlatIP(dimension)
        return faiss.IndexIDMap2(flat_ip)

    @staticmethod
    def _prepare_vector(vector: np.ndarray | list[float], dimension: int) -> np.ndarray:
        arr = np.asarray(vector, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape != (1, dimension):
            raise ValueError(f"Expected vector shape (1, {dimension}), got {arr.shape}.")
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        return np.ascontiguousarray(arr, dtype=np.float32)

    @property
    def size(self) -> int:
        with self._lock:
            return int(self._index.ntotal)

    def allocate_id(self) -> int:
        """Allocate a unique positive 64-bit integer ID for a new FAISS vector."""
        with self._lock:
            faiss_id = self._next_id
            self._next_id += 1
            return faiss_id

    def add(
        self,
        entry_id: str,
        vector: np.ndarray | list[float],
        faiss_id: int | None = None,
    ) -> int:
        """Add an L2-normalized embedding vector for an entry_id into FAISS."""
        prepared = self._prepare_vector(vector, self.dimension)
        with self._lock:
            # Remove previous vector if entry_id is somehow overwritten
            if entry_id in self._entry_to_faiss:
                self.remove_by_entry_id(entry_id)

            assigned_id = faiss_id if faiss_id is not None else self.allocate_id()
            if assigned_id >= self._next_id:
                self._next_id = assigned_id + 1

            id_array = np.array([assigned_id], dtype=np.int64)
            self._index.add_with_ids(prepared, id_array)
            self._faiss_to_entry[assigned_id] = entry_id
            self._entry_to_faiss[entry_id] = assigned_id
            return assigned_id

    def search(
        self,
        vector: np.ndarray | list[float],
        top_k: int = 20,
    ) -> list[FaissSearchCandidate]:
        """Return up to top_k nearest neighbors sorted by descending cosine similarity."""
        prepared = self._prepare_vector(vector, self.dimension)
        with self._lock:
            total = int(self._index.ntotal)
            if total == 0:
                return []
            k = min(max(1, top_k), total)
            scores, ids = self._index.search(prepared, k)
            candidates: list[FaissSearchCandidate] = []
            for raw_score, raw_id in zip(scores[0], ids[0], strict=True):
                fid = int(raw_id)
                if fid == -1:
                    continue
                # Clamp tiny floating-point overshoot from normalized inner product
                score = float(min(1.0, max(-1.0, raw_score)))
                candidates.append(
                    FaissSearchCandidate(
                        faiss_id=fid,
                        entry_id=self._faiss_to_entry.get(fid),
                        similarity_score=score,
                    )
                )
            return candidates

    def remove_by_faiss_id(self, faiss_id: int) -> bool:
        """Remove a vector by its FAISS integer ID."""
        with self._lock:
            if faiss_id not in self._faiss_to_entry:
                return False
            id_array = np.array([faiss_id], dtype=np.int64)
            removed = int(self._index.remove_ids(id_array))
            entry_id = self._faiss_to_entry.pop(faiss_id, None)
            if entry_id is not None:
                self._entry_to_faiss.pop(entry_id, None)
            return removed > 0

    def remove_by_entry_id(self, entry_id: str) -> bool:
        """Remove a vector associated with the given cache entry ID."""
        with self._lock:
            faiss_id = self._entry_to_faiss.get(entry_id)
            if faiss_id is None:
                return False
            return self.remove_by_faiss_id(faiss_id)

    def reset(self) -> None:
        """Clear all vectors and ID mappings from the FAISS index."""
        with self._lock:
            self._index = self._create_empty_index(self.dimension)
            self._faiss_to_entry.clear()
            self._entry_to_faiss.clear()
            self._next_id = 1

    def rebuild(self, entries: Iterable[CacheEntry]) -> int:
        """Rebuild the entire FAISS index from valid Redis cache entries."""
        entry_list = list(entries)
        with self._lock:
            new_index = self._create_empty_index(self.dimension)
            new_faiss_to_entry: dict[int, str] = {}
            new_entry_to_faiss: dict[str, int] = {}
            max_id = 0

            vectors: list[np.ndarray] = []
            ids: list[int] = []

            for entry in entry_list:
                if len(entry.embedding) != self.dimension:
                    logger.warning(
                        "Skipping entry '%s' during FAISS rebuild: dim %d != %d.",
                        entry.entry_id,
                        len(entry.embedding),
                        self.dimension,
                    )
                    continue
                prepared = self._prepare_vector(entry.embedding, self.dimension)[0]
                fid = int(entry.faiss_id)
                if fid in new_faiss_to_entry or fid <= 0:
                    fid = max_id + 1
                max_id = max(max_id, fid)
                vectors.append(prepared)
                ids.append(fid)
                new_faiss_to_entry[fid] = entry.entry_id
                new_entry_to_faiss[entry.entry_id] = fid

            if vectors:
                mat = np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)
                id_arr = np.array(ids, dtype=np.int64)
                new_index.add_with_ids(mat, id_arr)

            self._index = new_index
            self._faiss_to_entry = new_faiss_to_entry
            self._entry_to_faiss = new_entry_to_faiss
            self._next_id = max_id + 1
            logger.info("Rebuilt FAISS index with %d vectors.", len(vectors))
            return len(vectors)
