"""Local sentence embedding generation using Sentence Transformers."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Generates L2-normalized dense embeddings for normalized queries."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self._dimension: int | None = None
        self._load_lock = threading.Lock()

    def _ensure_loaded(self) -> SentenceTransformer:
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading SentenceTransformer model '%s'...", self.model_name)
                    model = SentenceTransformer(self.model_name)
                    dim = model.get_sentence_embedding_dimension()
                    self._dimension = int(dim) if dim is not None else 384
                    self._model = model
                    logger.info(
                        "Loaded embedding model '%s' (dimension=%d).",
                        self.model_name,
                        self._dimension,
                    )
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._ensure_loaded()
        assert self._dimension is not None
        return self._dimension

    def warmup(self) -> None:
        """Eagerly load the embedding model during startup."""
        self._ensure_loaded()

    def encode(self, text: str) -> np.ndarray:
        """Encode a single text string into a 1-D L2-normalized float32 vector."""
        model = self._ensure_loaded()
        vector = model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        arr = np.asarray(vector, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[0]
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        return np.ascontiguousarray(arr, dtype=np.float32)
