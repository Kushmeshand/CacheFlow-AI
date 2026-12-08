"""Text normalization and context canonicalization utilities."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_query(query: str) -> str:
    """Normalize a user query for consistent embedding and cache lookup.

    Applies Unicode NFKC normalization, trims outer whitespace, collapses
    internal whitespace runs to a single space, and lowercases the text.
    """
    normalized = unicodedata.normalize("NFKC", query)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip().lower()
    return normalized


def compute_context_hash(context: dict[str, str] | None) -> str:
    """Create a deterministic SHA-256 digest representing request context.

    Returns 'none' when no additional context metadata is provided.
    """
    if not context:
        return "none"
    canonical = json.dumps(context, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
