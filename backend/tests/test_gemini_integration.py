"""Optional integration test for real Google Gemini API connectivity.

Skipped automatically when GEMINI_API_KEY is missing or left as a placeholder.
"""

from __future__ import annotations

import os

import pytest
from dotenv import dotenv_values

from app.services.gemini_service import GeminiService

_ENV_VALUES = dotenv_values(".env") if os.path.exists(".env") else {}
_ENV_VALUES_PARENT = dotenv_values("../.env") if os.path.exists("../.env") else {}
_API_KEY = (
    os.getenv("GEMINI_API_KEY")
    or _ENV_VALUES.get("GEMINI_API_KEY")
    or _ENV_VALUES_PARENT.get("GEMINI_API_KEY")
    or ""
).strip()
_HAS_REAL_KEY = bool(_API_KEY) and _API_KEY.lower() not in {
    "your_gemini_api_key_here",
    "changeme",
    "replace_me",
}


@pytest.mark.integration
@pytest.mark.skipif(not _HAS_REAL_KEY, reason="GEMINI_API_KEY is not configured.")
def test_real_gemini_connectivity() -> None:
    model = (
        os.getenv("GEMINI_MODEL")
        or _ENV_VALUES.get("GEMINI_MODEL")
        or _ENV_VALUES_PARENT.get("GEMINI_MODEL")
        or "gemini-3.5-flash-lite"
    )
    service = GeminiService(api_key=_API_KEY, default_model=model, timeout_seconds=30.0)
    result = service.generate("Reply with exactly the word: PONG")
    assert result.text
    assert result.model_id == model
