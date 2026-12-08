"""Dependency injection providers for FastAPI route handlers."""

from __future__ import annotations

from fastapi import Request

from app.config import RuntimeCacheSettings, Settings
from app.services.cache_service import CacheService


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_runtime_settings(request: Request) -> RuntimeCacheSettings:
    return request.app.state.runtime_settings


def get_cache_service(request: Request) -> CacheService:
    return request.app.state.cache_service
