"""Standalone UI settings."""

import os


def api_base_url() -> str:
    return os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
