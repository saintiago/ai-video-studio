"""Resolve Gemini API key from env (GEMINI_API_KEY) or ~/.config/gemini-api/config.yaml."""

import os
from pathlib import Path
from google import genai
from google.genai import types


def resolve_api_key() -> str | None:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key
    cfg_path = Path.home() / ".config" / "gemini-api" / "config.yaml"
    if cfg_path.exists():
        import yaml

        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        sec = data.get("security") or {}
        if isinstance(sec, dict) and sec.get("api_key"):
            return str(sec["api_key"])
        if data.get("api_key"):
            return str(data["api_key"])
    return None


def make_client(timeout_s: int | None = None, api_version: str | None = None) -> genai.Client:
    key = resolve_api_key()
    if not key:
        raise RuntimeError(
            "No Gemini API key found. Set GEMINI_API_KEY or run `gemini-api configure --api-key ...`."
        )
    opts = {}
    if timeout_s is not None:
        opts["timeout"] = timeout_s * 1000
    if api_version is not None:
        opts["api_version"] = api_version
    if opts:
        return genai.Client(api_key=key, http_options=types.HttpOptions(**opts))
    return genai.Client(api_key=key)
