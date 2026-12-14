"""Minimal Ollama client (local LLM, no paid APIs). Uses the REST API directly - no extra dependency."""

from __future__ import annotations

import time
from typing import Any

import requests

from apex.config import get_settings

_STATUS_CACHE: dict[str, Any] = {"t": 0.0, "status": None}


def ollama_status(force: bool = False) -> dict[str, Any]:
    """{'available': bool, 'models': [...], 'model': configured, 'model_installed': bool, 'error': str|None}."""
    if not force and _STATUS_CACHE["status"] is not None and time.time() - _STATUS_CACHE["t"] < 30:
        return _STATUS_CACHE["status"]
    s = get_settings()
    base, model = s.get("llm.base_url"), s.get("llm.model")
    status: dict[str, Any] = {"available": False, "models": [], "model": model, "model_installed": False,
                              "base_url": base, "error": None}
    try:
        r = requests.get(f"{base}/api/tags", timeout=2)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
        status.update(available=True, models=names,
                      model_installed=any(n == model or n.split(":")[0] == model.split(":")[0] for n in names))
    except Exception as exc:
        status["error"] = f"Ollama not reachable at {base} ({type(exc).__name__})"
    _STATUS_CACHE.update(t=time.time(), status=status)
    return status


def chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    s = get_settings()
    payload: dict[str, Any] = {"model": s.get("llm.model"), "messages": messages, "stream": False,
                               "options": {"temperature": float(s.get("llm.temperature", 0.1))}}
    if tools:
        payload["tools"] = tools
    r = requests.post(f"{s.get('llm.base_url')}/api/chat", json=payload, timeout=float(s.get("llm.timeout_s", 180)))
    r.raise_for_status()
    return r.json().get("message", {})
