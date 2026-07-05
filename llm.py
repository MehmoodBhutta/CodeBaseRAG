"""OpenRouter LLM client.

OpenRouter exposes an OpenAI-compatible chat completions API, so we just
use the requests library. The API key MUST come from the OPENROUTER_API_KEY
environment variable — we never hardcode it and never read it from a file.

This module is the only place that talks to a network LLM. If the key is
missing, we raise immediately with a clear error.
"""
from __future__ import annotations

import os
import sys
from typing import Optional

import requests


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class MissingAPIKeyError(RuntimeError):
    """Raised when OPENROUTER_API_KEY isn't set."""


def get_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise MissingAPIKeyError(
            "OPENROUTER_API_KEY is not set.\n"
            "Get a key at https://openrouter.ai/keys, then:\n"
            "  export OPENROUTER_API_KEY=sk-or-...\n"
            "  ./run.sh explain <repo_url> 'how does auth work?'"
        )
    return key


def chat(
    messages: list[dict],
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 1200,
    timeout: int = 120,
) -> str:
    """Send a chat completion request to OpenRouter and return the text reply.

    messages: [{"role": "system"|"user"|"assistant", "content": "..."}, ...]
    model:    defaults to env LLM_MODEL, then "openai/gpt-4o-mini".
    """
    key = get_api_key()
    model_name = model or os.environ.get("LLM_MODEL", "openai/gpt-4o-mini")

    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/local/codebase-rag",
        "X-Title": "codebase-rag",
    }

    try:
        resp = requests.post(OPENROUTER_URL, json=payload, headers=headers, timeout=timeout)
    except requests.RequestException as e:
        raise RuntimeError(f"network error calling OpenRouter: {e}") from e

    if resp.status_code != 200:
        # Surface the actual error body so users can debug.
        raise RuntimeError(
            f"OpenRouter returned HTTP {resp.status_code}\n"
            f"body: {resp.text[:500]}"
        )

    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"unexpected OpenRouter response shape: {data}") from e


def chat_simple(user_prompt: str, system_prompt: str = "", **kwargs) -> str:
    """Convenience: single user turn with optional system prompt."""
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    return chat(msgs, **kwargs)
