"""Embedding model wrapper.

We use a local sentence-transformers model so we never need an API key
for indexing. The model is downloaded on first use (~80MB) and cached
in ~/.cache/huggingface/.

Default: all-MiniLM-L6-v2 — small (80MB), fast, decent quality for code.
"""
from __future__ import annotations

import os
from typing import Iterable

# Lazy import so the rest of the app can load even if sentence-transformers
# isn't installed yet (e.g. during dependency install).
_model = None


def get_model():
    """Lazy-load and cache the sentence-transformers model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        name = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        print(f"  [embed] loading model: {name}")
        _model = SentenceTransformer(name)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of strings -> list of vectors (Python lists, JSON-safe)."""
    model = get_model()
    vectors = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return [v.tolist() for v in vectors]


def embed_query(text: str) -> list[float]:
    """Embed a single query string."""
    model = get_model()
    return model.encode([text], show_progress_bar=False, convert_to_numpy=True)[0].tolist()
