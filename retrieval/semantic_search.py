"""Semantic search over the FAISS index.

Given a natural-language query (or an error message), embed it the same
way we embedded the chunks and return the top-k most similar chunks.
"""
from __future__ import annotations

from typing import Optional

from indexing.embed import embed_query
from indexing.faiss_store import FaissStore


def search(store: FaissStore, query: str, k: int = 5) -> list[tuple[dict, float]]:
    """Return [(chunk_meta, distance), ...] sorted by closest first."""
    vec = embed_query(query)
    return store.search(vec, k=k)


def format_chunks_for_prompt(chunks: list[dict], max_code_chars: int = 2500) -> str:
    """Render retrieved chunks as a prompt-friendly context block.

    Each chunk is rendered with file path, line range, and the code itself
    in a fenced block. We cap per-chunk code length so a single huge file
    doesn't blow out the context window.
    """
    parts = []
    for c in chunks:
        path = c.get("file_path", "<unknown>")
        start = c.get("start_line", 0)
        end = c.get("end_line", 0)
        qname = c.get("qualified_name") or c.get("name", "<anon>")
        code = c.get("code", "")
        if len(code) > max_code_chars:
            code = code[:max_code_chars] + "\n# ... (truncated)"
        parts.append(
            f"File: {path} :: {qname}  (lines {start}-{end})\n"
            f"```\n{code}\n```"
        )
    return "\n\n".join(parts)
