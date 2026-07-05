"""Mode 1: Explain how a feature is implemented and where it's called from.

This is the core RAG flow:
  1. Embed the user's natural-language question
  2. Find the top-k most semantically similar code chunks
  3. For the top function matches, ALSO find their callers (structural search)
  4. Hand everything to the LLM with a clear "cite file:line" prompt

The structural pass is what makes the answer trustworthy. Without it, the
LLM often hallucinates "this function is called from X" because it doesn't
actually know — vector similarity can't tell it.
"""
from __future__ import annotations

import sys
from pathlib import Path

from indexing.faiss_store import FaissStore
from llm import chat_simple
from retrieval.semantic_search import search, format_chunks_for_prompt
from retrieval.call_graph import find_callers


SYSTEM_PROMPT = """You are a code archaeologist. Given retrieved code snippets \
and their file paths, you answer questions about how a feature is implemented \
in a GitHub repository.

Rules you MUST follow:
- Cite file paths and line numbers for every claim (e.g. `src/foo.py:42`).
- If the retrieved chunks don't actually answer the question, say so \
explicitly — do not make up file paths or function names.
- For "where is this called from" questions, only list call sites shown \
in the structural search results; do not invent callers.
- Be concise. Use short paragraphs and bullet lists. No filler."""


def explain(store: FaissStore, repo_path: str, question: str, k: int = 5) -> str:
    """Answer a "how does X work / where is X called" question."""
    print(f"  [explain] retrieving top-{k} chunks for: {question!r}")
    results = search(store, question, k=k)
    if not results:
        return "No chunks indexed yet — did you forget to run `./run.sh index <repo>`?"

    chunks = [c for c, _ in results]
    print(f"  [explain] found {len(chunks)} candidate chunks")

    # For the top function-like chunks, find their callers structurally.
    # This is the "who calls this?" answer that vector search can't give.
    call_graph_section = ""
    seen_functions = set()
    for c in chunks:
        if c.get("chunk_type") != "function":
            continue
        name = c.get("name")
        if not name or name in seen_functions:
            continue
        seen_functions.add(name)
        callers = find_callers(repo_path, name)
        if callers:
            lines = [f"  - {x['file']}:{x['line']} (in {x['containing_function']})" for x in callers[:10]]
            call_graph_section += f"\nCallers of `{name}`:\n" + "\n".join(lines) + "\n"

    code_section = format_chunks_for_prompt(chunks)
    user_prompt = f"""Question: {question}

Retrieved code chunks (file path :: qualified_name, line range, then code):

{code_section}
{f"Structural call-graph results:{call_graph_section}" if call_graph_section else ""}

Please explain how this feature is implemented, citing the file paths and line \
numbers from the retrieved chunks. If call sites are shown above, list which \
functions call each retrieved function."""

    return chat_simple(user_prompt, system_prompt=SYSTEM_PROMPT)
