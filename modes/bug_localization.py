"""Mode 2: Bug localization.

Given an error message (or stack trace), find the most likely function
where the bug originates. We use two signals:

  1. Semantic search: the error message text is embedded and matched
     against chunk docstrings + code. Functions whose docstrings talk
     about the same area (e.g. "parse URL", "validate auth") rank high.
  2. Heuristic: if the error mentions a file path or function name
     (e.g. "AttributeError in requests.get: 'NoneType' object has no
     attribute 'user_id'"), we look for that name in the repo and
     surface it as a high-confidence candidate.

The LLM then writes a hypothesis: "based on these chunks, the most likely
culprit is X because Y".
"""
from __future__ import annotations

import re
from pathlib import Path

from indexing.faiss_store import FaissStore
from llm import chat_simple
from retrieval.semantic_search import search, format_chunks_for_prompt
from retrieval.call_graph import find_function_definition


SYSTEM_PROMPT = """You are a senior engineer debugging a production error.

Given an error message and a set of candidate code chunks from the repo, \
you will identify the most likely function where the bug originates and \
explain WHY. Be specific:
- Quote the exact line(s) from the retrieved code that are suspicious.
- Explain what value would have to be None/wrong/empty for the error to occur.
- Suggest a 1-line fix or next debugging step.
- Cite the file path and line numbers.

If the candidates don't look related, say so — don't fabricate a cause."""


# Pulls things that look like function names, attribute chains, or file paths
# out of an error message.
ATTR_RE = re.compile(r"'([A-Za-z_][A-Za-z0-9_.]*)'")
FILE_LINE_RE = re.compile(r'File "([^"]+)", line (\d+)')


def _extract_heuristics(error: str) -> list[str]:
    """Pull likely-relevant identifiers out of the error string."""
    candidates = []
    # 1) Python-style attribute access: 'NoneType' has no attribute 'X'
    candidates.extend(ATTR_RE.findall(error))
    # 2) File references in tracebacks
    for path, _line in FILE_LINE_RE.findall(error):
        candidates.append(Path(path).name)  # basename only
    # 3) Trailing "object has no attribute 'X'"  ->  X
    m = re.search(r"has no attribute ['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]", error)
    if m:
        candidates.append(m.group(1))
    # 4) "name 'X' is not defined"
    m = re.search(r"name ['\"]([A-Za-z_][A-Za-z0-9_]*)['\"] is not defined", error)
    if m:
        candidates.append(m.group(1))
    return list(dict.fromkeys(candidates))  # de-dup, preserve order


def localize(store: FaissStore, repo_path: str, error: str, k: int = 5) -> str:
    """Find where an error message most likely originates."""
    print(f"  [bug] localizing: {error!r}")

    # Signal 1: semantic search with the raw error.
    sem = search(store, error, k=k)
    chunks = [c for c, _ in sem]

    # Signal 2: heuristic — look up any extracted identifiers as definitions.
    candidates = _extract_heuristics(error)
    print(f"  [bug] extracted identifiers from error: {candidates}")

    # For each candidate, find the function definition and inject it.
    extra = []
    for ident in candidates[:5]:  # cap to avoid spam
        defs = find_function_definition(repo_path, ident)
        for d in defs:
            extra.append({
                "file_path": d["file"],
                "start_line": d["line"] - 1,
                "end_line": d["line"] - 1,
                "qualified_name": d["qualified_name"],
                "code": d["code"][:1500],
            })
    # Merge: heuristics first (more reliable), then semantic.
    seen = set()
    merged = []
    for c in extra + chunks:
        key = (c.get("file_path"), c.get("qualified_name"), c.get("start_line"))
        if key in seen:
            continue
        seen.add(key)
        merged.append(c)
    merged = merged[:k]

    if not merged:
        return "No matches found. Did you run `./run.sh index <repo>` first?"

    context = format_chunks_for_prompt(merged)
    user_prompt = f"""Error message / stack trace:

```
{error}
```

Candidate code chunks (heuristic matches first, then semantic matches):

{context}

Identify the most likely origin of this error. Be specific: quote the \
suspicious lines, explain the precondition that would trigger the error, \
and suggest a fix. Cite file paths and line numbers."""

    return chat_simple(user_prompt, system_prompt=SYSTEM_PROMPT)
