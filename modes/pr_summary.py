"""Mode 3: PR summary / diff review.

Given a diff (or a list of changed files), we:
  1. Parse the diff to identify which functions/classes changed.
  2. For each changed function, retrieve its callers (structural search).
  3. Retrieve the unchanged surrounding context — the class the changed
     method belongs to, the module-level helpers it relies on.
  4. Hand everything to the LLM with a "summarize what changed + flag
     blast radius" prompt.

The key value-add over `git diff` summary: vector search gives "what is
semantically related", but call-graph search gives "what could break if
this function's signature changes" — and those are different questions.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from indexing.faiss_store import FaissStore
from llm import chat_simple
from retrieval.semantic_search import search, format_chunks_for_prompt
from retrieval.call_graph import find_callers


SYSTEM_PROMPT = """You are a senior engineer reviewing a pull request.

Given a diff, the unchanged context around the changes, and a list of \
callers for each modified function, you produce a focused PR review:

1. **Summary** (1-2 sentences): what does this PR change at a high level?
2. **Per-function changes**: for each modified function, describe the \
behavior change in plain English.
3. **Blast radius**: for each modified function, list the callers that \
might be affected. Flag any caller whose expected behavior could change.
4. **Risks / things to verify**: anything that needs manual testing, \
backward-compat concerns, or edge cases that aren't covered by the diff.

Be concise. Cite file paths and line numbers. Don't make up callers — \
only use the ones in the structural search results."""


def _parse_diff_functions(diff: str) -> list[dict]:
    """Extract {file, function_name, change_type, hunk} for each function in a diff.

    This is a heuristic — we look for `@@` headers and the nearest function
    definition above them. For production use you'd lean on tree-sitter to
    map hunks to AST nodes, but for the prototype this works.
    """
    out = []
    current_file = None
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:]
        elif line.startswith("--- a/"):
            continue
        elif line.startswith("@@"):
            # Try to find the function context from the diff context lines.
            m = re.search(r"@@.*@@\s*(?:def|function|class)\s+([A-Za-z_][A-Za-z0-9_]*)", line)
            if m:
                out.append({
                    "file": current_file,
                    "function": m.group(1),
                })
    return out


def _load_diff(source: str) -> str:
    """Load a diff. `source` is either a file path or a literal diff string."""
    p = Path(source)
    if p.exists() and p.is_file():
        return p.read_text()
    return source


def review_pr(
    store: FaissStore,
    repo_path: str,
    diff_source: str,
) -> str:
    """Summarize a PR / diff and flag blast radius."""
    diff = _load_diff(diff_source)
    if not diff.strip():
        return "Empty diff."

    print(f"  [pr] diff size: {len(diff)} chars")
    changed = _parse_diff_functions(diff)
    print(f"  [pr] identified {len(changed)} changed functions in diff")

    # For each changed function, get its callers.
    blast_radius = []
    seen = set()
    for change in changed:
        fname = change["function"]
        if fname in seen:
            continue
        seen.add(fname)
        callers = find_callers(repo_path, fname)
        if callers:
            blast_radius.append({
                "function": fname,
                "file": change.get("file"),
                "callers": callers,
            })

    # Also do a semantic search over the diff text to find related code
    # that might be affected even if not in the call graph.
    sem = search(store, diff[:2000], k=4)
    related = [c for c, _ in sem]

    # Compose the prompt.
    context_chunks = related
    context_block = format_chunks_for_prompt(context_chunks) if context_chunks else "(no semantic matches)"

    blast_block_lines = []
    for br in blast_radius:
        lines = [f"  - {c['file']}:{c['line']} (in {c['containing_function']})" for c in br["callers"][:8]]
        blast_block_lines.append(f"Callers of `{br['function']}`:")
        blast_block_lines.extend(lines)
        blast_block_lines.append("")
    blast_block = "\n".join(blast_block_lines) if blast_block_lines else "(no call-graph matches)"

    user_prompt = f"""Diff:

```diff
{diff[:6000]}
```

Semantically related code chunks (unchanged context that may be affected):

{context_block}

Callers of each modified function (structural search):

{blast_block}

Now produce the PR review per your instructions."""

    return chat_simple(user_prompt, system_prompt=SYSTEM_PROMPT)
