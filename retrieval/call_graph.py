"""Structural call-graph search.

The key insight: vector similarity cannot reliably answer "who calls
function X?". That's a structural question — it requires looking at the
actual function body and finding the call. This module does that with
tree-sitter, parsing each file's AST and walking it for call nodes.

This is what separates this project from a naive RAG. We use it in two
places:
  1. PR summary mode — find what calls the modified function so we can
     warn about blast radius.
  2. Bug localization mode — once we suspect a function from the error
     trace, find its callers to check for similar patterns.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from ingestion.chunker import (
    chunk_repo,
    EXT_TO_LANG,
    LANG_NODE_KINDS,
    CALL_NODE_KINDS,
    _get_parser_for_file,
    kind, text, children, field_child, start_line, start_byte, end_byte,
    parent_of, root_of,
)
from ingestion.clone import iter_source_files


def _call_target_text(call_node, source: bytes) -> str:
    """Extract the textual representation of what is being called.

    For `self.authenticate(user)`, returns "self.authenticate".
    For `requests.get(...)`, returns "requests.get".
    For `foo()`, returns "foo".
    """
    fn_node = field_child(call_node, "function")
    if fn_node is not None:
        return text(fn_node, source)
    for c in children(call_node):
        k = kind(c)
        if k not in ("(", ")", "arguments", "argument_list"):
            return text(c, source)
    return ""


def find_callers(repo_path: str, function_name: str) -> list[dict]:
    """Find every call site of `function_name` in the repo.

    Matches calls like:
        function_name(...)
        obj.function_name(...)
        self.function_name(...)
        SomeClass.method_name(...)

    Returns a list of dicts: {file, line, containing_function, call_text}
    """
    results: list[dict] = []
    target = function_name

    for path in iter_source_files(repo_path):
        lang = EXT_TO_LANG.get(path.suffix.lower())
        if not lang:
            continue
        call_kinds = CALL_NODE_KINDS.get(lang, [])
        if not call_kinds:
            continue
        lang_str: str = lang  # narrow for type-checker

        parser, _ = _get_parser_for_file(path)
        if parser is None:
            continue

        try:
            source_bytes = path.read_bytes()
        except OSError:
            continue
        # tree-sitter 0.26 wants str; keep bytes for offset-based slicing.
        source_str = source_bytes.decode("utf-8", errors="replace")
        try:
            tree = parser.parse(source_str)
        except Exception:
            continue

        rn = root_of(tree)

        def walk(node, enclosing: Optional[str] = None) -> None:
            type_set = LANG_NODE_KINDS.get(lang_str) or {}
            func_kinds = type_set.get("function")
            wanted_func = set()
            if isinstance(func_kinds, str):
                wanted_func.add(func_kinds)
            elif isinstance(func_kinds, list):
                wanted_func.update(func_kinds)

            new_enclosing = enclosing
            k = kind(node)
            if k in wanted_func:
                name_node = field_child(node, "name")
                if name_node is not None:
                    new_enclosing = text(name_node, source_bytes)
                else:
                    for c in children(node):
                        if kind(c) in ("identifier", "property_identifier"):
                            new_enclosing = text(c, source_bytes)
                            break

            if k in call_kinds:
                target_text = _call_target_text(node, source_bytes)
                if target_text == target or target_text.endswith("." + target):
                    call_line = text(node, source_bytes).strip()
                    results.append({
                        "file": str(path),
                        "line": start_line(node) + 1,  # 1-indexed
                        "containing_function": new_enclosing or "<module>",
                        "call_text": call_line[:200],
                    })

            for child in children(node):
                walk(child, new_enclosing)

        walk(rn)

    return results


def find_function_definition(repo_path: str, function_name: str) -> list[dict]:
    """Find the source definitions of a function/class by name."""
    chunks = chunk_repo(repo_path)
    out = []
    for c in chunks:
        if c.name == function_name:
            out.append({
                "file": c.file_path,
                "line": c.start_line + 1,
                "qualified_name": c.qualified_name,
                "chunk_type": c.chunk_type,
                "code": c.code,
            })
    return out
