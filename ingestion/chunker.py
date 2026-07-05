"""
AST-aware code chunking using tree-sitter.

This is the heart of the project: instead of chunking code by character count
(like prose), we parse it into a syntax tree and extract whole functions
and classes as chunks. This means a chunk is never half a function, never
separated from its docstring, and never cut off mid-logic.

Supported languages: Python, JavaScript, TypeScript, TSX, Go, Rust, Java,
Ruby, C, C++.

IMPORTANT: tree-sitter 0.26 wants `str` source (not bytes), and its
`start_byte` / `end_byte` are byte offsets in the source's UTF-8 encoding.
We therefore keep TWO views of the source: the `str` for parsing, and the
raw `bytes` for slicing to extract node text. The byte view lets us extract
text for any node without worrying about how many bytes a multi-byte
character took.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

try:
    from tree_sitter_language_pack import get_parser
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "tree_sitter_language_pack is not installed.\n"
        "Install it with: pip install tree_sitter_language_pack"
    ) from e


# ---------------------------------------------------------------------------
# Thin adapter over the native tree-sitter node API. Different versions of
# the binding have used different conventions; this module centralizes
# those differences so the rest of the code reads normally.
#
# Source data is kept as `bytes` because tree-sitter offsets are byte-based.
# `text(node, source_bytes)` decodes for us.
# ---------------------------------------------------------------------------

def kind(node) -> str:
    """Return the node's grammar kind (e.g. 'function_definition')."""
    if node is None:
        return ""
    if hasattr(node, "kind") and callable(getattr(node, "kind")):
        return node.kind()
    return getattr(node, "type", "")


def text(node, source: bytes) -> str:
    """Return the source text covered by node, decoded as utf-8.

    `source` is the raw bytes of the file; byte offsets map directly.
    """
    if node is None:
        return ""
    sb = start_byte(node)
    eb = end_byte(node)
    if sb is None or eb is None:
        return ""
    return source[sb:eb].decode("utf-8", errors="replace")


def start_byte(node) -> int | None:
    if node is None:
        return None
    if hasattr(node, "start_byte") and callable(getattr(node, "start_byte")):
        return node.start_byte()
    return getattr(node, "start_byte", None)


def end_byte(node) -> int | None:
    if node is None:
        return None
    if hasattr(node, "end_byte") and callable(getattr(node, "end_byte")):
        return node.end_byte()
    return getattr(node, "end_byte", None)


def start_line(node) -> int:
    """0-indexed start line."""
    if node is None:
        return 0
    if hasattr(node, "start_position") and callable(getattr(node, "start_position")):
        pt = node.start_position()
        if hasattr(pt, "row"):
            return pt.row
        if isinstance(pt, (tuple, list)) and len(pt) >= 1:
            return pt[0]
    sp = getattr(node, "start_point", None)
    if sp is not None:
        try:
            return sp[0]
        except (TypeError, IndexError):
            pass
    return 0


def end_line(node) -> int:
    if node is None:
        return 0
    if hasattr(node, "end_position") and callable(getattr(node, "end_position")):
        pt = node.end_position()
        if hasattr(pt, "row"):
            return pt.row
        if isinstance(pt, (tuple, list)) and len(pt) >= 1:
            return pt[0]
    ep = getattr(node, "end_point", None)
    if ep is not None:
        try:
            return ep[0]
        except (TypeError, IndexError):
            pass
    return 0


def children(node) -> list:
    """Return a list of child nodes (works across API versions)."""
    if node is None:
        return []
    if hasattr(node, "child_count") and callable(getattr(node, "child_count")):
        n = node.child_count()
        return [node.child(i) for i in range(n)]
    return list(getattr(node, "children", []))


def field_child(node, field_name: str):
    if node is None:
        return None
    fn = getattr(node, "child_by_field_name", None)
    if fn is None:
        return None
    return fn(field_name)


def first_named_child(node):
    """Return the first child that is_named, or first child, or None."""
    if node is None:
        return None
    cs = children(node)
    for c in cs:
        v = getattr(c, "is_named", None)
        if callable(v):
            v = v()
        if v:
            return c
    return cs[0] if cs else None


def prev_sibling_of(node):
    """Return the previous sibling of node, or None.

    In tree-sitter 0.26 the binding doesn't expose prev_sibling directly,
    so we use a TreeCursor to walk backwards from this node.
    """
    if node is None:
        return None
    if hasattr(node, "prev_sibling") and not callable(getattr(node, "prev_sibling")):
        return node.prev_sibling
    parent = parent_of(node)
    if parent is None:
        return None
    cur = parent.walk() if hasattr(parent, "walk") else None
    if cur is None:
        return None
    if not cur.goto_first_child():
        return None
    prev = None
    while cur.node is not node:
        prev = cur.node
        if not cur.goto_next_sibling():
            return None
    return prev


def parent_of(node):
    """Return the parent node, handling API differences."""
    if node is None:
        return None
    p = getattr(node, "parent", None)
    if callable(p):
        try:
            return p()
        except Exception:
            return None
    return p


def root_of(tree):
    """Get the root node of a parsed tree, handling API differences."""
    if tree is None:
        return None
    rn = getattr(tree, "root_node", None)
    if callable(rn):
        return rn()
    return rn


# ---------------------------------------------------------------------------
# Language config: extension -> tree-sitter language name, and which AST
# node kinds represent "function" and "class" for that language.
# ---------------------------------------------------------------------------

EXT_TO_LANG = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".jsx": "javascript",
    ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".rb": "ruby",
    ".c": "c", ".h": "c",
    ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp",
    ".hpp": "cpp", ".hh": "cpp",
}


LANG_NODE_KINDS = {
    "python":     {"function": "function_definition", "class": "class_definition"},
    "javascript": {"function": ["function_declaration", "method_definition", "arrow_function"],
                   "class": "class_declaration"},
    "typescript": {"function": ["function_declaration", "method_definition", "arrow_function"],
                   "class": "class_declaration"},
    "go":    {"function": "function_declaration", "class": "type_spec"},
    "rust":  {"function": "function_item", "class": "struct_item"},
    "java":  {"function": "method_declaration", "class": "class_declaration"},
    "ruby":  {"function": "method", "class": "class"},
    "c":     {"function": "function_definition", "class": "struct_specifier"},
    "cpp":   {"function": "function_definition", "class": "class_specifier"},
}


# Call-site node kinds (used by call_graph.py).
CALL_NODE_KINDS = {
    "python":     ["call"],
    "javascript": ["call_expression"],
    "typescript": ["call_expression"],
    "go":    ["call_expression"],
    "rust":  ["call_expression"],
    "java":  ["method_invocation"],
    "ruby":  ["call", "method_call"],
    "c":     ["call_expression"],
    "cpp":   ["call_expression"],
}


# ---------------------------------------------------------------------------
# CodeChunk dataclass
# ---------------------------------------------------------------------------

@dataclass
class CodeChunk:
    """One chunk = one whole function or class, with metadata."""
    code: str
    file_path: str
    language: str
    chunk_type: str         # "function" or "class"
    name: str               # function or class name (or "<anonymous>")
    start_line: int         # 0-indexed
    end_line: int           # 0-indexed, inclusive
    docstring: str = ""
    qualified_name: str = ""
    parent_class: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def embedding_text(self) -> str:
        """What we actually embed.

        Docstring first so the embedding model sees natural-language intent
        (matches "how do I authenticate?" style queries), then code so it
        also matches "show me the function that calls requests.post" style.
        """
        parts = []
        if self.docstring:
            parts.append(self.docstring.strip())
        parts.append(self.code)
        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Docstring / name extraction
# ---------------------------------------------------------------------------

def _extract_python_docstring(node, source: bytes) -> str:
    body = field_child(node, "body")
    if body is None:
        return ""
    first = first_named_child(body)
    if first is None:
        return ""
    k = kind(first)
    if k == "string":
        raw = text(first, source).strip()
    elif k == "expression_statement":
        inner = first_named_child(first)
        if inner is None or kind(inner) != "string":
            return ""
        raw = text(inner, source).strip()
    else:
        return ""
    for q in ('"""', "'''"):
        if raw.startswith(q) and raw.endswith(q) and len(raw) >= 6:
            return raw[3:-3].strip()
        if raw.startswith(q) and "\n" in raw:
            return raw[3:].strip()
    if len(raw) >= 2 and raw[0] in ('"', "'") and raw[-1] == raw[0]:
        return raw[1:-1].strip()
    return raw


def _extract_docstring(node, source: bytes, language: str) -> str:
    if language == "python":
        return _extract_python_docstring(node, source)
    prev = prev_sibling_of(node)
    if prev is not None and kind(prev) == "comment":
        return text(prev, source).strip().lstrip("/#* ").strip()
    return ""


def _node_name(node, source: bytes, language: str) -> str:
    name_node = field_child(node, "name")
    if name_node is not None:
        return text(name_node, source)
    for c in children(node):
        if kind(c) in ("identifier", "property_identifier", "type_identifier"):
            return text(c, source)
    return "<anonymous>"


def _class_name_for_method(method_node, source: bytes) -> str:
    cur = parent_of(method_node)
    while cur is not None:
        k = kind(cur)
        if k in ("class_definition", "class_declaration", "class", "class_specifier", "struct_item", "struct_specifier"):
            name_node = field_child(cur, "name")
            if name_node is not None:
                return text(name_node, source)
        cur = parent_of(cur)
    return ""


# ---------------------------------------------------------------------------
# Walker: harvest function/class nodes
# ---------------------------------------------------------------------------

def _walk(node, source: bytes, language: str, file_path: str, out: list) -> None:
    type_set = LANG_NODE_KINDS.get(language) or {}
    func_kinds = type_set.get("function")
    class_kind = type_set.get("class")
    wanted = set()
    if isinstance(func_kinds, str):
        wanted.add(func_kinds)
    elif isinstance(func_kinds, list):
        wanted.update(func_kinds)
    if class_kind:
        wanted.add(class_kind)

    k = kind(node)
    if k in wanted:
        name = _node_name(node, source, language)
        docstring = _extract_docstring(node, source, language)
        parent = _class_name_for_method(node, source) if k != class_kind else ""
        chunk_type = "class" if k == class_kind else "function"
        qualified = f"{parent}.{name}" if parent else name
        out.append(CodeChunk(
            code=text(node, source),
            file_path=file_path,
            language=language,
            chunk_type=chunk_type,
            name=name,
            start_line=start_line(node),
            end_line=end_line(node),
            docstring=docstring,
            qualified_name=qualified,
            parent_class=parent,
        ))

    for child in children(node):
        _walk(child, source, language, file_path, out)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _get_parser_for_file(path: Path) -> tuple[Any, str | None]:
    lang = EXT_TO_LANG.get(path.suffix.lower())
    if not lang:
        return None, None
    try:
        parser = get_parser(lang)
        return parser, lang
    except Exception:
        return None, None


def chunk_file(path: Path) -> list[CodeChunk]:
    """Parse a single source file and return its function/class chunks.

    Reads the file as bytes, then decodes for the parser. The bytes are
    kept around for slicing when extracting node text (see `text` helper).
    """
    parser, language = _get_parser_for_file(path)
    if parser is None:
        return []
    try:
        source_bytes = path.read_bytes()
    except OSError:
        return []
    # tree-sitter 0.26 wants str; we also keep bytes for offset-based slicing.
    source_str = source_bytes.decode("utf-8", errors="replace")
    try:
        tree = parser.parse(source_str)
    except Exception as e:
        print(f"  [chunker] parse failed for {path}: {e}")
        return []
    rn = root_of(tree)
    out: list[CodeChunk] = []
    _walk(rn, source_bytes, language, str(path), out)
    return out


def chunk_repo(repo_path: str) -> list[CodeChunk]:
    """Walk a repo and chunk every source file."""
    from .clone import iter_source_files

    all_chunks: list[CodeChunk] = []
    files = list(iter_source_files(repo_path))
    print(f"  [chunker] scanning {len(files)} source files")
    for i, f in enumerate(files, 1):
        chunks = chunk_file(f)
        all_chunks.extend(chunks)
        if i % 50 == 0:
            print(f"  [chunker]   {i}/{len(files)} files, {len(all_chunks)} chunks so far")
    print(f"  [chunker] done: {len(all_chunks)} chunks from {len(files)} files")
    return all_chunks


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("usage: python -m ingestion.chunker <path-to-repo>")
        sys.exit(1)
    chunks = chunk_repo(sys.argv[1])
    by_lang = {}
    for c in chunks:
        by_lang[c.language] = by_lang.get(c.language, 0) + 1
    print(f"by language: {by_lang}")
    if chunks:
        sample = chunks[0]
        print(f"\n--- sample chunk ({sample.qualified_name} in {sample.file_path}) ---")
        print(f"lines {sample.start_line}-{sample.end_line}, type={sample.chunk_type}")
        print(f"docstring: {sample.docstring[:120]!r}")
        print(f"code:\n{sample.code[:400]}")
