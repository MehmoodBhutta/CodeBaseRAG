"""CLI entry point for codebase-rag.

Subcommands:
  index <repo_url_or_local_path>   clone (if URL) and build the FAISS index
  explain <repo> <question>        answer a "how does X work" question
  bug <repo> <error_message>       localize the source of an error
  pr <repo> <diff_file_or_diff>    summarize a diff + flag blast radius
  find-callers <repo> <function>   list call sites of a function (no LLM)

The default index location is ./data/<repo_name>_index/. Re-running index
is idempotent — it skips the clone if the dir exists and rebuilds the index
from scratch (FAISS is small enough that this is fine).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from ingestion.clone import clone_repo
from ingestion.chunker import chunk_repo
from indexing.embed import embed_texts, get_model
from indexing.faiss_store import FaissStore
from modes import explain_feature, bug_localization, pr_summary
from retrieval.call_graph import find_callers


def _slug_from_repo(repo: str) -> str:
    """Turn a URL or path into a directory-friendly slug."""
    name = repo.rstrip("/").split("/")[-1]
    if name.endswith(".git"):
        name = name[:-4]
    return name or "repo"


def _index_dir_for(repo: str) -> str:
    return f"data/{_slug_from_repo(repo)}_index"


def _resolve_repo_path(repo: str) -> str:
    """If repo is a URL, clone it. If a local path, return it absolute."""
    if repo.startswith(("http://", "https://", "git@", "ssh://")):
        target = f"data/{_slug_from_repo(repo)}"
        return clone_repo(repo, target)
    p = Path(repo).expanduser().resolve()
    if not p.exists():
        print(f"error: path {p} does not exist", file=sys.stderr)
        sys.exit(2)
    return str(p)


def cmd_index(args) -> int:
    repo = args.repo
    print(f"=== INDEX: {repo} ===")
    repo_path = _resolve_repo_path(repo)
    chunks = chunk_repo(repo_path)
    if not chunks:
        print("no chunks extracted — is the repo empty or unsupported?", file=sys.stderr)
        return 1
    print(f"  [index] embedding {len(chunks)} chunks...")
    texts = [c.embedding_text for c in chunks]
    vectors = embed_texts(texts)
    dim = len(vectors[0])
    store = FaissStore(dim=dim)
    store.add(chunks, vectors)
    out_dir = _index_dir_for(repo)
    store.save(out_dir)
    print(f"=== INDEX DONE: {len(chunks)} chunks -> {out_dir} ===")
    return 0


def _load_or_index(repo: str) -> tuple[FaissStore, str]:
    """Load a prebuilt index if it exists, otherwise build one."""
    index_dir = _index_dir_for(repo)
    if Path(index_dir, "index.faiss").exists():
        return FaissStore.load(index_dir), _resolve_repo_path(repo)
    print(f"  [cli] no index at {index_dir}, building one now...")
    repo_path = _resolve_repo_path(repo)
    chunks = chunk_repo(repo_path)
    texts = [c.embedding_text for c in chunks]
    vectors = embed_texts(texts)
    store = FaissStore(dim=len(vectors[0]) if vectors else 384)
    store.add(chunks, vectors)
    store.save(index_dir)
    return store, repo_path


def cmd_explain(args) -> int:
    store, repo_path = _load_or_index(args.repo)
    answer = explain_feature.explain(store, repo_path, args.question, k=args.k)
    print("\n" + "=" * 70)
    print(answer)
    print("=" * 70)
    return 0


def cmd_bug(args) -> int:
    store, repo_path = _load_or_index(args.repo)
    answer = bug_localization.localize(store, repo_path, args.error, k=args.k)
    print("\n" + "=" * 70)
    print(answer)
    print("=" * 70)
    return 0


def cmd_pr(args) -> int:
    store, repo_path = _load_or_index(args.repo)
    answer = pr_summary.review_pr(store, repo_path, args.diff)
    print("\n" + "=" * 70)
    print(answer)
    print("=" * 70)
    return 0


def cmd_find_callers(args) -> int:
    repo_path = _resolve_repo_path(args.repo)
    callers = find_callers(repo_path, args.function)
    if not callers:
        print(f"no callers of {args.function!r} found")
        return 0
    print(f"Found {len(callers)} call site(s) of {args.function!r}:")
    for c in callers:
        print(f"  {c['file']}:{c['line']}  in {c['containing_function']}()")
        print(f"    {c['call_text']}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="codebase-rag",
        description="Chat with a GitHub repo via AST-aware RAG.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="clone + index a repo")
    p_index.add_argument("repo", help="GitHub URL or local path")
    p_index.set_defaults(func=cmd_index)

    p_explain = sub.add_parser("explain", help="explain a feature")
    p_explain.add_argument("repo", help="GitHub URL or local path")
    p_explain.add_argument("question", help="natural-language question")
    p_explain.add_argument("-k", type=int, default=5, help="top-k chunks to retrieve")
    p_explain.set_defaults(func=cmd_explain)

    p_bug = sub.add_parser("bug", help="localize an error message")
    p_bug.add_argument("repo", help="GitHub URL or local path")
    p_bug.add_argument("error", help="error message or stack trace snippet")
    p_bug.add_argument("-k", type=int, default=5, help="top-k chunks to retrieve")
    p_bug.set_defaults(func=cmd_bug)

    p_pr = sub.add_parser("pr", help="summarize a PR diff")
    p_pr.add_argument("repo", help="GitHub URL or local path")
    p_pr.add_argument("diff", help="path to a .diff/.patch file, or '-' for stdin")
    p_pr.set_defaults(func=cmd_pr)

    p_fc = sub.add_parser("find-callers", help="structural call search (no LLM)")
    p_fc.add_argument("repo", help="GitHub URL or local path")
    p_fc.add_argument("function", help="function name to find call sites of")
    p_fc.set_defaults(func=cmd_find_callers)

    args = parser.parse_args(argv)

    # Diff-from-stdin support.
    if args.command == "pr" and args.diff == "-":
        args.diff = sys.stdin.read()

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
