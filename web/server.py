"""FastAPI server for codebase-rag.

Endpoints:
  GET  /                       -> serves the single-page UI
  GET  /api/repos              -> list indexed repos on disk
  POST /api/index              -> clone (if URL) + build index
  POST /api/explain            -> "how does X work" question
  POST /api/bug                -> localize an error message
  POST /api/pr                 -> summarize a diff + blast radius
  POST /api/find-callers       -> structural call search (no LLM)
  GET  /api/health             -> liveness check

The web UI is in web/index.html and is served at GET /.
The server uses the same modules as the CLI (app.py, modes/*, retrieval/*).
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Make the project root importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
# Force CWD to the project root so all our relative paths (data/, .env) resolve
# correctly regardless of where uvicorn was launched from.
os.chdir(PROJECT_ROOT)

from app import (  # noqa: E402
    _resolve_repo_path,
    _slug_from_repo,
    _index_dir_for,
    _load_or_index,
)
from modes import explain_feature, bug_localization, pr_summary  # noqa: E402
from retrieval.call_graph import find_callers  # noqa: E402

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"

app = FastAPI(
    title="codebase-rag",
    description="Chat with a GitHub repo via AST-aware RAG.",
    version="0.1.0",
)

# In-memory job state. For a single-user demo this is enough; for multi-user
# you'd want a real job queue (Celery, RQ, etc.) and a database.
jobs: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class IndexRequest(BaseModel):
    repo: str = Field(..., description="GitHub URL or local path")
    rebuild: bool = Field(False, description="Wipe existing index and rebuild")


class IndexResponse(BaseModel):
    repo: str
    chunks: int
    index_dir: str
    elapsed_s: float
    cached: bool


class ExplainRequest(BaseModel):
    repo: str
    question: str
    k: int = Field(5, ge=1, le=20)


class BugRequest(BaseModel):
    repo: str
    error: str
    k: int = Field(5, ge=1, le=20)


class PrRequest(BaseModel):
    repo: str
    diff: str = Field(..., description="Unified diff text")


class FindCallersRequest(BaseModel):
    repo: str
    function: str


class ModeResponse(BaseModel):
    """Generic response for explain/bug/pr — both the answer and the
    retrieved context, so the UI can show 'what the model saw'."""
    answer: str
    sources: list[dict] = Field(default_factory=list,
        description="Retrieved chunks with file path, line range, and code")
    structural: list[dict] = Field(default_factory=list,
        description="Structural call-graph results used in the prompt")


class CallersResponse(BaseModel):
    function: str
    count: int
    callers: list[dict]


class RepoInfo(BaseModel):
    repo: str
    path: str
    index_dir: str
    chunks: int


class HealthResponse(BaseModel):
    ok: bool
    openrouter_key_set: bool
    repos_indexed: int


# ---------------------------------------------------------------------------
# Indexing (background, so the request doesn't time out on big repos)
# ---------------------------------------------------------------------------

def _do_index(repo: str, rebuild: bool) -> IndexResponse:
    """Synchronous indexer. Called from a thread via asyncio.to_thread."""
    t0 = time.time()
    cached = False
    index_dir = _index_dir_for(repo)

    if rebuild and Path(index_dir, "index.faiss").exists():
        import shutil
        shutil.rmtree(index_dir, ignore_errors=True)

    # If an index already exists, load it (fast). Otherwise build.
    if Path(index_dir, "index.faiss").exists() and not rebuild:
        from indexing.faiss_store import FaissStore
        store = FaissStore.load(index_dir)
        cached = True
        chunks = store.index.ntotal
    else:
        repo_path = _resolve_repo_path(repo)
        from ingestion.chunker import chunk_repo
        from indexing.embed import embed_texts
        from indexing.faiss_store import FaissStore

        chunks_list = chunk_repo(repo_path)
        if not chunks_list:
            raise RuntimeError("no chunks extracted — empty repo or unsupported files?")
        texts = [c.embedding_text for c in chunks_list]
        vectors = embed_texts(texts)
        store = FaissStore(dim=len(vectors[0]) if vectors else 384)
        store.add(chunks_list, vectors)
        store.save(index_dir)
        chunks = len(chunks_list)

    return IndexResponse(
        repo=repo,
        chunks=chunks,
        index_dir=index_dir,
        elapsed_s=round(time.time() - t0, 2),
        cached=cached,
    )


def _web_load_or_index(repo: str):
    """Web-server version of _load_or_index that accepts bare names too."""
    from indexing.faiss_store import FaissStore
    from ingestion.chunker import chunk_repo
    from indexing.embed import embed_texts

    index_dir = _index_dir_for(repo)
    repo_path = _resolve_any(repo)
    if Path(index_dir, "index.faiss").exists():
        return FaissStore.load(index_dir), repo_path
    print(f"  [web] no index at {index_dir}, building one now...")
    chunks = chunk_repo(repo_path)
    texts = [c.embedding_text for c in chunks]
    vectors = embed_texts(texts)
    store = FaissStore(dim=len(vectors[0]) if vectors else 384)
    store.add(chunks, vectors)
    store.save(index_dir)
    return store, repo_path


def _resolve_any(repo: str) -> str:
    """Resolve a repo identifier to a local path.

    Accepts: a URL, a local path, or a bare repo name that we have indexed
    (looks it up under data/<name>).
    """
    if repo.startswith(("http://", "https://", "git@", "ssh://")):
        return _resolve_repo_path(repo)
    p = Path(repo).expanduser()
    if p.exists():
        return str(p.resolve())
    # Try as an indexed repo under data/<name>
    candidate = Path("data") / repo
    if candidate.exists():
        return str(candidate.resolve())
    raise HTTPException(
        status_code=400,
        detail=f"repo {repo!r} not found locally; pass a full path, a URL, or an indexed repo name",
    )




@app.get("/api/health", response_model=HealthResponse)
def health():
    data = Path("data")
    n = 0
    if data.exists():
        n = len([d for d in data.iterdir()
                 if d.is_dir() and d.name.endswith("_index")
                 and (d / "index.faiss").exists()])
    return HealthResponse(
        ok=True,
        openrouter_key_set=bool(os.environ.get("OPENROUTER_API_KEY")),
        repos_indexed=n,
    )


@app.get("/api/repos", response_model=list[RepoInfo])
def list_repos():
    """List repos that have an index on disk.

    Convention: if there's both `data/<repo>` (cloned source) and
    `data/<repo>_index` (FAISS index), they're a pair. We list the index dirs.
    """
    out = []
    data = Path("data")
    if not data.exists():
        return out
    for d in sorted(data.iterdir()):
        if not d.is_dir() or not d.name.endswith("_index"):
            continue
        if not (d / "index.faiss").exists():
            continue
        # The repo name is the dir name minus the `_index` suffix.
        repo_name = d.name[:-len("_index")]
        try:
            from indexing.faiss_store import FaissStore
            store = FaissStore.load(str(d))
            out.append(RepoInfo(
                repo=repo_name,
                path=str(data / repo_name),
                index_dir=str(d),
                chunks=store.index.ntotal,
            ))
        except Exception:
            pass
    return out


@app.post("/api/index", response_model=IndexResponse)
async def api_index(req: IndexRequest):
    """Clone (if URL) and build the FAISS index. Runs in a thread so the
    request doesn't time out on large repos."""
    try:
        return await asyncio.to_thread(_do_index, req.repo, req.rebuild)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"index failed: {e}")


def _do_explain(req: ExplainRequest) -> ModeResponse:
    # _web_load_or_index handles bare names, URLs, and local paths uniformly.
    store, repo_path = _web_load_or_index(req.repo)
    from llm import chat_simple
    # Capture the LLM call's inputs by monkey-patching once.
    captured = {}

    def wrap(prompt, system_prompt="", **kw):
        captured["prompt"] = prompt
        captured["system"] = system_prompt
        return chat_simple(prompt, system_prompt=system_prompt, **kw)

    import modes.explain_feature as ef
    original = ef.chat_simple
    ef.chat_simple = wrap
    try:
        answer = ef.explain(store, repo_path, req.question, k=req.k)
    finally:
        ef.chat_simple = original

    # Re-run retrieval to get the source chunks (the explain function
    # already did this internally; we just want to display them).
    from retrieval.semantic_search import search, format_chunks_for_prompt
    results = search(store, req.question, k=req.k)
    sources = [
        {
            "file": c["file_path"],
            "qualified_name": c.get("qualified_name", ""),
            "start_line": c["start_line"],
            "end_line": c["end_line"],
            "code": c["code"][:2500],
        }
        for c, _ in results
    ]
    # Re-run the structural pass for display.
    from retrieval.call_graph import find_callers
    structural = []
    seen = set()
    for c in results:
        c_meta, _ = c
        name = c_meta.get("name")
        if not name or name in seen or c_meta.get("chunk_type") != "function":
            continue
        seen.add(name)
        for call in find_callers(repo_path, name)[:8]:
            structural.append({
                "function": name,
                "file": call["file"],
                "line": call["line"],
                "containing_function": call["containing_function"],
                "call_text": call["call_text"],
            })

    return ModeResponse(answer=answer, sources=sources, structural=structural)


@app.post("/api/explain", response_model=ModeResponse)
async def api_explain(req: ExplainRequest):
    try:
        return await asyncio.to_thread(_do_explain, req)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"explain failed: {e}")


def _do_bug(req: BugRequest) -> ModeResponse:
    store, repo_path = _web_load_or_index(req.repo)
    from llm import chat_simple
    from modes import bug_localization
    import modes.bug_localization as bm
    original = bm.chat_simple
    captured = {}

    def wrap(prompt, system_prompt="", **kw):
        captured["prompt"] = prompt
        captured["system"] = system_prompt
        return chat_simple(prompt, system_prompt=system_prompt, **kw)

    bm.chat_simple = wrap
    try:
        answer = bm.localize(store, repo_path, req.error, k=req.k)
    finally:
        bm.chat_simple = original

    heuristics = bug_localization._extract_heuristics(req.error)
    sources = []
    seen = set()
    from retrieval.call_graph import find_function_definition
    for ident in heuristics[:5]:
        for d in find_function_definition(repo_path, ident):
            key = (d["file"], d["line"])
            if key in seen:
                continue
            seen.add(key)
            sources.append({
                "file": d["file"],
                "qualified_name": d["qualified_name"],
                "start_line": d["line"] - 1,
                "end_line": d["line"] - 1,
                "code": d["code"][:1500],
            })
    return ModeResponse(answer=answer, sources=sources, structural=[])


@app.post("/api/bug", response_model=ModeResponse)
async def api_bug(req: BugRequest):
    try:
        return await asyncio.to_thread(_do_bug, req)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"bug failed: {e}")


def _do_pr(req: PrRequest) -> ModeResponse:
    store, repo_path = _web_load_or_index(req.repo)
    from llm import chat_simple
    from modes import pr_summary
    import modes.pr_summary as pm
    original = pm.chat_simple
    captured = {}

    def wrap(prompt, system_prompt="", **kw):
        captured["prompt"] = prompt
        captured["system"] = system_prompt
        return chat_simple(prompt, system_prompt=system_prompt, **kw)

    pm.chat_simple = wrap
    try:
        answer = pm.review_pr(store, repo_path, req.diff)
    finally:
        pm.chat_simple = original

    # Extract changed functions + callers for display
    import re
    changed = pr_summary._parse_diff_functions(req.diff)
    structural = []
    seen = set()
    from retrieval.call_graph import find_callers
    for ch in changed:
        fname = ch["function"]
        if fname in seen:
            continue
        seen.add(fname)
        for call in find_callers(repo_path, fname)[:8]:
            structural.append({
                "function": fname,
                "file": call["file"],
                "line": call["line"],
                "containing_function": call["containing_function"],
                "call_text": call["call_text"],
            })
    return ModeResponse(answer=answer, sources=[], structural=structural)


@app.post("/api/pr", response_model=ModeResponse)
async def api_pr(req: PrRequest):
    try:
        return await asyncio.to_thread(_do_pr, req)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"pr failed: {e}")


@app.post("/api/find-callers", response_model=CallersResponse)
async def api_find_callers(req: FindCallersRequest):
    def _run():
        repo_path = _resolve_any(req.repo)
        return find_callers(repo_path, req.function)
    try:
        callers = await asyncio.to_thread(_run)
        return CallersResponse(
            function=req.function,
            count=len(callers),
            callers=callers[:200],  # cap to 200 in the response
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"find-callers failed: {e}")


# ---------------------------------------------------------------------------
# Static UI
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def root():
    idx = WEB_DIR / "index.html"
    if not idx.exists():
        return HTMLResponse("<h1>UI not built</h1>", status_code=500)
    return HTMLResponse(idx.read_text())


# Serve the static dir (currently just for any future assets; the page itself
# is in index.html so we can keep it to a single file).
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
