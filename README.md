# codebase-rag

Chat with a GitHub repository via AST-aware RAG.

## What this is

A RAG system for source code that:
- Chunks code by **functions and classes** (using tree-sitter AST parsing), not by character count
- Embeds each chunk with its docstring + file path metadata
- Retrieves relevant code semantically (FAISS + sentence-transformers)
- Answers "how does X work?" / "where is X called from?" with a real LLM
- Has two bonus modes: **bug localization** and **PR summary with blast-radius**

## Why AST chunking matters

Naive RAG chunks prose with `text.split()`. If you do that to code, you end up with:
- Half a function cut off mid-logic
- A docstring separated from the code it documents
- A class's methods spread across multiple chunks

Tree-sitter parses code into an Abstract Syntax Tree. We walk the tree and emit one chunk per function or class definition — so every chunk is a coherent unit of logic.

The other key trick: **vector similarity cannot reliably answer "who calls function X?"** That's a structural question, not a semantic one. We use a second pass with tree-sitter call-node traversal for that.

## Architecture

```
ingestion/
  clone.py          - git clone + walk source files
  chunker.py        - tree-sitter AST chunking (functions, classes, docstrings)
indexing/
  embed.py          - local sentence-transformers model
  faiss_store.py    - FAISS index + JSON metadata
retrieval/
  semantic_search.py    - embed query, top-k FAISS lookup
  call_graph.py         - structural AST search for "who calls X"
modes/
  explain_feature.py    - answer "how does X work" with cite-file-line
  bug_localization.py   - find where an error message originates
  pr_summary.py         - diff review + blast-radius
app.py              - CLI
llm.py              - OpenRouter client (fails fast without API key)
run.sh              - launcher (sets up venv, loads .env, dispatches)
```

## Setup

```bash
git clone <this-repo>
cd codebase-rag
cp .env.example .env
# edit .env and paste your OpenRouter key
./run.sh help
```

The first run will:
- Create a `.venv` and install dependencies
- Download the embedding model (~80MB) to your HF cache
- Not call OpenRouter until you actually run `explain`, `bug`, or `pr`

## Usage

### Index a repo (downloads + chunks + embeds)

```bash
./run.sh index https://github.com/psf/requests
```

This writes the FAISS index to `data/requests_index/`. Re-running is idempotent.

### Ask a question

```bash
./run.sh explain https://github.com/psf/requests "how does the Session object handle cookies?"
```

The model receives the top-5 most-similar code chunks (with file path + line numbers) AND a structural list of who calls each retrieved function. The answer cites file paths and line numbers.

### Localize a bug

```bash
./run.sh bug https://github.com/psf/requests \
  "AttributeError: 'NoneType' object has no attribute 'text' at requests/models.py:815"
```

Combines semantic search with heuristic identifier extraction (anything that looks like `'foo'` in the error message is looked up as a function name).

### Review a PR diff

```bash
./run.sh pr https://github.com/psf/requests path/to/file.diff
# or pipe via stdin:
git diff main..feature | ./run.sh pr https://github.com/psf/requests -
```

The model sees the diff + surrounding unchanged context (semantic search) + callers of every modified function (structural search). Output is a 4-part review: summary, per-function changes, blast radius, risks.

### Structural call search (no LLM)

```bash
./run.sh find-callers https://github.com/psf/requests send
```

Lists every call site of `send(...)` in the repo. Useful for understanding call graphs without spinning up an LLM.

## Supported languages

Python, JavaScript, TypeScript, TSX, Go, Rust, Java, Ruby, C, C++.

## Tests

`e2e_test.py` runs the full pipeline (ingest → chunk → embed → retrieve → mode) against a pre-built index, but mocks the OpenRouter call so it works **without an API key**. It verifies:

- Semantic search returns sensible top-k chunks for a real question
- Structural `find_callers` finds real call sites in the repo
- Bug-localization extracts identifiers from a synthetic traceback and looks up their definitions
- PR-summary parses a synthetic diff and produces a well-formed prompt with diff + structural call-graph context

```bash
# Pre-req: ./run.sh index https://github.com/psf/requests   (or any repo)
./.venv/bin/python e2e_test.py
```

## Tech stack

- **Tree-sitter** for AST parsing (`tree_sitter_language_pack`)
- **sentence-transformers** for local embeddings (`all-MiniLM-L6-v2`, 384-dim)
- **FAISS** for vector search (`IndexFlatL2`)
- **OpenRouter** for the LLM (works with any chat-completion model; default `openai/gpt-4o-mini`)
- **GitPython** for cloning

## How the chunking works (concretely)

For each file:
1. Parse the file with tree-sitter into an AST
2. Walk the tree, collecting `function_definition` and `class_definition` nodes
3. For each node, capture:
   - The full source text of the function/class
   - Its line range
   - The docstring (Python) or leading comment (other langs)
   - The parent class name (for methods)
4. Skip `node_modules`, `__pycache__`, `.git`, `build`, `dist`, etc.

The embedding text for each chunk is `docstring + "\n\n" + code` — the docstring first so the embedding model sees natural-language intent.

## Why I built it this way

Three things that made this project actually useful, beyond a textbook RAG:

1. **AST chunking is non-negotiable for code.** Character-chunk RAG on a repo is broken. If you do this, you must use tree-sitter or a comparable tool. This is the "code-aware" part of the brief.

2. **Vector search can't answer structural questions.** "Who calls `authenticate()`?" requires walking the AST for call nodes, not embedding similarity. We do a second pass with tree-sitter for this, which is what makes the explain answers trustworthy.

3. **Failure modes are different from prose RAG.** Code has imports, base classes, decorators, generators, async, etc. AST chunking sidesteps most of these by emitting whole coherent units, but the retrieved set still needs post-processing — the prompt format (`File: path :: name (lines a-b)\n```\ncode\n````) is what lets the LLM actually cite locations instead of paraphrasing.

## Tech stack

- **Tree-sitter** for AST parsing (`tree_sitter_language_pack`)
- **sentence-transformers** for local embeddings (`all-MiniLM-L6-v2`, 384-dim)
- **FAISS** for vector search (`IndexFlatL2`)
- **OpenRouter** for the LLM (works with any chat-completion model; default `openai/gpt-4o-mini`)
- **GitPython** for cloning

## License

MIT
# CodeBaseRAG
