"""Ad-hoc verification of the codebase-rag pipeline. Prints a summary and
raises on any failure. This is NOT a unit test suite — it's a single end-to-end
smoke run that exercises the changed behavior.
"""
import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

os.environ.pop("OPENROUTER_API_KEY", None)
sys.path.insert(0, "/Users/mac/Desktop/codebase-rag")

from indexing.faiss_store import FaissStore
from ingestion.chunker import chunk_file
from modes import explain_feature, bug_localization, pr_summary
from retrieval import call_graph, semantic_search

REPO = "/Users/mac/Desktop/codebase-rag/data/requests"
INDEX = "/Users/mac/Desktop/codebase-rag/data/requests_index"

results = {}

# 1. Non-ASCII file: em-dash is 3 bytes / 1 char. byte-offset slicing must work.
test_path = Path("/tmp/verify_nonascii.py")
test_path.write_text('"""em \u2014 dash test."""\n\ndef hello():\n    """Says hi \u2014 with em-dash."""\n    return "hi"\n')
chunks = chunk_file(test_path)
results["1_nonascii_chunks"] = len(chunks)
results["1_nonascii_name"] = chunks[0].name if chunks else None
results["1_nonascii_doc"] = chunks[0].docstring if chunks else None
assert len(chunks) == 1 and chunks[0].name == "hello", f"byte-offset slicing broken: {chunks}"
assert "Says hi" in chunks[0].docstring, f"docstring extraction broken on non-ASCII: {chunks[0].docstring!r}"
test_path.unlink()

# 2. Index loads
store = FaissStore.load(INDEX)
results["2_index_ntotal"] = store.index.ntotal
assert store.index.ntotal == 807

# 3. Semantic search: real query -> real top-5
r = semantic_search.search(store, "how does Session handle cookies", k=3)
top = r[0][0]
results["3_top_path"] = top["file_path"]
results["3_top_qname"] = top["qualified_name"]
results["3_top_dist"] = round(r[0][1], 3)
assert "cookie" in top["file_path"].lower() or "cookie" in top["qualified_name"].lower() or "session" in top["qualified_name"].lower(), f"top hit unexpected: {top}"

# 4. Structural find_callers on the real requests lib
callers = call_graph.find_callers(REPO, "send")
results["4_callers_of_send"] = len(callers)
results["4_first_caller"] = f"{Path(callers[0]['file']).name}:{callers[0]['line']}"
assert len(callers) >= 30, f"expected 30+ callers, got {len(callers)}"

# 5. Bug mode: extract identifiers, lookup definition, build prompt
captured = []
def fake_chat(*a, **kw):
    captured.append((a, kw))
    return "[mock]"

err = "AttributeError: 'Session' object has no attribute 'merge_environment_settings' at sessions.py:831"
with patch.object(bug_localization, "chat_simple", side_effect=fake_chat):
    bug_localization.localize(store, REPO, err, k=3)
prompt = captured[0][0][0]
results["5_bug_prompt_len"] = len(prompt)
results["5_bug_prompt_has_err"] = "AttributeError" in prompt
results["5_bug_prompt_has_target"] = "merge_environment_settings" in prompt
assert "AttributeError" in prompt
assert "merge_environment_settings" in prompt
assert "def merge_environment_settings" in prompt, "definition not injected into prompt"

# 6. Explain mode: prompt has File: blocks and code fences
captured.clear()
with patch.object(explain_feature, "chat_simple", side_effect=fake_chat):
    explain_feature.explain(store, REPO, "How does authentication work", k=3)
prompt = captured[0][0][0]
results["6_explain_file_blocks"] = prompt.count("File:")
results["6_explain_has_fence"] = "```" in prompt
assert prompt.count("File:") >= 3
assert "```" in prompt

# 7. PR mode: diff + callers in prompt
captured.clear()
diff = "@@ -1,1 +1,2 @@ def send(self, request, **kwargs):\n+    # new thing\n     return self.send(request, **kwargs)\n"
with patch.object(pr_summary, "chat_simple", side_effect=fake_chat):
    pr_summary.review_pr(store, REPO, diff)
prompt = captured[0][0][0]
results["7_pr_prompt_len"] = len(prompt)
results["7_pr_has_diff"] = "def send" in prompt
results["7_pr_has_callers"] = "Callers" in prompt
assert "def send" in prompt
assert "Callers" in prompt

# 8. No real API keys in any source file
root = Path("/Users/mac/Desktop/codebase-rag")
key_hits = []
for p in root.rglob("*"):
    if not p.is_file() or p.suffix not in {".py", ".sh", ".md", ".txt", ".example", ".yml", ".yaml", ".json"}:
        continue
    if any(part in p.parts for part in {".venv", "data", "__pycache__", ".git"}):
        continue
    try:
        txt = p.read_text(errors="replace")
    except Exception:
        continue
    for m in re.finditer(r"sk-or-[A-Za-z0-9_-]{20,}", txt):
        key_hits.append(f"{p.relative_to(root)}: {m.group()[:25]}")
results["8_real_key_hits"] = key_hits
assert not key_hits, f"FOUND REAL KEYS: {key_hits}"

print(json.dumps(results, indent=2))
print("\nALL CHECKS PASSED")
