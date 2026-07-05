#!/usr/bin/env bash
# Launcher for codebase-rag.
#
# - Creates a venv on first run and installs requirements.
# - Loads .env (if present) so OPENROUTER_API_KEY is set.
# - Fails fast with a clear message if the key is missing for a command
#   that needs it.
#
# Usage:
#   ./run.sh index https://github.com/psf/requests
#   ./run.sh explain https://github.com/psf/requests "how does auth work?"
#   ./run.sh bug https://github.com/psf/requests "TypeError: ..."
#   ./run.sh pr https://github.com/psf/requests path/to/file.diff
#   ./run.sh find-callers https://github.com/psf/requests some_function_name
#
set -euo pipefail

cd "$(dirname "$0")"

VENV=".venv"
PY="$VENV/bin/python"

# 1) Set up venv on first run.
if [ ! -x "$PY" ]; then
  echo "[run.sh] creating venv at $VENV"
  /usr/local/bin/python3 -m venv "$VENV"
  "$PY" -m pip install --upgrade pip >/dev/null
  "$PY" -m pip install -r requirements.txt
fi

# 2) Load .env if present (so OPENROUTER_API_KEY and LLM_MODEL get picked up).
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

# 3) Dispatch.
CMD="${1:-help}"
shift || true

case "$CMD" in
  index|explain|bug|pr|find-callers)
    exec "$PY" app.py "$CMD" "$@"
    ;;
  web)
    exec "$PY" -m uvicorn web.server:app --host "${WEB_HOST:-127.0.0.1}" --port "${WEB_PORT:-8000}" "$@"
    ;;
  help|--help|-h|"")
    cat <<EOF
codebase-rag — chat with a GitHub repo via AST-aware RAG.

Commands:
  index <repo_url_or_path>
  explain <repo_url_or_path> <question>     [-k N, default 5]
  bug <repo_url_or_path> <error_message>    [-k N, default 5]
  pr <repo_url_or_path> <diff_file_or_->
  find-callers <repo_url_or_path> <function>
  web                                       [WEB_HOST, WEB_PORT env vars]

Environment:
  OPENROUTER_API_KEY   required for explain/bug/pr
  LLM_MODEL            default: openai/gpt-4o-mini
  EMBEDDING_MODEL      default: sentence-transformers/all-MiniLM-L6-v2
EOF
    ;;
  *)
    echo "unknown command: $CMD" >&2
    echo "run './run.sh help' for usage" >&2
    exit 2
    ;;
esac
