"""Clone a GitHub repo to a local directory.

Usage:
    from ingestion.clone import clone_repo
    clone_repo("https://github.com/psf/requests", "/tmp/requests")
"""
from pathlib import Path
from git import Repo


# Directories we always skip — not source code, just noise.
SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env",
    "dist", "build", ".eggs", ".pytest_cache", ".mypy_cache", ".tox",
    "target", "vendor", "third_party", ".next", ".nuxt", "coverage",
}

# File extensions we care about for chunking.
SUPPORTED_EXTS = {
    ".py", ".pyi",
    ".js", ".jsx", ".mjs", ".cjs",
    ".ts", ".tsx",
    ".go",
    ".rs",
    ".java",
    ".rb",
    ".cpp", ".cc", ".cxx", ".hpp", ".hh", ".h",
    ".c", ".h",
}


def clone_repo(url: str, target: str) -> str:
    """Clone a git repo. If target already exists, reuse it (idempotent).

    Returns the absolute path to the cloned repo.
    """
    target_path = Path(target).expanduser().resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.exists() and (target_path / ".git").exists():
        print(f"  [clone] reusing existing repo at {target_path}")
        return str(target_path)

    print(f"  [clone] cloning {url} -> {target_path}")
    Repo.clone_from(url, str(target_path), depth=1)
    return str(target_path)


def iter_source_files(repo_path: str):
    """Yield source file paths under repo_path, filtering out junk.

    Yields absolute Path objects for files with supported extensions
    that are not inside any SKIP_DIRS directory.
    """
    root = Path(repo_path)
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXTS:
            continue
        # Check that no parent directory is in SKIP_DIRS.
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        yield path


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("usage: python -m ingestion.clone <github_url> <target_dir>")
        sys.exit(1)
    print(clone_repo(sys.argv[1], sys.argv[2]))
