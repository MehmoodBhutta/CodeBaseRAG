"""FAISS-backed vector store with metadata.

We keep two things on disk:
  - index.faiss: the FAISS IndexFlatL2 with the embeddings
  - metadata.json: a parallel list of CodeChunk dicts, index N -> chunk N

Keeping metadata in JSON (not inside FAISS) is fine for our scale (thousands
of chunks, not millions) and means we never need a real database to look up
"which file does chunk #42 belong to?".
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from ingestion.chunker import CodeChunk


class FaissStore:
    """A simple in-memory + on-disk FAISS index with metadata."""

    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatL2(dim)
        self.metadata: list[dict] = []

    def add(self, chunks: list[CodeChunk], vectors: list[list[float]]) -> None:
        """Add chunks and their vectors. Lengths must match."""
        if len(chunks) != len(vectors):
            raise ValueError(f"chunks/vectors length mismatch: {len(chunks)} vs {len(vectors)}")
        if not chunks:
            return
        arr = np.array(vectors, dtype=np.float32)
        self.index.add(arr)
        for c in chunks:
            self.metadata.append(c.to_dict())

    def search(self, query_vec: list[float], k: int = 5) -> list[tuple[dict, float]]:
        """Return [(chunk_dict, distance), ...] for the k nearest neighbors."""
        if self.index.ntotal == 0:
            return []
        q = np.array([query_vec], dtype=np.float32)
        distances, indices = self.index.search(q, min(k, self.index.ntotal))
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            results.append((self.metadata[idx], float(dist)))
        return results

    def save(self, directory: str) -> None:
        """Persist index + metadata to disk."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "index.faiss"))
        (d / "metadata.json").write_text(json.dumps(self.metadata, indent=2))
        # Save a small manifest so we know the model name + dim on reload.
        manifest = {"dim": self.dim, "count": self.index.ntotal}
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"  [store] saved {self.index.ntotal} chunks to {d}")

    @classmethod
    def load(cls, directory: str) -> "FaissStore":
        """Load a previously-saved store from disk."""
        d = Path(directory)
        if not (d / "index.faiss").exists():
            raise FileNotFoundError(f"no index.faiss in {d}")
        index = faiss.read_index(str(d / "index.faiss"))
        meta = json.loads((d / "metadata.json").read_text())
        store = cls(dim=index.d)
        store.index = index
        store.metadata = meta
        print(f"  [store] loaded {index.ntotal} chunks from {d}")
        return store
