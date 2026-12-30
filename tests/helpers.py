"""Shared helpers for unit tests (no ML models required)."""
from __future__ import annotations

import zlib
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from config import pipeline_signature
from storage import Storage
from text_analysis import analyze

FAKE_MODEL_ID = "fake-embedder-v1"
FAKE_DIM = 32


def fake_embedding(text: str) -> List[float]:
    """Deterministic bag-of-lemmas embedding for dense search tests."""
    vector = np.zeros(FAKE_DIM, dtype=np.float32)
    for lemma in analyze(text):
        index = zlib.crc32(lemma.encode("utf-8")) % FAKE_DIM
        vector[index] += 1.0

    if not np.any(vector):
        vector[0] = 1.0

    vector /= np.linalg.norm(vector)
    return vector.tolist()


class FakeEmbedder:
    def __init__(self, model_id: str = FAKE_MODEL_ID, fail: bool = False):
        self.model_id = model_id
        self.fail = fail
        self.calls: List[str] = []
        self.batch_calls: List[List[str]] = []

    def generate_query_embedding(self, query: str) -> List[float]:
        self.calls.append(query)
        if self.fail:
            raise RuntimeError("embedding failure")
        return fake_embedding(query)

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        self.batch_calls.append(list(texts))
        return [fake_embedding(text) for text in texts]


class FakeReranker:
    def __init__(
        self,
        scorer: Callable[[Sequence[str]], Sequence[float]],
        fail: bool = False,
    ):
        self.scorer = scorer
        self.fail = fail
        self.calls: List[tuple] = []

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        self.calls.append((query, list(texts)))
        if self.fail:
            raise RuntimeError("reranker failure")
        return [float(value) for value in self.scorer(texts)]


def make_storage(
    tmp_path: Path,
    docs: Sequence[Dict],
    *,
    db_name: str = "search.sqlite3",
) -> Storage:
    """Create a populated Storage from document dictionaries."""
    storage = Storage(str(Path(tmp_path) / db_name))

    texts = [doc["text"] for doc in docs]
    embeddings = [
        doc["embedding"] if doc.get("embedding") is not None else fake_embedding(doc["text"])
        for doc in docs
    ]
    file_paths = [doc.get("file_path", f"doc{index}.md") for index, doc in enumerate(docs)]
    chunk_indices = [doc.get("chunk_index", 0) for doc in docs]

    file_hashes: Dict[str, str] = {}
    for index, path in enumerate(file_paths):
        file_hashes.setdefault(path, f"hash-{index}-{path}")

    storage.rebuild_database(
        texts,
        embeddings,
        file_paths,
        chunk_indices,
        file_hashes,
        pipeline_signature(),
        verbose=False,
    )
    return storage
