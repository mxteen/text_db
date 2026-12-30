"""BM25 sparse retrieval over SQLite postings."""
from __future__ import annotations

import math
from collections import Counter
from typing import List, Sequence, Tuple

import numpy as np

from storage import connect_database


class BM25Index:
    """BM25 scorer that reads postings from SQLite on demand."""

    def __init__(self, db_path: str, k1: float = 1.5, b: float = 0.75):
        if k1 <= 0:
            raise ValueError("BM25 k1 must be positive")
        if not 0.0 <= b <= 1.0:
            raise ValueError("BM25 b must be between 0 and 1")

        self.db_path = str(db_path)
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_lengths = np.empty(0, dtype=np.float64)
        self.n_docs = 0
        self.avgdl = 0.0
        self.reload()

    def reload(self) -> None:
        """Load document lengths and corpus statistics from SQLite."""
        conn = connect_database(self.db_path)
        try:
            rows = conn.execute("SELECT token_count FROM chunks ORDER BY id").fetchall()
        finally:
            conn.close()

        self.doc_lengths = np.fromiter(
            (float(row["token_count"]) for row in rows),
            dtype=np.float64,
            count=len(rows),
        )
        self.n_docs = int(self.doc_lengths.size)
        self.avgdl = float(self.doc_lengths.mean()) if self.n_docs else 0.0

    def search(self, query_terms: Sequence[str], top_k: int = 50) -> List[Tuple[int, float]]:
        """Return up to top_k (chunk_id, BM25 score) pairs sorted by score."""
        if top_k <= 0 or self.n_docs == 0 or not query_terms:
            return []

        query_tf = Counter(term for term in query_terms if term)
        if not query_tf:
            return []

        scores = np.zeros(self.n_docs, dtype=np.float64)
        avgdl = self.avgdl if self.avgdl > 0 else 1.0

        conn = connect_database(self.db_path)
        try:
            for term, qtf in query_tf.items():
                row = conn.execute(
                    "SELECT df FROM bm25_terms WHERE term = ?", (term,)
                ).fetchone()
                if row is None:
                    continue

                df = int(row["df"])
                if df <= 0:
                    continue

                idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
                postings = conn.execute(
                    "SELECT chunk_id, tf FROM bm25_postings WHERE term = ?", (term,)
                ).fetchall()
                if not postings:
                    continue

                ids = np.fromiter(
                    (int(r["chunk_id"]) for r in postings), dtype=np.int64, count=len(postings)
                )
                tfs = np.fromiter(
                    (float(r["tf"]) for r in postings), dtype=np.float64, count=len(postings)
                )

                # Standard BM25 term saturation and length normalization.
                norm = 1.0 - self.b + self.b * (self.doc_lengths[ids] / avgdl)
                denom = tfs + self.k1 * norm
                scores[ids] += float(qtf) * idf * (tfs * (self.k1 + 1.0) / denom)
        finally:
            conn.close()

        k = min(int(top_k), self.n_docs)
        if k <= 0:
            return []

        if k < self.n_docs:
            candidates = np.argpartition(-scores, k - 1)[:k]
        else:
            candidates = np.arange(self.n_docs)

        ordered = sorted(
            (int(i) for i in candidates),
            key=lambda i: (-float(scores[i]), i),
        )
        return [(i, float(scores[i])) for i in ordered[:k] if scores[i] > 0.0]
