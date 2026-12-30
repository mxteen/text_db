"""Persistent on-disk cache for query embeddings."""
from __future__ import annotations

import hashlib
import time
from typing import Optional, Sequence

import numpy as np

from storage import blob_to_vector, connect_database, initialize_database, vector_to_blob


def build_cache_key(model_id: str, normalized_query: str) -> str:
    """Build a stable cache key for a normalized query and embedding model."""
    digest = hashlib.sha256()
    digest.update(b"query-embedding-cache-v1\0")
    digest.update(str(model_id).encode("utf-8"))
    digest.update(b"\0")
    digest.update(normalized_query.encode("utf-8"))
    return digest.hexdigest()


class EmbeddingCache:
    """Disk-only LRU cache stored in SQLite.

    No entries are kept in memory between calls. This keeps cache state useful
    for applications that are launched on demand and exit after each session.
    """

    def __init__(self, db_path: str, max_entries: int = 512):
        self.db_path = str(db_path)
        self.max_entries = int(max_entries)
        if self.max_entries <= 0:
            raise ValueError("max_entries must be positive")
        initialize_database(self.db_path)

    def get(self, cache_key: str) -> Optional[np.ndarray]:
        """Return a cached vector and refresh its LRU timestamp."""
        conn = connect_database(self.db_path)
        try:
            with conn:
                row = conn.execute(
                    "SELECT vector, dim FROM query_embedding_cache WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
                if row is None:
                    return None

                blob = row["vector"]
                dim = int(row["dim"])
                if dim <= 0 or len(blob) != dim * 4:
                    conn.execute(
                        "DELETE FROM query_embedding_cache WHERE cache_key = ?",
                        (cache_key,),
                    )
                    return None

                conn.execute(
                    "UPDATE query_embedding_cache SET last_used = ? WHERE cache_key = ?",
                    (time.time_ns(), cache_key),
                )
                return blob_to_vector(blob)
        finally:
            conn.close()

    def put(self, cache_key: str, vector: Sequence[float]) -> None:
        """Insert or update a vector and evict least-recently-used entries."""
        blob, dim = vector_to_blob(vector)
        now = time.time_ns()

        conn = connect_database(self.db_path)
        try:
            with conn:
                conn.execute(
                    "INSERT INTO query_embedding_cache "
                    "(cache_key, vector, dim, created_at, last_used) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(cache_key) DO UPDATE SET "
                    "vector = excluded.vector, dim = excluded.dim, "
                    "created_at = excluded.created_at, last_used = excluded.last_used",
                    (cache_key, blob, dim, now, now),
                )

                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM query_embedding_cache"
                ).fetchone()
                overflow = int(row["n"]) - self.max_entries
                if overflow > 0:
                    conn.execute(
                        "DELETE FROM query_embedding_cache WHERE cache_key IN ("
                        "SELECT cache_key FROM query_embedding_cache "
                        "ORDER BY last_used ASC, created_at ASC, cache_key ASC LIMIT ?"
                        ")",
                        (overflow,),
                    )
        finally:
            conn.close()
