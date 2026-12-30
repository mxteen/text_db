"""SQLite storage for chunks, dense vectors and BM25 statistics."""
from __future__ import annotations

import json
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from text_analysis import analyze

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    file_path TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS dense_vectors (
    chunk_id INTEGER PRIMARY KEY,
    vector BLOB NOT NULL,
    dim INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS bm25_postings (
    term TEXT NOT NULL,
    chunk_id INTEGER NOT NULL,
    tf INTEGER NOT NULL,
    PRIMARY KEY (term, chunk_id)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_bm25_postings_chunk
    ON bm25_postings(chunk_id);

CREATE TABLE IF NOT EXISTS bm25_terms (
    term TEXT PRIMARY KEY,
    df INTEGER NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS query_embedding_cache (
    cache_key TEXT PRIMARY KEY,
    vector BLOB NOT NULL,
    dim INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    last_used INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_query_cache_last_used
    ON query_embedding_cache(last_used);
"""


@dataclass(frozen=True)
class ChunkRecord:
    id: int
    file_path: str
    chunk_index: int
    text: str
    token_count: int


def connect_database(db_path: str) -> sqlite3.Connection:
    """Open a SQLite connection with settings suitable for this application."""
    path = str(db_path)
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def initialize_database(db_path: str) -> None:
    """Create all tables and indexes if they do not exist."""
    conn = connect_database(db_path)
    try:
        if str(db_path) != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


def vector_to_blob(vector: Sequence[float]) -> Tuple[bytes, int]:
    """Validate and serialize a vector as little-endian float32."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Embedding vector must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vector contains non-finite values")
    norm = float(np.linalg.norm(arr))
    if norm <= 0:
        raise ValueError("Embedding vector must have non-zero norm")
    arr = (arr / norm).astype(np.float32, copy=False)
    return arr.astype("<f4", copy=False).tobytes(), int(arr.size)


def blob_to_vector(blob: bytes) -> np.ndarray:
    """Deserialize a float32 vector from its SQLite BLOB representation."""
    return np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)


class Storage:
    """Single-file SQLite storage for the search database."""

    def __init__(self, db_path: str = "db/search.sqlite3"):
        self.db_path = str(db_path)
        initialize_database(self.db_path)

    def _connect(self) -> sqlite3.Connection:
        return connect_database(self.db_path)

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else default
        finally:
            conn.close()

    def is_initialized(self) -> bool:
        return self.get_meta("initialized") == "1"

    def get_file_hashes(self) -> Dict[str, str]:
        raw = self.get_meta("file_hashes")
        if not raw:
            return {}
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return value if isinstance(value, dict) else {}

    def get_pipeline_signature(self) -> Optional[dict]:
        raw = self.get_meta("pipeline_signature")
        if not raw:
            return None
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None

    def needs_rebuild(self, file_hashes: Mapping[str, str], pipeline_signature: Mapping) -> bool:
        """Return True if files or pipeline parameters differ from the stored index."""
        if not self.is_initialized():
            return True
        if self.get_pipeline_signature() != dict(pipeline_signature):
            return True
        if self.get_file_hashes() != dict(file_hashes):
            return True
        return False

    def count_chunks(self) -> int:
        conn = self._connect()
        try:
            row = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
            return int(row["n"])
        finally:
            conn.close()

    def rebuild_database(
        self,
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        file_paths: Sequence[str],
        chunk_indices: Sequence[int],
        file_hashes: Mapping[str, str],
        pipeline_signature: Mapping,
        *,
        verbose: bool = True,
    ) -> None:
        """Atomically replace chunks, dense vectors and BM25 postings.

        The query embedding cache is intentionally preserved because it depends
        only on the query, the embedding model and the normalized query text.
        """
        lengths = (len(texts), len(embeddings), len(file_paths), len(chunk_indices))
        if len(set(lengths)) != 1:
            raise ValueError(
                "texts, embeddings, file_paths and chunk_indices must have the same length"
            )

        n = len(texts)
        updated_at = str(int(time.time()))

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM bm25_postings")
            conn.execute("DELETE FROM bm25_terms")
            conn.execute("DELETE FROM dense_vectors")
            conn.execute("DELETE FROM chunks")

            total_tokens = 0
            term_df: Dict[str, int] = {}

            chunk_buffer: List[tuple] = []
            vector_buffer: List[tuple] = []
            posting_buffer: List[tuple] = []

            def flush() -> None:
                if chunk_buffer:
                    conn.executemany(
                        "INSERT INTO chunks (id, file_path, chunk_index, text, token_count) "
                        "VALUES (?, ?, ?, ?, ?)",
                        chunk_buffer,
                    )
                    conn.executemany(
                        "INSERT INTO dense_vectors (chunk_id, vector, dim) VALUES (?, ?, ?)",
                        vector_buffer,
                    )
                    conn.executemany(
                        "INSERT INTO bm25_postings (term, chunk_id, tf) VALUES (?, ?, ?)",
                        posting_buffer,
                    )
                    chunk_buffer.clear()
                    vector_buffer.clear()
                    posting_buffer.clear()

            for idx in range(n):
                text = str(texts[idx])
                terms = analyze(text)
                doc_len = len(terms)
                total_tokens += doc_len

                tf_map = Counter(terms)
                for term, tf in tf_map.items():
                    term_df[term] = term_df.get(term, 0) + 1
                    posting_buffer.append((term, idx, int(tf)))

                blob, dim = vector_to_blob(embeddings[idx])
                chunk_buffer.append(
                    (idx, str(file_paths[idx]), int(chunk_indices[idx]), text, doc_len)
                )
                vector_buffer.append((idx, blob, dim))

                # Flush by posting count first: one chunk may have many unique terms.
                if len(posting_buffer) >= 20000:
                    conn.executemany(
                        "INSERT INTO bm25_postings (term, chunk_id, tf) VALUES (?, ?, ?)",
                        posting_buffer,
                    )
                    posting_buffer.clear()

                if len(chunk_buffer) >= 1000:
                    conn.executemany(
                        "INSERT INTO chunks (id, file_path, chunk_index, text, token_count) "
                        "VALUES (?, ?, ?, ?, ?)",
                        chunk_buffer,
                    )
                    conn.executemany(
                        "INSERT INTO dense_vectors (chunk_id, vector, dim) VALUES (?, ?, ?)",
                        vector_buffer,
                    )
                    chunk_buffer.clear()
                    vector_buffer.clear()

                if verbose and idx > 0 and idx % 1000 == 0:
                    print(f"  Indexed {idx}/{n} chunks...")

            flush()
            if posting_buffer:
                conn.executemany(
                    "INSERT INTO bm25_postings (term, chunk_id, tf) VALUES (?, ?, ?)",
                    posting_buffer,
                )
                posting_buffer.clear()

            if term_df:
                conn.executemany(
                    "INSERT INTO bm25_terms (term, df) VALUES (?, ?)",
                    term_df.items(),
                )

            avgdl = (total_tokens / n) if n else 0.0
            metadata = {
                "initialized": "1",
                "schema_version": str(pipeline_signature.get("schema_version", "")),
                "pipeline_signature": json.dumps(
                    dict(pipeline_signature), sort_keys=True, ensure_ascii=False
                ),
                "file_hashes": json.dumps(
                    dict(file_hashes), sort_keys=True, ensure_ascii=False
                ),
                "chunk_count": str(n),
                "avgdl": format(avgdl, ".12g"),
                "updated_at": updated_at,
            }
            conn.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                metadata.items(),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

        if verbose:
            print(f"Database rebuilt: {n} chunks, {total_tokens} tokens")

    def get_chunks(self, ids: Iterable[int]) -> Dict[int, ChunkRecord]:
        """Fetch chunk records by id."""
        id_list = [int(i) for i in ids]
        if not id_list:
            return {}

        placeholders = ",".join("?" for _ in id_list)
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT id, file_path, chunk_index, text, token_count "
                f"FROM chunks WHERE id IN ({placeholders})",
                id_list,
            ).fetchall()
        finally:
            conn.close()

        return {
            int(row["id"]): ChunkRecord(
                id=int(row["id"]),
                file_path=row["file_path"],
                chunk_index=int(row["chunk_index"]),
                text=row["text"],
                token_count=int(row["token_count"]),
            )
            for row in rows
        }

    def load_dense_index(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load all normalized vectors as (ids, matrix) for in-process search."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT chunk_id, vector, dim FROM dense_vectors ORDER BY chunk_id"
            ).fetchall()
        finally:
            conn.close()

        if not rows:
            return np.empty(0, dtype=np.int64), np.empty((0, 0), dtype=np.float32)

        dim = int(rows[0]["dim"])
        blobs = []
        ids = np.empty(len(rows), dtype=np.int64)
        for i, row in enumerate(rows):
            row_dim = int(row["dim"])
            if row_dim != dim:
                raise ValueError("Inconsistent embedding dimensions in database")
            ids[i] = int(row["chunk_id"])
            blobs.append(row["vector"])

        raw = b"".join(blobs)
        matrix = np.frombuffer(raw, dtype="<f4").reshape(len(rows), dim)
        matrix = matrix.astype(np.float32, copy=True)
        return ids, matrix
