"""Hybrid search pipeline: dense + BM25, RRF, dedup, reranking, confidence."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from bm25 import BM25Index
from config import (
    BM25_B,
    BM25_K1,
    CONFIDENCE_HIGH,
    CONFIDENCE_MEDIUM,
    DEDUP_SIMILARITY,
    DENSE_TOP_K,
    EMBEDDING_CACHE_MAX_ENTRIES,
    FUSION_TOP_K,
    N_TEXTS,
    RERANK_TOP_K,
    RRF_K,
    SPARSE_TOP_K,
)
from embedding_cache import EmbeddingCache, build_cache_key
from reranker import CrossEncoderReranker
from storage import Storage
from text_analysis import analyze, dedup_key, normalize_query


@dataclass
class FusedCandidate:
    id: int
    rrf_score: float = 0.0
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None


@dataclass
class SearchResult:
    id: int
    text: str
    file_path: str
    chunk_index: int
    score: float
    score_type: str = "rrf"
    rrf_score: float = 0.0
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    rerank_score: Optional[float] = None


@dataclass
class SearchResponse:
    query: str
    normalized_query: str
    results: List[SearchResult]
    confidence_gap: Optional[float]
    confidence_gap_abs: Optional[float]
    confidence_level: str
    score_type: str
    reranker_used: bool
    embedding_cache_hit: bool


def _ranking_sort_key(candidate: FusedCandidate):
    dense = candidate.dense_score if candidate.dense_score is not None else float("-inf")
    sparse = candidate.sparse_score if candidate.sparse_score is not None else float("-inf")
    return (-candidate.rrf_score, -dense, -sparse, candidate.id)


def rrf_fuse(
    dense_ranking: Sequence[Tuple[int, float]],
    sparse_ranking: Sequence[Tuple[int, float]],
    k: int = RRF_K,
    limit: Optional[int] = None,
) -> List[FusedCandidate]:
    """Combine dense and sparse result rankings using Reciprocal Rank Fusion."""
    if k <= 0:
        raise ValueError("RRF k must be positive")

    fused: Dict[int, FusedCandidate] = {}

    for rank, (doc_id, score) in enumerate(dense_ranking, 1):
        doc_id = int(doc_id)
        candidate = fused.setdefault(doc_id, FusedCandidate(id=doc_id))
        if candidate.dense_rank is not None:
            continue
        candidate.dense_rank = rank
        candidate.dense_score = float(score)
        candidate.rrf_score += 1.0 / (k + rank)

    for rank, (doc_id, score) in enumerate(sparse_ranking, 1):
        doc_id = int(doc_id)
        candidate = fused.setdefault(doc_id, FusedCandidate(id=doc_id))
        if candidate.sparse_rank is not None:
            continue
        candidate.sparse_rank = rank
        candidate.sparse_score = float(score)
        candidate.rrf_score += 1.0 / (k + rank)

    ordered = sorted(fused.values(), key=_ranking_sort_key)
    if limit is not None:
        return ordered[:max(0, int(limit))]
    return ordered


def _jaccard(left: set, right: set) -> float:
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def deduplicate_candidates(
    candidates: Sequence[SearchResult],
    similarity_threshold: float = DEDUP_SIMILARITY,
) -> List[SearchResult]:
    """Remove exact and near-duplicate texts, keeping the highest-ranked one."""
    kept: List[SearchResult] = []
    seen_keys: set[str] = set()
    kept_token_sets: List[set] = []

    for candidate in candidates:
        text_key = dedup_key(candidate.text)
        if text_key in seen_keys:
            continue

        tokens = set(analyze(candidate.text))
        if any(_jaccard(tokens, previous) >= similarity_threshold for previous in kept_token_sets):
            continue

        seen_keys.add(text_key)
        kept_token_sets.append(tokens)
        kept.append(candidate)

    return kept


def compute_confidence(
    ordered_scores: Sequence[float],
    high_threshold: float = CONFIDENCE_HIGH,
    medium_threshold: float = CONFIDENCE_MEDIUM,
) -> Tuple[Optional[float], Optional[float], str]:
    """Compute relative gap, absolute gap and confidence label for top two scores."""
    if len(ordered_scores) < 2:
        return None, None, "N/A"

    first = float(ordered_scores[0])
    second = float(ordered_scores[1])
    abs_gap = max(0.0, first - second)
    rel_gap = abs_gap / first if first > 0 else 0.0

    if rel_gap >= high_threshold:
        level = "HIGH"
    elif rel_gap >= medium_threshold:
        level = "MEDIUM"
    else:
        level = "LOW"

    return rel_gap, abs_gap, level


def _top_k(scores: np.ndarray, ids: np.ndarray, k: int) -> List[Tuple[int, float]]:
    n = len(ids)
    if n == 0 or k <= 0:
        return []

    k = min(int(k), n)
    if k < n:
        candidate_positions = np.argpartition(-scores, k - 1)[:k]
    else:
        candidate_positions = np.arange(n)

    ordered = sorted(
        (int(pos) for pos in candidate_positions),
        key=lambda pos: (-float(scores[pos]), int(ids[pos])),
    )
    return [(int(ids[pos]), float(scores[pos])) for pos in ordered[:k]]


class SearchEngine:
    """Orchestrates the full hybrid search pipeline."""

    def __init__(
        self,
        storage: Storage,
        embedder,
        *,
        reranker: Optional[CrossEncoderReranker] = None,
        cache: Optional[EmbeddingCache] = None,
        dense_top_k: int = DENSE_TOP_K,
        sparse_top_k: int = SPARSE_TOP_K,
        fusion_top_k: int = FUSION_TOP_K,
        rrf_k: int = RRF_K,
        bm25_k1: float = BM25_K1,
        bm25_b: float = BM25_B,
        rerank_top_k: int = RERANK_TOP_K,
        dedup_similarity: float = DEDUP_SIMILARITY,
        confidence_high: float = CONFIDENCE_HIGH,
        confidence_medium: float = CONFIDENCE_MEDIUM,
        cache_max_entries: int = EMBEDDING_CACHE_MAX_ENTRIES,
    ):
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")

        self.storage = storage
        self.embedder = embedder
        self.reranker = reranker
        self.cache = cache if cache is not None else EmbeddingCache(
            storage.db_path, max_entries=cache_max_entries
        )

        self.dense_top_k = int(dense_top_k)
        self.sparse_top_k = int(sparse_top_k)
        self.fusion_top_k = int(fusion_top_k)
        self.rrf_k = int(rrf_k)
        self.rerank_top_k = int(rerank_top_k)
        self.dedup_similarity = float(dedup_similarity)
        self.confidence_high = float(confidence_high)
        self.confidence_medium = float(confidence_medium)

        self.bm25 = BM25Index(storage.db_path, k1=bm25_k1, b=bm25_b)
        self._dense_ids, self._dense_matrix = storage.load_dense_index()
        self._chunk_count = storage.count_chunks()

    def _empty_response(
        self, query: str, normalized: str, *, cache_hit: bool = False
    ) -> SearchResponse:
        return SearchResponse(
            query=query,
            normalized_query=normalized,
            results=[],
            confidence_gap=None,
            confidence_gap_abs=None,
            confidence_level="N/A",
            score_type="rrf",
            reranker_used=False,
            embedding_cache_hit=cache_hit,
        )

    def _model_id(self) -> str:
        return str(getattr(self.embedder, "model_id", self.embedder.__class__.__name__))

    @staticmethod
    def _normalize_vector(vector: Sequence[float]) -> np.ndarray:
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            raise ValueError("Embedding vector is empty")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Embedding vector contains non-finite values")
        norm = float(np.linalg.norm(arr))
        if norm <= 0:
            raise ValueError("Embedding vector has zero norm")
        return (arr / norm).astype(np.float32, copy=False)

    def _query_embedding(self, normalized_query: str) -> Tuple[np.ndarray, bool]:
        cache_key = build_cache_key(self._model_id(), normalized_query)

        if self.cache is not None:
            try:
                cached = self.cache.get(cache_key)
            except Exception as exc:
                print(f"Warning: embedding cache read failed ({exc}); computing embedding.")
                cached = None

            if cached is not None:
                return self._normalize_vector(cached), True

        vector = self.embedder.generate_query_embedding(normalized_query)
        vector = self._normalize_vector(vector)

        if self.cache is not None:
            try:
                self.cache.put(cache_key, vector)
            except Exception as exc:
                print(f"Warning: embedding cache write failed ({exc}).")

        return vector, False

    def _dense_search(self, query_vector: Optional[np.ndarray], top_k: int) -> List[Tuple[int, float]]:
        if query_vector is None or len(self._dense_ids) == 0 or top_k <= 0:
            return []
        if self._dense_matrix.shape[1] != query_vector.shape[0]:
            raise ValueError(
                f"Query embedding dimension {query_vector.shape[0]} does not match "
                f"stored vectors dimension {self._dense_matrix.shape[1]}"
            )
        scores = self._dense_matrix @ np.asarray(query_vector, dtype=np.float32)
        return _top_k(scores, self._dense_ids, top_k)

    def _sparse_search(self, query_terms: Sequence[str], top_k: int) -> List[Tuple[int, float]]:
        return self.bm25.search(query_terms, top_k=top_k)

    def _rerank_candidates(
        self, query: str, candidates: Sequence[SearchResult]
    ) -> Optional[List[SearchResult]]:
        if self.reranker is None or not candidates:
            return None

        try:
            raw_scores = self.reranker.score(query, [candidate.text for candidate in candidates])
            scores = [float(score) for score in raw_scores]
        except Exception as exc:
            print(f"Warning: reranker failed ({exc}); falling back to RRF ranking.")
            self.reranker = None
            return None

        if len(scores) != len(candidates) or not all(math.isfinite(score) for score in scores):
            print("Warning: reranker returned invalid scores; falling back to RRF ranking.")
            self.reranker = None
            return None

        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = score
            candidate.score = score
            candidate.score_type = "rerank"

        order = sorted(range(len(candidates)), key=lambda i: (-candidates[i].rerank_score, i))
        return [candidates[i] for i in order]

    def search(self, query: str, limit: Optional[int] = None) -> SearchResponse:
        """Run the full search pipeline for a query."""
        effective_limit = N_TEXTS if limit is None else int(limit)
        normalized = normalize_query(query)

        if effective_limit <= 0 or not normalized or self._chunk_count == 0:
            return self._empty_response(query, normalized)

        query_terms = analyze(normalized)

        query_vector: Optional[np.ndarray] = None
        cache_hit = False
        try:
            query_vector, cache_hit = self._query_embedding(normalized)
        except Exception as exc:
            print(f"Warning: query embedding failed ({exc}); continuing with sparse search only.")

        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="hybrid-search") as executor:
            dense_future = (
                executor.submit(self._dense_search, query_vector, self.dense_top_k)
                if query_vector is not None
                else None
            )
            sparse_future = executor.submit(self._sparse_search, query_terms, self.sparse_top_k)

            dense_results: List[Tuple[int, float]] = []
            if dense_future is not None:
                try:
                    dense_results = dense_future.result()
                except Exception as exc:
                    print(f"Warning: dense search failed ({exc}); using sparse results only.")

            sparse_results: List[Tuple[int, float]] = []
            try:
                sparse_results = sparse_future.result()
            except Exception as exc:
                print(f"Warning: sparse search failed ({exc}); using dense results only.")

        fused = rrf_fuse(
            dense_results,
            sparse_results,
            k=self.rrf_k,
            limit=self.fusion_top_k,
        )
        if not fused:
            return self._empty_response(query, normalized, cache_hit=cache_hit)

        chunks = self.storage.get_chunks(candidate.id for candidate in fused)
        candidates: List[SearchResult] = []
        for hit in fused:
            chunk = chunks.get(hit.id)
            if chunk is None:
                continue
            candidates.append(
                SearchResult(
                    id=chunk.id,
                    text=chunk.text,
                    file_path=chunk.file_path,
                    chunk_index=chunk.chunk_index,
                    score=hit.rrf_score,
                    score_type="rrf",
                    rrf_score=hit.rrf_score,
                    dense_score=hit.dense_score,
                    sparse_score=hit.sparse_score,
                    dense_rank=hit.dense_rank,
                    sparse_rank=hit.sparse_rank,
                )
            )

        deduped = deduplicate_candidates(candidates, self.dedup_similarity)
        if not deduped:
            return self._empty_response(query, normalized, cache_hit=cache_hit)

        for candidate in deduped:
            candidate.score = candidate.rrf_score
            candidate.score_type = "rrf"

        ordered = deduped
        score_type = "rrf"
        reranker_used = False

        if self.reranker is not None:
            rerank_pool_size = max(self.rerank_top_k, effective_limit)
            reranked = self._rerank_candidates(normalized, deduped[:rerank_pool_size])
            if reranked is not None:
                ordered = reranked
                score_type = "rerank"
                reranker_used = True

        gap_rel, gap_abs, level = compute_confidence(
            [candidate.score for candidate in ordered],
            high_threshold=self.confidence_high,
            medium_threshold=self.confidence_medium,
        )
        results = ordered[:effective_limit]

        return SearchResponse(
            query=query,
            normalized_query=normalized,
            results=results,
            confidence_gap=gap_rel,
            confidence_gap_abs=gap_abs,
            confidence_level=level,
            score_type=score_type,
            reranker_used=reranker_used,
            embedding_cache_hit=cache_hit,
        )
