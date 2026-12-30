import math

import pytest

from search_engine import (
    SearchEngine,
    SearchResult,
    compute_confidence,
    deduplicate_candidates,
    rrf_fuse,
)
from tests.helpers import FakeEmbedder, FakeReranker, make_storage
from text_analysis import analyze, dedup_key

DOCS = [
    {
        "text": "Термическая обработка стали включает нагрев и охлаждение.",
        "file_path": "heat.md",
    },
    {
        "text": "Доменная печь используется для выплавки чугуна.",
        "file_path": "blast.md",
    },
    {
        "text": "Коррозионностойкие сплавы содержат хром и никель.",
        "file_path": "alloys.md",
    },
    {
        "text": "Термическая обработка стали включает нагрев и охлаждение.",
        "file_path": "copy.md",
    },
    {
        "text": "Прокатный стан деформирует нагретый металл.",
        "file_path": "rolling.md",
    },
]


@pytest.fixture
def storage(tmp_path):
    return make_storage(tmp_path, DOCS)


def test_rrf_fusion_sums_contributions_and_orders(  ):
    dense = [(1, 0.9), (2, 0.8), (3, 0.7)]
    sparse = [(2, 5.0), (4, 4.0), (1, 3.0)]

    fused = rrf_fuse(dense, sparse, k=60, limit=3)

    assert [item.id for item in fused] == [2, 1, 4]
    assert fused[0].rrf_score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].rrf_score == pytest.approx(1 / 61 + 1 / 63)
    assert fused[2].rrf_score == pytest.approx(1 / 62)

    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 1
    assert fused[0].dense_score == pytest.approx(0.8)
    assert fused[0].sparse_score == pytest.approx(5.0)
    assert fused[1].dense_rank == 1
    assert fused[1].sparse_rank == 3
    assert fused[2].dense_score is None
    assert fused[2].sparse_rank == 2


def test_rrf_fusion_is_deterministic_for_ties():
    fused = rrf_fuse([(10, 0.5)], [(20, 2.0)], k=60)
    assert [item.id for item in fused] == [10, 20]
    assert fused[0].rrf_score == pytest.approx(fused[1].rrf_score)


def test_rrf_rejects_non_positive_k():
    with pytest.raises(ValueError):
        rrf_fuse([], [], k=0)


def _candidate(doc_id, text):
    return SearchResult(
        id=doc_id,
        text=text,
        file_path=f"file{doc_id}.md",
        chunk_index=0,
        score=1.0,
    )


def test_deduplicate_exact_and_near_duplicates_globally():
    base_text = "сталь медь никель хром титан алюминий магний цинк свинец олово"
    exact_variant = "  СТАЛЬ   медь никель хром титан алюминий магний цинк свинец олово "
    near_variant = base_text + " ванадий"
    near_variant_2 = base_text + " молибден"
    distinct = "доменная печь выплавляет чугун"

    candidates = [
        _candidate(1, base_text),
        _candidate(2, exact_variant),
        _candidate(3, near_variant),
        _candidate(4, distinct),
        _candidate(5, near_variant_2),
    ]

    kept = deduplicate_candidates(candidates, similarity_threshold=0.9)
    assert [item.id for item in kept] == [1, 4]

    # With a strict threshold, near duplicates are preserved.
    strict_kept = deduplicate_candidates(candidates[:3], similarity_threshold=1.0)
    assert [item.id for item in strict_kept] == [1, 3]


def test_compute_confidence_levels_and_edge_cases():
    rel, abs_gap, level = compute_confidence([0.8, 0.6])
    assert rel == pytest.approx(0.25)
    assert abs_gap == pytest.approx(0.2)
    assert level == "HIGH"

    rel, _, level = compute_confidence([0.8, 0.74])
    assert rel == pytest.approx(0.075)
    assert level == "MEDIUM"

    rel, _, level = compute_confidence([0.8, 0.79])
    assert rel < 0.05
    assert level == "LOW"

    assert compute_confidence([0.8]) == (None, None, "N/A")
    assert compute_confidence([]) == (None, None, "N/A")
    assert compute_confidence([0.0, 0.0]) == (0.0, 0.0, "LOW")


def test_engine_runs_hybrid_pipeline_and_global_dedup(storage):
    engine = SearchEngine(storage, FakeEmbedder())

    response = engine.search("термическая обработка стали")

    assert response.results
    assert response.score_type == "rrf"
    assert response.reranker_used is False
    assert response.embedding_cache_hit is False
    assert response.confidence_level in {"HIGH", "MEDIUM", "LOW"}
    assert response.confidence_gap is not None

    top = response.results[0]
    assert "термическая обработка стали" in top.text.lower()
    assert top.score == pytest.approx(top.rrf_score)
    assert top.score_type == "rrf"
    assert top.dense_rank is not None
    assert top.sparse_rank is not None

    returned_ids = {item.id for item in response.results}
    assert not ({0, 3} <= returned_ids)

    keys = [dedup_key(item.text) for item in response.results]
    assert len(keys) == len(set(keys))


def test_engine_retrieves_sparse_only_candidates(storage):
    engine = SearchEngine(storage, FakeEmbedder(), dense_top_k=1, sparse_top_k=10)

    response = engine.search("сталь хром доменная печь")

    assert response.results
    assert any(
        item.dense_rank is None and item.sparse_rank is not None
        for item in response.results
    )
    for item in response.results:
        assert item.text
        assert item.file_path


def test_engine_caches_query_embeddings_on_disk(storage):
    embedder = FakeEmbedder()
    engine = SearchEngine(storage, embedder)

    first = engine.search("термическая   обработка")
    assert first.embedding_cache_hit is False
    assert embedder.calls == ["термическая обработка"]

    second = engine.search("  термическая обработка  ")
    assert second.embedding_cache_hit is True
    assert embedder.calls == ["термическая обработка"]

    # A fresh engine and embedder simulate a new application launch.
    second_embedder = FakeEmbedder()
    second_engine = SearchEngine(storage, second_embedder)
    third = second_engine.search("термическая обработка")
    assert third.embedding_cache_hit is True
    assert second_embedder.calls == []

    # Cache keys are scoped to the embedding model.
    other_model_embedder = FakeEmbedder(model_id="other-model")
    other_engine = SearchEngine(storage, other_model_embedder)
    fourth = other_engine.search("термическая обработка")
    assert fourth.embedding_cache_hit is False
    assert len(other_model_embedder.calls) == 1


def test_engine_reranker_reorders_and_sets_scores(storage):
    def scorer(texts):
        return [0.95 if "печь" in text else 0.10 + 0.01 * i for i, text in enumerate(texts)]

    reranker = FakeReranker(scorer)
    engine = SearchEngine(storage, FakeEmbedder(), reranker=reranker)

    response = engine.search("  термическая обработка стали  ")

    assert response.reranker_used is True
    assert response.score_type == "rerank"
    assert len(reranker.calls) == 1
    assert reranker.calls[0][0] == "термическая обработка стали"

    top = response.results[0]
    assert "печь" in top.text.lower()
    assert top.rerank_score == pytest.approx(0.95)
    assert top.score == pytest.approx(0.95)
    assert top.score_type == "rerank"
    assert all(item.score_type == "rerank" for item in response.results)
    assert all(item.rerank_score is not None for item in response.results)
    assert response.confidence_level == "HIGH"


def test_engine_reranker_failure_falls_back_to_rrf(storage):
    reranker = FakeReranker(lambda texts: [0.5] * len(texts), fail=True)
    engine = SearchEngine(storage, FakeEmbedder(), reranker=reranker)

    response = engine.search("термическая обработка стали")

    assert response.reranker_used is False
    assert response.score_type == "rrf"
    assert response.results
    assert all(item.score_type == "rrf" for item in response.results)
    assert all(item.rerank_score is None for item in response.results)
    assert engine.reranker is None

    calls_after_failure = len(reranker.calls)
    engine.search("доменная печь")
    assert len(reranker.calls) == calls_after_failure


def test_engine_continues_when_dense_branch_fails(storage):
    engine = SearchEngine(storage, FakeEmbedder())

    def boom(*args, **kwargs):
        raise RuntimeError("dense failure")

    engine._dense_search = boom
    response = engine.search("доменная печь")

    assert response.results
    assert "печь" in response.results[0].text.lower()
    assert all(item.dense_rank is None for item in response.results)
    assert any(item.sparse_rank is not None for item in response.results)


def test_engine_continues_when_sparse_branch_fails(storage):
    engine = SearchEngine(storage, FakeEmbedder())

    def boom(*args, **kwargs):
        raise RuntimeError("sparse failure")

    engine._sparse_search = boom
    response = engine.search("доменная печь")

    assert response.results
    assert response.results[0].dense_rank is not None
    assert all(item.sparse_rank is None for item in response.results)


def test_engine_continues_when_query_embedding_fails(storage):
    engine = SearchEngine(storage, FakeEmbedder(fail=True))

    response = engine.search("доменная печь")

    assert response.results
    assert response.embedding_cache_hit is False
    assert response.results[0].dense_rank is None
    assert response.results[0].sparse_rank is not None


def test_engine_computes_confidence_before_truncating_to_limit(storage):
    engine = SearchEngine(storage, FakeEmbedder())

    response = engine.search("сталь печь сплав металл", limit=1)

    assert len(response.results) == 1
    assert response.confidence_gap is not None
    assert response.confidence_level in {"HIGH", "MEDIUM", "LOW"}


def test_engine_returns_empty_response_for_empty_database(tmp_path):
    storage = make_storage(tmp_path, [])
    engine = SearchEngine(storage, FakeEmbedder())

    response = engine.search("сталь")

    assert response.results == []
    assert response.confidence_level == "N/A"
    assert response.confidence_gap is None
    assert response.score_type == "rrf"
