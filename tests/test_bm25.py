import math

import pytest

from bm25 import BM25Index
from tests.helpers import make_storage
from text_analysis import analyze

DOCS = [
    "Термическая обработка стали включает нагрев и охлаждение.",
    "Доменная печь используется для выплавки чугуна.",
    "Коррозионностойкие сплавы содержат хром и никель.",
]


def _build(tmp_path):
    storage = make_storage(tmp_path, [{"text": text} for text in DOCS], db_name="bm25.sqlite3")
    return BM25Index(storage.db_path, k1=1.5, b=0.75)


def test_bm25_matches_inflected_forms(tmp_path):
    index = _build(tmp_path)

    results = index.search(analyze("термической обработке"), top_k=5)
    assert results and results[0][0] == 0

    results = index.search(analyze("доменной печи"), top_k=5)
    assert results and results[0][0] == 1

    results = index.search(analyze("никелем и хромом"), top_k=5)
    assert results and results[0][0] == 2


def test_bm25_scores_match_formula(tmp_path):
    index = _build(tmp_path)
    term = "хром"

    doc_terms = [analyze(text) for text in DOCS]
    n_docs = len(DOCS)
    avgdl = sum(len(tokens) for tokens in doc_terms) / n_docs
    tf = doc_terms[2].count(term)
    df = sum(1 for tokens in doc_terms if term in tokens)
    assert tf > 0 and df == 1

    k1, b = 1.5, 0.75
    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
    norm = 1.0 - b + b * len(doc_terms[2]) / avgdl
    expected = idf * (tf * (k1 + 1.0)) / (tf + k1 * norm)

    results = index.search([term], top_k=5)
    assert [doc_id for doc_id, _ in results] == [2]
    assert results[0][1] == pytest.approx(expected, rel=1e-9)


def test_bm25_unknown_terms_and_limits(tmp_path):
    index = _build(tmp_path)

    assert index.search(["неизвестныйтермин"], top_k=5) == []
    assert index.search(analyze(""), top_k=5) == []
    assert index.search(analyze("сталь печь хром"), top_k=0) == []

    results = index.search(
        analyze("термическая обработка доменная печь хром никель"), top_k=2
    )
    assert len(results) == 2
    assert results[0][1] >= results[1][1] > 0


def test_bm25_rejects_invalid_parameters(tmp_path):
    storage = make_storage(tmp_path, [{"text": DOCS[0]}], db_name="bm25.sqlite3")
    with pytest.raises(ValueError):
        BM25Index(storage.db_path, k1=0.0, b=0.75)
    with pytest.raises(ValueError):
        BM25Index(storage.db_path, k1=1.5, b=1.5)
