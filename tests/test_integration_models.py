"""Heavy end-to-end smoke test with real LaBSE and ONNX reranker.

Skipped by default. Run with:
    set RUN_MODEL_INTEGRATION=1
    pytest tests/test_integration_models.py -q -s
"""
import os
from pathlib import Path

import pytest

from config import (
    RERANKER_MODEL_DIR,
    RERANKER_MODEL_FILE,
    RERANK_BATCH_SIZE,
    RERANK_MAX_LENGTH,
    RERANK_NUM_THREADS,
)
from embeddings import EmbeddingGenerator
from main import build_database
from reranker import CrossEncoderReranker
from search_engine import SearchEngine

pytestmark = pytest.mark.integration

RUN_INTEGRATION = os.environ.get("RUN_MODEL_INTEGRATION") == "1"


@pytest.mark.skipif(not RUN_INTEGRATION, reason="set RUN_MODEL_INTEGRATION=1 to run model smoke tests")
def test_real_models_end_to_end(tmp_path):
    texts = tmp_path / "texts"
    texts.mkdir()

    heat_text = (
        "Термическая обработка стали включает нагрев, выдержку и охлаждение. "
        "Закалка повышает твёрдость, а отпуск снижает хрупкость."
    )
    blast_text = (
        "Доменная печь используется для выплавки чугуна из железной руды и кокса. "
        "В печь подают нагретый воздух и природный газ."
    )
    alloys_text = (
        "Коррозионностойкие сплавы содержат хром и никель. "
        "Нержавеющая сталь с 18% хрома устойчива к коррозии."
    )

    (texts / "heat.txt").write_text(heat_text, encoding="utf-8")
    (texts / "blast.txt").write_text(blast_text, encoding="utf-8")
    (texts / "alloys.txt").write_text(alloys_text, encoding="utf-8")
    (texts / "copy.txt").write_text(heat_text, encoding="utf-8")

    embedder = EmbeddingGenerator()
    storage, embedder, count = build_database(
        str(texts), str(tmp_path / "search.sqlite3"), embedding_gen=embedder
    )
    assert count == 4

    reranker = CrossEncoderReranker(
        model_dir=RERANKER_MODEL_DIR,
        model_file=RERANKER_MODEL_FILE,
        max_length=RERANK_MAX_LENGTH,
        batch_size=RERANK_BATCH_SIZE,
        num_threads=RERANK_NUM_THREADS,
    ).load()
    engine = SearchEngine(storage, embedder, reranker=reranker)

    response = engine.search("Какая печь используется для выплавки чугуна?")
    assert response.results
    assert response.reranker_used is True
    assert response.score_type == "rerank"
    assert "Доменная печь" in response.results[0].text
    assert response.results[0].sparse_rank is not None
    assert response.confidence_level in {"HIGH", "MEDIUM", "LOW"}

    # Exact duplicate from another file must be removed globally.
    texts_returned = [result.text for result in response.results]
    assert texts_returned.count(heat_text) <= 1

    second = engine.search("Чем закалка отличается от отпуска?")
    assert second.results
    assert "Термическая обработка" in second.results[0].text
    assert second.embedding_cache_hit is False

    cached = engine.search("  Какая печь используется для выплавки чугуна?  ")
    assert cached.embedding_cache_hit is True
    assert cached.results
