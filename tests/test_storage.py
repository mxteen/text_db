import numpy as np
import pytest

from config import pipeline_signature
from embedding_cache import EmbeddingCache
from storage import Storage


def _signature():
    return pipeline_signature()


def test_rebuild_stores_normalized_vectors_and_chunks(tmp_path):
    storage = Storage(str(tmp_path / "search.sqlite3"))
    signature = _signature()

    storage.rebuild_database(
        ["первый текст", "второй текст"],
        [[3.0, 4.0], [0.0, 2.0]],
        ["a.md", "b.md"],
        [0, 2],
        {"a.md": "h1", "b.md": "h2"},
        signature,
        verbose=False,
    )

    assert storage.is_initialized()
    assert storage.count_chunks() == 2
    assert storage.get_file_hashes() == {"a.md": "h1", "b.md": "h2"}
    assert storage.get_pipeline_signature() == signature
    assert not storage.needs_rebuild({"a.md": "h1", "b.md": "h2"}, signature)

    ids, matrix = storage.load_dense_index()
    assert ids.tolist() == [0, 1]
    assert matrix.shape == (2, 2)
    assert np.allclose(matrix[0], [0.6, 0.8], atol=1e-6)
    assert np.allclose(matrix[1], [0.0, 1.0], atol=1e-6)

    chunks = storage.get_chunks([1, 0])
    assert set(chunks) == {0, 1}
    assert chunks[0].text == "первый текст"
    assert chunks[0].file_path == "a.md"
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 2
    assert chunks[1].token_count > 0


def test_needs_rebuild_on_hash_or_pipeline_change(tmp_path):
    storage = Storage(str(tmp_path / "search.sqlite3"))
    signature = _signature()
    base_hashes = {"a.md": "h1"}

    storage.rebuild_database(
        ["текст"], [[1.0, 0.0]], ["a.md"], [0], base_hashes, signature, verbose=False
    )

    assert storage.needs_rebuild({"a.md": "changed"}, signature)
    assert storage.needs_rebuild({"a.md": "h1", "b.md": "h2"}, signature)

    changed_signature = dict(signature)
    changed_signature["embedding_model"] = "other-model"
    assert storage.needs_rebuild(base_hashes, changed_signature)


def test_empty_rebuild_is_initialized_and_loads_empty_index(tmp_path):
    storage = Storage(str(tmp_path / "search.sqlite3"))
    signature = _signature()
    storage.rebuild_database([], [], [], [], {}, signature, verbose=False)

    assert storage.is_initialized()
    assert storage.count_chunks() == 0
    assert not storage.needs_rebuild({}, signature)

    ids, matrix = storage.load_dense_index()
    assert ids.size == 0
    assert matrix.shape == (0, 0)


def test_rebuild_preserves_query_embedding_cache(tmp_path):
    db_path = str(tmp_path / "search.sqlite3")
    storage = Storage(db_path)
    signature = _signature()
    storage.rebuild_database(
        ["старый текст"], [[1.0, 0.0]], ["a.md"], [0], {"a.md": "h1"}, signature, verbose=False
    )

    cache = EmbeddingCache(db_path, max_entries=4)
    cache.put("query-key", [0.5, 0.5])

    storage.rebuild_database(
        ["новый текст"], [[0.0, 1.0]], ["b.md"], [0], {"b.md": "h2"}, signature, verbose=False
    )

    cached = cache.get("query-key")
    assert cached is not None
    assert np.allclose(cached, [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)], atol=1e-6)
    assert storage.count_chunks() == 1


def test_rebuild_validates_inputs(tmp_path):
    storage = Storage(str(tmp_path / "search.sqlite3"))
    signature = _signature()

    with pytest.raises(ValueError):
        storage.rebuild_database(
            ["a", "b"], [[1.0, 0.0]], ["a.md"], [0, 1], {}, signature, verbose=False
        )

    with pytest.raises(ValueError):
        storage.rebuild_database(
            ["a"], [[0.0, 0.0]], ["a.md"], [0], {}, signature, verbose=False
        )

    with pytest.raises(ValueError):
        storage.rebuild_database(
            ["a"], [[float("nan"), 1.0]], ["a.md"], [0], {}, signature, verbose=False
        )
