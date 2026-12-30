import time

import numpy as np

from embedding_cache import EmbeddingCache, build_cache_key


def test_cache_roundtrip_is_persistent_and_normalizes_vectors(tmp_path):
    db_path = str(tmp_path / "cache.sqlite3")

    cache = EmbeddingCache(db_path, max_entries=4)
    cache.put("key-a", [3.0, 4.0])

    assert cache.get("missing") is None

    # A fresh instance represents a new application launch.
    second_launch_cache = EmbeddingCache(db_path, max_entries=4)
    cached = second_launch_cache.get("key-a")
    assert cached is not None
    assert np.allclose(cached, [0.6, 0.8], atol=1e-6)


def test_cache_evicts_least_recently_used_entry(tmp_path):
    cache = EmbeddingCache(str(tmp_path / "cache.sqlite3"), max_entries=2)

    cache.put("a", [1.0, 0.0])
    time.sleep(0.002)
    cache.put("b", [0.0, 1.0])
    time.sleep(0.002)
    assert cache.get("a") is not None  # refreshes "a"
    time.sleep(0.002)
    cache.put("c", [1.0, 1.0])

    assert cache.get("b") is None
    assert cache.get("a") is not None
    assert cache.get("c") is not None


def test_cache_key_depends_on_model_and_query():
    assert build_cache_key("model-a", "сталь") == build_cache_key("model-a", "сталь")
    assert build_cache_key("model-a", "сталь") != build_cache_key("model-b", "сталь")
    assert build_cache_key("model-a", "сталь") != build_cache_key("model-a", "медь")
