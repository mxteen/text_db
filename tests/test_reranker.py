import numpy as np
import pytest

from reranker import CrossEncoderReranker, RerankerArtifactError, sigmoid


def test_sigmoid_is_stable():
    values = sigmoid([-1000.0, -2.0, 0.0, 2.0, 1000.0])
    assert values[0] == pytest.approx(0.0, abs=1e-12)
    assert values[1] == pytest.approx(1.0 / (1.0 + np.exp(2.0)))
    assert values[2] == pytest.approx(0.5)
    assert values[3] == pytest.approx(1.0 / (1.0 + np.exp(-2.0)))
    assert values[4] == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.isfinite(values))


def test_missing_artifact_has_actionable_error(tmp_path):
    reranker = CrossEncoderReranker(model_dir=str(tmp_path / "missing"))
    with pytest.raises(RerankerArtifactError) as exc_info:
        reranker.load()
    message = str(exc_info.value)
    assert "prepare_reranker.py" in message
    assert "RERANK_ENABLED" in message


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, query, batch, **kwargs):
        self.calls.append((query, list(batch), kwargs))
        size = len(batch)
        return {
            "input_ids": np.ones((size, 3), dtype=np.int32),
            "attention_mask": np.ones((size, 3), dtype=np.int32),
            "token_type_ids": np.zeros((size, 3), dtype=np.int32),
            "not_an_input": np.zeros((size, 3), dtype=np.int32),
        }


class FakeSession:
    def __init__(self, logits_per_batch):
        self.logits_per_batch = list(logits_per_batch)
        self.feed_shapes = []

    def run(self, output_names, feeds):
        assert set(feeds) == {"input_ids", "attention_mask"}
        assert all(value.dtype == np.int64 for value in feeds.values())
        self.feed_shapes.append(feeds["input_ids"].shape)
        logits = self.logits_per_batch.pop(0)
        return [np.asarray(logits, dtype=np.float32)]


def test_score_batches_pairs_and_applies_sigmoid():
    reranker = CrossEncoderReranker(
        model_dir="unused",
        max_length=128,
        batch_size=2,
    )
    tokenizer = FakeTokenizer()
    session = FakeSession([[[-2.0], [0.0]], [[2.0]]])
    reranker._tokenizer = tokenizer
    reranker._session = session
    reranker._input_names = {"input_ids", "attention_mask"}

    scores = reranker.score("запрос", ["текст 1", "текст 2", "текст 3"])

    assert len(scores) == 3
    assert scores[0] == pytest.approx(1.0 / (1.0 + np.exp(2.0)))
    assert scores[1] == pytest.approx(0.5)
    assert scores[2] == pytest.approx(1.0 / (1.0 + np.exp(-2.0)))

    assert len(tokenizer.calls) == 2
    assert tokenizer.calls[0][0] == ["запрос", "запрос"]
    assert tokenizer.calls[0][1] == ["текст 1", "текст 2"]
    assert tokenizer.calls[0][2]["max_length"] == 128
    assert tokenizer.calls[1][1] == ["текст 3"]
    assert session.feed_shapes == [(2, 3), (1, 3)]


def test_score_empty_texts_returns_empty_list():
    reranker = CrossEncoderReranker(model_dir="unused")
    reranker._tokenizer = FakeTokenizer()
    reranker._session = FakeSession([])
    reranker._input_names = {"input_ids"}
    assert reranker.score("запрос", []) == []


def test_score_rejects_wrong_number_of_scores():
    reranker = CrossEncoderReranker(model_dir="unused", batch_size=2)
    reranker._tokenizer = FakeTokenizer()
    reranker._session = FakeSession([[0.5]])  # one score for two texts
    reranker._input_names = {"input_ids", "attention_mask"}

    with pytest.raises(RuntimeError):
        reranker.score("запрос", ["один", "два"])
