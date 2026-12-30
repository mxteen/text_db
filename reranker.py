"""ONNX INT8 cross-encoder reranker for bge-reranker-v2-m3."""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Sequence

import numpy as np


class RerankerArtifactError(RuntimeError):
    """Raised when the ONNX reranker artifact is missing or cannot be loaded."""


def sigmoid(values: Any) -> np.ndarray:
    """Numerically stable sigmoid."""
    arr = np.asarray(values, dtype=np.float64)
    result = np.empty_like(arr)

    positive = arr >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-arr[positive]))

    negative = ~positive
    exp_values = np.exp(arr[negative])
    result[negative] = exp_values / (1.0 + exp_values)
    return result


class CrossEncoderReranker:
    """Scores (query, passage) pairs with a local ONNX INT8 cross-encoder."""

    def __init__(
        self,
        model_dir: str = "models/bge-reranker-v2-m3-int8",
        model_file: str = "onnx/model_quantized.onnx",
        max_length: int = 512,
        batch_size: int = 8,
        num_threads: int = 0,
    ):
        self.model_dir = Path(model_dir)
        self.model_file = model_file
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self.num_threads = int(num_threads)

        self._session: Any = None
        self._tokenizer: Any = None
        self._input_names: set[str] = set()

    @property
    def onnx_path(self) -> Path:
        return self.model_dir / self.model_file

    def load(self) -> "CrossEncoderReranker":
        """Load the tokenizer and ONNX session.

        Raises:
            RerankerArtifactError: if model files or runtime dependencies are missing.
        """
        if self._session is not None:
            return self

        onnx_path = self.onnx_path
        if not onnx_path.is_file():
            raise RerankerArtifactError(
                f"Reranker ONNX model not found: {onnx_path}\n"
                "Prepare the INT8 artifact with the project's Python environment:\n"
                "  Windows: .venv\\Scripts\\python scripts\\prepare_reranker.py\n"
                "  Linux:   .venv/bin/python scripts/prepare_reranker.py\n"
                "or disable reranking by setting RERANK_ENABLED = False in config.py."
            )

        if not self.model_dir.is_dir():
            raise RerankerArtifactError(f"Reranker model directory not found: {self.model_dir}")

        try:
            import onnxruntime as ort
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RerankerArtifactError(
                "Reranker dependencies are not installed. Run run.bat / run.sh "
                "or: uv pip install -r requirements.txt"
            ) from exc

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_dir), local_files_only=True, use_fast=True
            )
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if self.num_threads > 0:
                options.intra_op_num_threads = self.num_threads
                options.inter_op_num_threads = 1

            session = ort.InferenceSession(
                str(onnx_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise RerankerArtifactError(
                f"Failed to load reranker artifact from {self.model_dir}: {exc}\n"
                "The catalog must contain a valid tokenizer and INT8 ONNX model. "
                "Re-run scripts/prepare_reranker.py with the project's .venv Python."
            ) from exc

        self._tokenizer = tokenizer
        self._session = session
        self._input_names = {item.name for item in session.get_inputs()}
        return self

    def _ensure_loaded(self) -> None:
        if self._session is None or self._tokenizer is None:
            self.load()

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        """Return relevance probabilities in [0, 1] for query-passage pairs."""
        self._ensure_loaded()

        passages = list(texts)
        if not passages:
            return []

        all_scores: List[float] = []
        for start in range(0, len(passages), self.batch_size):
            batch = passages[start:start + self.batch_size]
            encoded = self._tokenizer(
                [query] * len(batch),
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )

            feeds = {}
            for name in self._input_names:
                if name not in encoded:
                    continue
                value = np.asarray(encoded[name])
                if value.dtype != np.int64:
                    value = value.astype(np.int64)
                feeds[name] = value

            outputs = self._session.run(None, feeds)
            logits = np.asarray(outputs[0], dtype=np.float64)

            if logits.ndim > 1:
                logits = logits.reshape(logits.shape[0], -1)[:, 0]
            else:
                logits = logits.reshape(-1)

            if logits.size != len(batch):
                raise RuntimeError(
                    f"Reranker returned {logits.size} scores for a batch of {len(batch)}"
                )

            all_scores.extend(float(value) for value in sigmoid(logits))

        return all_scores
