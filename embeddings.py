"""Module for generating embeddings using LaBSE-en-ru model."""
from __future__ import annotations

from typing import List

import numpy as np

from config import EMBEDDING_BATCH_SIZE, EMBEDDING_MODEL


class EmbeddingGenerator:
    """Handles embedding generation using the configured sentence-transformer model."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        """Initialize the embedding model."""
        print(f"Loading embedding model: {model_name}...")
        from sentence_transformers import SentenceTransformer

        self.model_id = model_name
        self.model = SentenceTransformer(model_name)
        print("Embedding model loaded successfully!")

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate normalized embeddings for a list of texts."""
        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            batch_size=EMBEDDING_BATCH_SIZE,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32).tolist()

    def generate_query_embedding(self, query: str) -> List[float]:
        """Generate a normalized embedding for a single query."""
        embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embedding, dtype=np.float32).reshape(-1).tolist()
