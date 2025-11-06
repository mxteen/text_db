"""Module for generating embeddings using LaBSE-en-ru model."""
from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np


class EmbeddingGenerator:
    """Handles embedding generation using LaBSE-en-ru model."""

    def __init__(self):
        """Initialize the embedding model."""
        print("Loading LaBSE-en-ru model...")
        self.model = SentenceTransformer('cointegrated/LaBSE-en-ru')
        print("Model loaded successfully!")

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        # Generate embeddings
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        # Convert to list of lists
        return embeddings.tolist()

    def generate_query_embedding(self, query: str) -> List[float]:
        """
        Generate embedding for a single query text.

        Args:
            query: Query text string

        Returns:
            Embedding vector as a list
        """
        embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embedding.tolist()
