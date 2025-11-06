"""Module for managing Qdrant vector database."""
import os
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from qdrant_client.http import models


class VectorDatabase:
    """Manages Qdrant vector database operations."""

    def __init__(self, db_folder: str = "db", collection_name: str = "text_collection"):
        """
        Initialize the vector database.

        Args:
            db_folder: Folder to store the Qdrant database
            collection_name: Name of the Qdrant collection
        """
        self.db_folder = Path(db_folder)
        self.db_folder.mkdir(exist_ok=True)
        self.collection_name = collection_name
        self.metadata_file = self.db_folder / "metadata.json"

        # Initialize Qdrant client (local mode)
        self.client = QdrantClient(path=str(self.db_folder))

        # Load metadata
        self.metadata = self._load_metadata()

    def _load_metadata(self) -> Dict:
        """Load metadata from file."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading metadata: {e}")
                return {"file_hashes": {}}
        return {"file_hashes": {}}

    def _save_metadata(self):
        """Save metadata to file."""
        try:
            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump(self.metadata, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Error saving metadata: {e}")

    def _create_collection_if_not_exists(self, vector_size: int = 768):
        """Create collection if it doesn't exist."""
        try:
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]

            if self.collection_name not in collection_names:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=vector_size,
                        distance=Distance.COSINE
                    )
                )
                print(f"Created collection: {self.collection_name}")
        except Exception as e:
            print(f"Error creating collection: {e}")

    def check_if_rebuild_needed(self, current_file_hashes: Dict[str, str]) -> bool:
        """
        Check if database needs to be rebuilt based on file changes.

        Args:
            current_file_hashes: Dictionary mapping file paths to their hashes

        Returns:
            True if rebuild is needed, False otherwise
        """
        stored_hashes = self.metadata.get("file_hashes", {})

        # Check if any files were added, removed, or changed
        if set(current_file_hashes.keys()) != set(stored_hashes.keys()):
            return True

        for file_path, current_hash in current_file_hashes.items():
            if stored_hashes.get(file_path) != current_hash:
                return True

        return False

    def rebuild_database(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        file_paths: List[str],
        file_hashes: Dict[str, str]
    ):
        """
        Rebuild the entire database with new data.

        Args:
            texts: List of text chunks
            embeddings: List of embedding vectors
            file_paths: List of source file paths for each chunk
            file_hashes: Dictionary mapping file paths to their hashes
        """
        if not texts or not embeddings:
            print("No data to add to database.")
            return

        vector_size = len(embeddings[0])
        self._create_collection_if_not_exists(vector_size)

        # Delete existing collection and recreate
        try:
            self.client.delete_collection(self.collection_name)
            print(f"Deleted existing collection: {self.collection_name}")
        except:
            pass

        self._create_collection_if_not_exists(vector_size)

        # Prepare points for insertion
        points = []
        for idx, (text, embedding, file_path) in enumerate(zip(texts, embeddings, file_paths)):
            points.append(
                PointStruct(
                    id=idx,
                    vector=embedding,
                    payload={
                        "text": text,
                        "file_path": file_path,
                        "chunk_index": idx
                    }
                )
            )

        # Insert points in batches
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )
            print(f"Inserted batch {i // batch_size + 1}/{(len(points) + batch_size - 1) // batch_size}")

        # Update metadata
        self.metadata["file_hashes"] = file_hashes
        self.metadata["total_chunks"] = len(texts)
        self._save_metadata()

        print(f"Database rebuilt successfully with {len(texts)} chunks!")

    def search(
        self,
        query_embedding: List[float],
        limit: int = 5
    ) -> List[Dict]:
        """
        Search the database for similar texts.

        Args:
            query_embedding: Query embedding vector
            limit: Maximum number of results to return

        Returns:
            List of search results with text, file_path, and score
        """
        try:
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=limit
            )

            search_results = []
            for result in results:
                search_results.append({
                    "text": result.payload.get("text", ""),
                    "file_path": result.payload.get("file_path", ""),
                    "score": result.score
                })

            return search_results
        except Exception as e:
            print(f"Error searching database: {e}")
            return []

    def collection_exists(self) -> bool:
        """Check if the collection exists."""
        try:
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]
            return self.collection_name in collection_names
        except:
            return False
