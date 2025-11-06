"""Main script for the text database system."""
import os
import sys
from pathlib import Path
from text_processor import (
    get_text_files,
    process_file,
    split_text_into_chunks
)
from embeddings import EmbeddingGenerator
from vector_db import VectorDatabase
from config import N_TEXTS, CHUNK_SIZE, OVERLAP


def process_all_files(texts_folder: str) -> tuple:
    """
    Process all text files and prepare data for database.

    Returns:
        Tuple of (all_texts, all_embeddings, all_file_paths, file_hashes)
    """
    print(f"Scanning {texts_folder} folder for text files...")
    files = get_text_files(texts_folder)

    if not files:
        print(f"No text files found in {texts_folder} folder.")
        return [], [], [], {}

    print(f"Found {len(files)} file(s). Processing...")

    all_texts = []
    all_file_paths = []
    file_hashes = {}

    for file_path in files:
        print(f"Processing: {file_path}")
        file_path_str, text, file_hash = process_file(file_path)
        file_hashes[file_path_str] = file_hash

        if text.strip():
            # Split text into chunks
            chunks = split_text_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP)
            all_texts.extend(chunks)
            all_file_paths.extend([file_path_str] * len(chunks))
            print(f"  -> Extracted {len(chunks)} chunk(s)")
        else:
            print(f"  -> Warning: No text extracted from {file_path}")

    return all_texts, all_file_paths, file_hashes


def build_database(texts_folder: str = "texts", db_folder: str = "db", embedding_gen: EmbeddingGenerator = None):
    """Build or update the vector database."""
    # Initialize components
    db = VectorDatabase(db_folder=db_folder)

    # Process files
    all_texts, all_file_paths, file_hashes = process_all_files(texts_folder)

    if not all_texts:
        print("No text content found. Database not created.")
        return db, embedding_gen

    # Check if rebuild is needed
    if db.collection_exists() and not db.check_if_rebuild_needed(file_hashes):
        print("Database is up to date. No rebuild needed.")
        return db, embedding_gen

    # Create embedding generator if not provided
    if embedding_gen is None:
        embedding_gen = EmbeddingGenerator()

    # Generate embeddings
    print(f"\nGenerating embeddings for {len(all_texts)} text chunks...")
    embeddings = embedding_gen.generate_embeddings(all_texts)

    # Rebuild database
    print("\nRebuilding database...")
    db.rebuild_database(all_texts, embeddings, all_file_paths, file_hashes)

    return db, embedding_gen


def query_database(db: VectorDatabase, embedding_gen: EmbeddingGenerator, query: str, limit: int = None):
    """
    Query the database and display results.

    Args:
        db: VectorDatabase instance
        embedding_gen: EmbeddingGenerator instance
        query: Query string
        limit: Number of results to return (uses N_TEXTS if not provided)
    """
    if limit is None:
        limit = N_TEXTS

    if not db.collection_exists():
        print("Database does not exist. Please build it first.")
        return

    print(f"\nQuery: {query}")
    print("Generating query embedding...")
    query_embedding = embedding_gen.generate_query_embedding(query)

    print("Searching database...")
    results = db.search(query_embedding, limit=limit)

    if not results:
        print("No results found.")
        return

    print(f"\nFound {len(results)} result(s):\n")
    for i, result in enumerate(results, 1):
        # Extract filename from file path
        file_path = Path(result['file_path'])
        filename = file_path.name

        print(f"--- Result {i} (Score: {result['score']:.4f}) ---")
        print(f"File: {filename}")
        print(f"Text: {result['text']}")
        print()


def main():
    """Main entry point."""
    texts_folder = "texts"
    db_folder = "db"

    # Ensure texts folder exists
    Path(texts_folder).mkdir(exist_ok=True)

    # Build or load database
    print("=" * 60)
    print("Text Database System")
    print("=" * 60)
    db, embedding_gen = build_database(texts_folder, db_folder)

    # Load embedding generator for queries if not already loaded
    if embedding_gen is None:
        print("\nLoading embedding model for queries...")
        embedding_gen = EmbeddingGenerator()

    # Interactive CLI
    print("\n" + "=" * 60)
    print("Interactive Query Mode")
    print("Type your questions (or 'exit' to quit)")
    print("=" * 60 + "\n")

    while True:
        try:
            query = input("Query: ").strip()

            if not query:
                continue

            if query.lower() in ["exit", "quit", "q"]:
                print("Goodbye!")
                break

            query_database(db, embedding_gen, query, limit=N_TEXTS)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
