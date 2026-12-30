"""Main script for the text database system."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

from config import (
    CHUNK_SIZE,
    DB_PATH,
    N_TEXTS,
    OVERLAP,
    RERANK_BATCH_SIZE,
    RERANK_ENABLED,
    RERANK_MAX_LENGTH,
    RERANK_NUM_THREADS,
    RERANKER_MODEL_DIR,
    RERANKER_MODEL_FILE,
    pipeline_signature,
)
from embeddings import EmbeddingGenerator
from reranker import CrossEncoderReranker, RerankerArtifactError
from search_engine import SearchEngine, SearchResponse
from storage import Storage
from text_processor import (
    get_file_hash,
    get_text_files,
    process_file,
    split_text_into_chunks,
)


def process_all_files(
    texts_folder: str, files: Optional[List[str]] = None
) -> Tuple[List[str], List[str], List[int], dict]:
    """Process all text files and prepare chunk data for indexing.

    Returns:
        (texts, file_paths, chunk_indices, file_hashes)
    """
    print(f"Scanning {texts_folder} folder for text files...")
    if files is None:
        files = get_text_files(texts_folder)

    if not files:
        print(f"No text files found in {texts_folder} folder.")
        return [], [], [], {}

    print(f"Found {len(files)} file(s). Processing...")

    all_texts: List[str] = []
    all_file_paths: List[str] = []
    all_chunk_indices: List[int] = []
    file_hashes = {}

    for file_path in files:
        print(f"Processing: {file_path}")
        file_path_str, text, file_hash = process_file(file_path)
        file_hashes[file_path_str] = file_hash

        if text.strip():
            chunks = split_text_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP)
            valid_chunks = 0
            for chunk_index, chunk in enumerate(chunks):
                chunk = chunk.strip()
                if not chunk:
                    continue
                all_texts.append(chunk)
                all_file_paths.append(file_path_str)
                all_chunk_indices.append(chunk_index)
                valid_chunks += 1
            print(f"  -> Extracted {valid_chunks} chunk(s)")
        else:
            print(f"  -> Warning: No text extracted from {file_path}")

    return all_texts, all_file_paths, all_chunk_indices, file_hashes


def build_database(
    texts_folder: str = "texts",
    db_path: str = DB_PATH,
    embedding_gen: Optional[EmbeddingGenerator] = None,
) -> Tuple[Storage, Optional[EmbeddingGenerator], int]:
    """Build or update the SQLite database if files or pipeline settings changed."""
    storage = Storage(db_path=db_path)

    files = get_text_files(texts_folder)
    file_hashes = {file_path: get_file_hash(file_path) for file_path in files}
    signature = pipeline_signature()

    if not storage.needs_rebuild(file_hashes, signature):
        count = storage.count_chunks()
        print(f"Database is up to date ({count} chunks). No rebuild needed.")
        return storage, embedding_gen, count

    all_texts, all_file_paths, all_chunk_indices, extracted_hashes = process_all_files(
        texts_folder, files
    )

    if not all_texts:
        print("No text content found. Database is empty.")
        storage.rebuild_database(
            [], [], [], [], extracted_hashes, signature, verbose=False
        )
        return storage, embedding_gen, 0

    if embedding_gen is None:
        embedding_gen = EmbeddingGenerator()

    print(f"\nGenerating embeddings for {len(all_texts)} text chunks...")
    embeddings = embedding_gen.generate_embeddings(all_texts)

    print("\nRebuilding database...")
    storage.rebuild_database(
        all_texts,
        embeddings,
        all_file_paths,
        all_chunk_indices,
        extracted_hashes,
        signature,
    )

    return storage, embedding_gen, len(all_texts)


def create_search_engine(
    storage: Storage,
    embedding_gen: EmbeddingGenerator,
    reranker: Optional[CrossEncoderReranker] = None,
) -> SearchEngine:
    """Create the hybrid search engine."""
    return SearchEngine(storage, embedding_gen, reranker=reranker)


def print_response(response: SearchResponse) -> None:
    """Print a formatted search response."""
    if not response.results:
        print("No results found.")
        return

    confidence = response.confidence_level
    if response.confidence_gap is not None:
        confidence = f"{confidence} (gap {response.confidence_gap:.3f})"

    cache_status = "hit" if response.embedding_cache_hit else "miss"
    print(
        f"\nFound {len(response.results)} result(s) | "
        f"score: {response.score_type} | confidence: {confidence} | "
        f"embedding cache: {cache_status}\n"
    )

    for i, result in enumerate(response.results, 1):
        filename = Path(result.file_path).name
        print(f"--- Result {i} (Score: {result.score:.4f}, {result.score_type}) ---")
        print(f"File: {filename} (chunk {result.chunk_index})")
        print(f"Text: {result.text}")
        print()


def query_database(
    engine: SearchEngine, query: str, limit: Optional[int] = None
) -> SearchResponse:
    """Query the search engine and display results."""
    if limit is None:
        limit = N_TEXTS

    print(f"\nQuery: {query}")
    response = engine.search(query, limit=limit)
    print_response(response)
    return response


def main() -> int:
    """Main entry point."""
    texts_folder = "texts"
    db_path = DB_PATH

    Path(texts_folder).mkdir(exist_ok=True)

    print("=" * 60)
    print("Text Database System")
    print("=" * 60)

    storage, embedding_gen, chunk_count = build_database(
        texts_folder, db_path
    )

    if chunk_count == 0:
        print(
            "\nThe database is empty. Add PDF, TXT or MD files to the "
            f"'{texts_folder}' folder and run the program again."
        )
        return 0

    reranker = None
    if RERANK_ENABLED:
        print("\nLoading reranker...")
        reranker = CrossEncoderReranker(
            model_dir=RERANKER_MODEL_DIR,
            model_file=RERANKER_MODEL_FILE,
            max_length=RERANK_MAX_LENGTH,
            batch_size=RERANK_BATCH_SIZE,
            num_threads=RERANK_NUM_THREADS,
        )
        try:
            reranker.load()
        except RerankerArtifactError as exc:
            print(f"\nReranker error: {exc}", file=sys.stderr)
            return 1
        print("Reranker loaded successfully!")

    if embedding_gen is None:
        print("\nLoading embedding model for queries...")
        embedding_gen = EmbeddingGenerator()

    engine = create_search_engine(storage, embedding_gen, reranker=reranker)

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

            query_database(engine, query, limit=N_TEXTS)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except EOFError:
            print("\nGoodbye!")
            break
        except Exception as exc:
            print(f"Error: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
