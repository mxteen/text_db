"""Module for processing text files (PDF, TXT, MD)."""
import os
import hashlib
from pathlib import Path
from typing import List, Tuple
from pypdf import PdfReader
from config import CHUNK_SIZE, OVERLAP


def get_file_hash(file_path: str) -> str:
    """Calculate MD5 hash of a file."""
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from a PDF file."""
    text = ""
    try:
        with open(file_path, "rb") as file:
            pdf_reader = PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
    except Exception as e:
        print(f"Error reading PDF {file_path}: {e}")
    return text


def extract_text_from_txt(file_path: str) -> str:
    """Extract text from a TXT file."""
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return file.read()
    except UnicodeDecodeError:
        # Try with different encoding
        try:
            with open(file_path, "r", encoding="latin-1") as file:
                return file.read()
        except Exception as e:
            print(f"Error reading TXT {file_path}: {e}")
            return ""
    except Exception as e:
        print(f"Error reading TXT {file_path}: {e}")
        return ""


def extract_text_from_md(file_path: str) -> str:
    """Extract text from a Markdown file."""
    return extract_text_from_txt(file_path)  # MD files are text files


def process_file(file_path: str) -> Tuple[str, str, str]:
    """
    Process a file and extract its text content.

    Returns:
        Tuple of (file_path, text_content, file_hash)
    """
    file_path_obj = Path(file_path)
    extension = file_path_obj.suffix.lower()

    if extension == ".pdf":
        text = extract_text_from_pdf(file_path)
    elif extension == ".txt":
        text = extract_text_from_txt(file_path)
    elif extension == ".md":
        text = extract_text_from_md(file_path)
    else:
        text = ""

    file_hash = get_file_hash(file_path)
    return (str(file_path), text, file_hash)


def get_text_files(texts_folder: str) -> List[str]:
    """Get all PDF, TXT, and MD files from the texts folder."""
    texts_path = Path(texts_folder)
    if not texts_path.exists():
        return []

    files = []
    for ext in [".pdf", ".txt", ".md"]:
        files.extend(texts_path.glob(f"**/*{ext}"))

    return sorted(str(f) for f in files)


def split_text_into_chunks(text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
    """
    Split text into overlapping chunks.

    Args:
        text: The text to split
        chunk_size: Maximum size of each chunk (in characters). Uses CHUNK_SIZE from config if not provided.
        overlap: Number of characters to overlap between chunks. Uses OVERLAP from config if not provided.

    Returns:
        List of text chunks
    """
    if chunk_size is None:
        chunk_size = CHUNK_SIZE
    if overlap is None:
        overlap = OVERLAP
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        # Try to break at sentence boundary
        if end < len(text):
            # Look for sentence endings
            for punct in [". ", ".\n", "! ", "!\n", "? ", "?\n"]:
                last_punct = chunk.rfind(punct)
                if last_punct > chunk_size * 0.7:  # Only break if we're past 70% of chunk
                    chunk = chunk[:last_punct + len(punct)]
                    end = start + len(chunk)
                    break

        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)

        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks
