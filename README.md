# Text Database System

A multilingual (Russian/English) vector database system using Qdrant and LaBSE embeddings.

## Features

- **Multilingual Support**: Supports both Russian and English languages
- **Vector Database**: Uses Qdrant to store and retrieve text embeddings
- **Simple CLI**: Interactive command line interface to query the database
- **Auto-Database Updates**: Automatically detects new files and recreates the vector database when needed
- **Multiple File Formats**: Processes PDF, TXT, and MD files

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. The LaBSE-en-ru model will be automatically downloaded on first run (this may take a few minutes).

## Usage

1. Place your text files (PDF, TXT, MD) in the `texts/` folder.

2. Run the main script:
```bash
python main.py
```

3. The system will:
   - Scan the `texts/` folder for files
   - Check if the database needs to be rebuilt (based on file changes)
   - Build or update the database if needed
   - Start an interactive query interface

4. Type your questions in the interactive mode. Type `exit` or `quit` to exit.

5. (Optional) Customize settings in `config.py` to adjust the number of results, chunk size, and overlap.

## Project Structure

```
text_db/
├── texts/          # Place your text files here (PDF, TXT, MD)
├── db/             # Qdrant database storage (auto-created)
├── main.py         # Main entry point
├── config.py       # Configuration constants
├── text_processor.py  # Text file processing
├── embeddings.py   # Embedding generation using LaBSE
├── vector_db.py    # Qdrant database management
└── requirements.txt
```

## Configuration

You can customize the system behavior by editing `config.py`:

- **N_TEXTS**: Number of text results to return from database queries (default: 5)
- **CHUNK_SIZE**: Maximum size of each text chunk in characters (default: 500)
- **OVERLAP**: Number of characters to overlap between chunks (default: 50)

Example:
```python
# config.py
N_TEXTS = 10      # Return 10 results per query
CHUNK_SIZE = 1000 # Use larger chunks
OVERLAP = 100     # More overlap between chunks
```

## How It Works

1. **Text Processing**: The system scans the `texts/` folder and extracts text from PDF, TXT, and MD files.

2. **Chunking**: Large texts are split into overlapping chunks for better retrieval.

3. **Embeddings**: Text chunks are converted to embeddings using the LaBSE-en-ru model (runs locally on CPU).

4. **Storage**: Embeddings are stored in a local Qdrant database in the `db/` folder.

5. **Querying**: When you ask a question, it's converted to an embedding and the database is searched for similar text chunks.

6. **Auto-Updates**: The system tracks file hashes and automatically rebuilds the database when files are added, removed, or modified.

## Notes

- The first run will download the LaBSE-en-ru model (~1.7GB), which may take some time.
- The model runs on CPU, so embedding generation may be slower than GPU-based solutions.
- The database is stored locally in the `db/` folder and persists between runs.
