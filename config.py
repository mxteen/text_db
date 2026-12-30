"""Configuration constants for the text database system."""

# Number of texts to return from database queries
N_TEXTS = 5

# Text chunking configuration
CHUNK_SIZE = 500  # Maximum size of each text chunk (in characters)
OVERLAP = 50      # Number of characters to overlap between chunks

# Storage
DB_PATH = "db/search.sqlite3"
SCHEMA_VERSION = 1
ANALYZER_VERSION = 2

# Embeddings
EMBEDDING_MODEL = "cointegrated/LaBSE-en-ru"
EMBEDDING_BATCH_SIZE = 32
EMBEDDING_CACHE_MAX_ENTRIES = 512

# Hybrid retrieval
DENSE_TOP_K = 50
SPARSE_TOP_K = 50
FUSION_TOP_K = 30
RRF_K = 60

# BM25
BM25_K1 = 1.5
BM25_B = 0.75

# Optional cross-encoder reranking (bge-reranker-v2-m3, ONNX INT8)
RERANK_ENABLED = True
RERANKER_MODEL_DIR = "models/bge-reranker-v2-m3-int8"
# Path relative to RERANKER_MODEL_DIR
RERANKER_MODEL_FILE = "onnx/model_quantized.onnx"
RERANK_TOP_K = 20
RERANK_MAX_LENGTH = 512
RERANK_BATCH_SIZE = 8
RERANK_NUM_THREADS = 0  # 0 means onnxruntime default

# Postprocessing
DEDUP_SIMILARITY = 0.9
CONFIDENCE_HIGH = 0.15
CONFIDENCE_MEDIUM = 0.05


def pipeline_signature() -> dict:
    """Return parameters that require a full database rebuild when changed."""
    return {
        "schema_version": SCHEMA_VERSION,
        "analyzer_version": ANALYZER_VERSION,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
    }
