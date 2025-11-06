"""Configuration constants for the text database system."""

# Number of texts to return from database queries
N_TEXTS = 5

# Text chunking configuration
CHUNK_SIZE = 500  # Maximum size of each text chunk (in characters)
OVERLAP = 50      # Number of characters to overlap between chunks
