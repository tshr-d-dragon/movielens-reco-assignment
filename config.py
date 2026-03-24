from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "ml-latest-small"
ARTIFACTS_DIR = BASE_DIR / "data" / "artifacts"

MOVIELENS_URL = (
    "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
)

# --- Sentence Transformer ---
SENTENCE_TRANSFORMER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
ENCODING_BATCH_SIZE = 128

# --- Two-Stage Retrieval ---
DEFAULT_RETRIEVAL_TOP_K = 100
DEFAULT_RETRIEVAL_TOP_N = 10
RANKING_WEIGHTS = {
    "semantic_similarity": 0.40,
    "popularity_score": 0.30,
    "tag_relevance": 0.30,
}
POPULARITY_QUANTILE = 0.70

# --- Collaborative Filtering ---
COLLAB_TOP_K_USERS = 50
COLLAB_MIN_COMMON_RATINGS = 5
COLLAB_DEFAULT_TOP_N = 10

# --- Server ---
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8000
