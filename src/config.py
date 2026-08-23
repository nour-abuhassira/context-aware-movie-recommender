from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Data directories
RAW_DATA_DIR = PROJECT_ROOT / "data" / "ml-20m"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "results"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
MODELS_OUT_DIR = PROJECT_ROOT / "outputs" / "models"
EMBEDDING_OUT_DIR = PROJECT_ROOT / "outputs" / "embeddings"


# Rating threshold for positive interactions
MIN_RATING = 4.0

# Minimum interactions required to keep users and movies
MIN_USER_INTERACTIONS = 20
MIN_MOVIE_INTERACTIONS = 1

# Train/validation/test split ratios
TRAIN_RATIO = 0.80
VALID_RATIO = 0.10
TEST_RATIO = 0.10

# Random seed for reproducibility
RANDOM_SEED = 42


# Neural recommendation training
BATCH_SIZE = 4096
EMBEDDING_DIM = 64
LEARNING_RATE = 1e-3
EPOCHS = 50
NUM_NEGATIVES = 1
PATIENCE = 3

# LightGCN parameters
N_LAYERS = 2
HARD_NEGATIVE_CANDIDATES = 50

# Regularization
REGULARIZATION_WEIGHT = 0

# Evaluation settings
TOP_K = 10


# Graph cache
ADJACENCY_MATRIX_PATH = (
    OUTPUT_DIR / "cached_adjacency_matrix.pt"
)

# Semantic model
SEMANTIC_MODEL_NAME = "BAAI/bge-base-en-v1.5"

SEMANTIC_MOVIE_EMBEDDINGS_PATH = (
    OUTPUT_DIR / "semantic_movie_embeddings.pt"
)
QUERY_DIM = 768

TOP_K_CANDIDATES = 50
K_VALUES = [5, 10, 20]
