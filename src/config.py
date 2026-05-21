from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Data directories
RAW_DATA_DIR = PROJECT_ROOT / "data" / "ml-20m"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "results"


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
EPOCHS = 10
NUM_NEGATIVES = 1

# Evaluation settings
TOP_K = 10
