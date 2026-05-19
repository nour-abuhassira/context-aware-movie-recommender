"""
Build a sparse user-item interaction matrix from the training set.

This script converts the processed training interactions into a sparse matrix
that can be used by collaborative filtering models and graph-based models.

Matrix structure:
- Rows    -> users (user_idx)
- Columns -> movies (movie_idx)
- Values  -> 1 if the user positively interacted with the movie

Example:
    user_idx  movie_idx
    0         10
    0         25
    1         10

becomes:

           movie 10   movie 25
user 0        1          1
user 1        1          0

Because most users interact with only a small fraction of all movies,
the matrix is extremely sparse, so we store it using SciPy's CSR format.
"""

import os          
import json        # For saving matrix statistics (number of users/movies)

import numpy as np                     
import pandas as pd                    
from scipy.sparse import (
    csr_matrix,                        # Efficient sparse matrix representation
    save_npz                           
)
import config


def load_split_data(split_name: str) -> pd.DataFrame:
    """
    Load one processed interaction split.

    Parameters
    ----------
    split_name : str
        Name of the split to load: train, valid, or test.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing interactions for the selected split.
    """
    print(f"Loading {split_name} interactions...")

    # Build path such as data/processed/train.csv
    path = os.path.join(config.PROCESSED_DATA_DIR, f"{split_name}.csv")

    # Load the split file
    split_df = pd.read_csv(path)

    print(f"{split_name.capitalize()} interactions: {len(split_df):,}")

    return split_df

def build_interaction_matrix(
    split_df: pd.DataFrame,
    n_users: int,
    n_movies: int
) -> csr_matrix:
    """
    Build a sparse user-item interaction matrix using fixed global dimensions.

    Parameters
    ----------
    split_df : pandas.DataFrame
        Interaction split containing user_idx and movie_idx columns.
    n_users : int
        Total number of encoded users across the processed dataset.
    n_movies : int
        Total number of encoded movies across the processed dataset.

    Returns
    -------
    scipy.sparse.csr_matrix
        Sparse matrix with fixed shape (n_users, n_movies).
    """
    print("Building sparse interaction matrix...")

    # Row indices represent users
    user_indices = split_df["user_idx"].values

    # Column indices represent movies
    movie_indices = split_df["movie_idx"].values

    # Binary interaction values: 1 means observed positive interaction
    values = np.ones(len(split_df), dtype=np.float32)

    # Create sparse matrix using global dimensions
    interaction_matrix = csr_matrix(
        (values, (user_indices, movie_indices)),
        shape=(n_users, n_movies)
    )

    print(f"Matrix shape: {interaction_matrix.shape}")
    print(f"Stored interactions: {interaction_matrix.nnz:,}")

    return interaction_matrix

def save_interaction_matrix(interaction_matrix, split_name: str) -> None:
    """
    Save a sparse interaction matrix for a given split.
    """
    print(f"Saving {split_name} interaction matrix...")

    # Save matrix with split-specific name
    matrix_path = os.path.join(
        config.PROCESSED_DATA_DIR,
        f"{split_name}_interaction_matrix.npz"
    )

    save_npz(matrix_path, interaction_matrix)

    print(f"{split_name.capitalize()} matrix saved to: {matrix_path}")


def main() -> None:
    """
    Build sparse interaction matrices for train, validation, and test splits
    using the same global dimensions.
    """
    # Load all splits first
    splits = {
        "train": load_split_data("train"),
        "valid": load_split_data("valid"),
        "test": load_split_data("test"),
    }

    # Compute global dimensions across all splits
    n_users = max(df["user_idx"].max() for df in splits.values()) + 1
    n_movies = max(df["movie_idx"].max() for df in splits.values()) + 1

    print(f"Global dimensions: {n_users:,} users, {n_movies:,} movies")

    matrix_info = {}

    # Build and save one matrix per split using the same fixed shape
    for split_name, split_df in splits.items():
        interaction_matrix = build_interaction_matrix(
            split_df,
            n_users,
            n_movies
        )

        save_interaction_matrix(interaction_matrix, split_name)

        matrix_info[split_name] = {
            "n_users": int(n_users),
            "n_movies": int(n_movies),
            "shape": [int(n_users), int(n_movies)],
            "nnz": int(interaction_matrix.nnz),
            "density": float(
                interaction_matrix.nnz / (n_users * n_movies)
            )
        }

    info_path = os.path.join(
        config.PROCESSED_DATA_DIR,
        "interaction_matrix_info.json"
    )

    with open(info_path, "w") as f:
        json.dump(matrix_info, f, indent=4)

    print(f"Matrix metadata saved to: {info_path}")
    print("Interaction matrix construction completed successfully.")


if __name__ == "__main__":
    main()