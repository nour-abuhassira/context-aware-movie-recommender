"""
Shared data loading utilities for recommendation models.
"""

import os

from scipy.sparse import load_npz

from src import config


def load_interaction_matrices():
    """
    Load train, validation, and test interaction matrices.

    Returns
    -------
    train_matrix
        Training interaction matrix.
    valid_matrix
        Validation interaction matrix.
    test_matrix
        Test interaction matrix.
    """
    print("Loading interaction matrices...")

    # Load training matrix
    train_matrix = load_npz(
        os.path.join(
            config.PROCESSED_DATA_DIR,
            "train_interaction_matrix.npz"
        )
    )

    # Load validation matrix
    valid_matrix = load_npz(
        os.path.join(
            config.PROCESSED_DATA_DIR,
            "valid_interaction_matrix.npz"
        )
    )

    # Load test matrix
    test_matrix = load_npz(
        os.path.join(
            config.PROCESSED_DATA_DIR,
            "test_interaction_matrix.npz"
        )
    )

    print(f"Train matrix shape: {train_matrix.shape}")
    print(f"Validation matrix shape: {valid_matrix.shape}")
    print(f"Test matrix shape: {test_matrix.shape}")

    return train_matrix, valid_matrix, test_matrix