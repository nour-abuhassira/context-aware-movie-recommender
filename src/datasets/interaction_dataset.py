"""
PyTorch Dataset classes for recommender-system training.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class InteractionDataset(Dataset):
    """
    Dataset for implicit-feedback recommendation with negative sampling.

    Each positive user-movie interaction is paired with sampled negative
    movies that the user did not interact with in the training data.
    """

    def __init__(
        self,
        interaction_matrix,
        num_negatives: int = 1,
        random_state: int = 42
    ):
        """
        Initialize dataset from a sparse user-item interaction matrix.

        Parameters
        ----------
        interaction_matrix
            Sparse user-item interaction matrix.
        num_negatives : int
            Number of negative samples generated per positive interaction.
        random_state : int
            Random seed for reproducibility.
        """
        # Store matrix in CSR format for fast user-row lookup
        self.interaction_matrix = interaction_matrix.tocsr()

        # Total number of users and movies
        self.n_users, self.n_movies = self.interaction_matrix.shape

        # Number of negative samples per positive interaction
        self.num_negatives = num_negatives

        # Random number generator for reproducible negative sampling
        self.rng = np.random.default_rng(random_state)

        # Convert matrix to COO format to extract positive interactions
        coo = self.interaction_matrix.tocoo()

        # Positive user indices
        self.positive_users = coo.row

        # Positive movie indices
        self.positive_movies = coo.col

        # Total number of positive interactions
        self.num_positives = len(self.positive_users)

    def __len__(self):
        """
        Return total number of samples.

        This includes:
        - all positive samples
        - generated negative samples
        """
        return self.num_positives * (1 + self.num_negatives)

    def __getitem__(self, idx):
        """
        Return one training sample.

        The dataset alternates between:
        - one positive sample
        - one or more negative samples
        """
        # Identify which positive interaction this sample is based on
        positive_idx = idx // (1 + self.num_negatives)

        # Identify whether this is the positive sample or a negative sample
        # 0         → positive
        # 1 or more → negative
        sample_type = idx % (1 + self.num_negatives)

        # Get the user and positive movie
        user_idx = self.positive_users[positive_idx]
        positive_movie_idx = self.positive_movies[positive_idx]

        # If sample_type == 0, return the original positive interaction
        if sample_type == 0:
            return (
                torch.tensor(user_idx, dtype=torch.long),
                torch.tensor(positive_movie_idx, dtype=torch.long),
                torch.tensor(1.0, dtype=torch.float32),
            )

        # Otherwise, sample a negative movie for the same user
        negative_movie_idx = self._sample_negative(user_idx)

        return (
            torch.tensor(user_idx, dtype=torch.long),
            torch.tensor(negative_movie_idx, dtype=torch.long),
            torch.tensor(0.0, dtype=torch.float32),
        )

    def _sample_negative(self, user_idx: int) -> int:
        """
        Randomly sample a movie that the user did not interact with.

        Parameters
        ----------
        user_idx : int
            Encoded user index.

        Returns
        -------
        int
            Encoded movie index for a negative sample.
        """
        # Movies already interacted with by the user
        user_seen_movies = set(self.interaction_matrix[user_idx].indices)

        # Keep sampling until we find an unseen movie
        while True:
            negative_movie_idx = self.rng.integers(0, self.n_movies)

            if negative_movie_idx not in user_seen_movies:
                return int(negative_movie_idx)