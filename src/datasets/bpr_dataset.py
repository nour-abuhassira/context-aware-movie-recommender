"""
Dataset for BPR training in LightGCN.

This dataset returns only positive user-movie interactions.
Negative movies are generated dynamically inside the training loop
using self-adversarial hard negative sampling.
"""

import torch
from torch.utils.data import Dataset


class BPRDataset(Dataset):
    """
    Dataset for Bayesian Personalized Ranking positive.
    """

    def __init__(
        self,
        interaction_matrix,
    ):
        """
        Initialize BPR dataset.
        """

        # Store interaction matrix in CSR format
        self.interaction_matrix = (
            interaction_matrix.tocsr()
        )

        # Number of users and movies
        self.n_users, self.n_movies = (
            interaction_matrix.shape
        )

        # Convert to COO format
        interaction_matrix = (
            interaction_matrix.tocoo()
        )

        # Positive user interactions
        self.users = interaction_matrix.row

        # Positive movie interactions
        self.positive_movies = (
            interaction_matrix.col
        )

    def __len__(self):
        """
        Total number of positive interactions.
        """

        return len(self.users)

    def __getitem__(self, idx):
        """
        Generate one positive user-movie interactiuon.
        """

        # Get user
        user = self.users[idx]

        # Get positive movie
        positive_movie = (
            self.positive_movies[idx]
        )

        return (
            torch.tensor(user, dtype=torch.long),
            torch.tensor(
                positive_movie,
                dtype=torch.long
            )
        )