"""
Dataset for training the
Attention Fusion Model.

Each sample contains:

(user_idx, query_id)

Positive and negative movies
are sampled dynamically during
training.
"""

import torch
from torch.utils.data import Dataset


class FusionDataset(Dataset):
    """
    Dataset for Attention Fusion training.
    """

    def __init__(
    self,
    user_query_pairs
):
        """
        Initialize the FusionDataset.

        Parameters
        ----------
        user_query_pairs : pd.DataFrame
            DataFrame containing:

            - user_idx
            - query_id
            - query
        """

        # Store the user-query pairs.
        self.user_query_pairs = (
            user_query_pairs
        )


    def __len__(self):
        """
        Return the total number of
        user-query pairs available
        for training.

        Returns
        -------
        int
            Dataset size.
        """

        return len(
            self.user_query_pairs
        )


    def __getitem__(
    self,
    idx
):
        """
        Return one user-query pair.

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        tuple
            (
                user_idx,
                query_id
            )
        """

        # Retrieve the row corresponding
        # to the requested sample.
        row = self.user_query_pairs.iloc[
            idx
        ]

        # Extract user identifier.
        user_idx = row["user_idx"]

        # Extract query identifier.
        query_id = row["query_id"]-1

        return (
            torch.tensor(
                user_idx,
                dtype=torch.long
            ),
            torch.tensor(
                query_id,
                dtype=torch.long
            )
        )